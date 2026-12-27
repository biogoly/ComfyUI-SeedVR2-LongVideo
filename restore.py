"""Native ComfyUI SeedVR2 in a bounded window with independent delivery sizing."""

import math

import torch


def _sizes(height, width, scale, max_megapixels, processing_scale):
    """Keep the aspect ratio and give 4:2:0 encoders even dimensions."""
    if max_megapixels:
        cap = math.sqrt(max_megapixels * 1024**2 / (height * width))
        scale = min(scale, max(1.0, cap))

    def dimensions(factor):
        return tuple(max(2, 2 * round(edge * factor / 2)) for edge in (height, width))

    return dimensions(max(1.0, scale * processing_scale)), dimensions(scale)


def _resize(images, size):
    """Float Lanczos resize without a full-batch RGB8 round trip."""
    if images.shape[1:3] == size:
        return images
    import cv2
    from comfy.model_management import throw_exception_if_processing_interrupted

    h, w = size
    result = torch.empty((len(images), h, w, 3), dtype=torch.float32, device="cpu")
    for index, frame in enumerate(images):
        throw_exception_if_processing_interrupted()
        cv2.resize(frame.detach().cpu().float().numpy(), (w, h),
                   dst=result[index].numpy(), interpolation=cv2.INTER_LANCZOS4)
    return result.clamp_(0, 1)


def _source_detail(source):
    """A bounded luma detail band, with very small fluctuations attenuated."""
    import cv2

    rgb = source.detach().to(device="cpu", dtype=torch.float32).numpy()
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    high = luma - cv2.GaussianBlur(luma, (0, 0), 1.4)
    magnitude = abs(high)
    high *= magnitude / (magnitude + 2 / 255)
    return torch.from_numpy(high.clip(-0.06, 0.06)).unsqueeze(-1)


def _finish(restored, images, reference, output, source_mix, source_detail):
    # Work on one source frame at a time. Only images at the same timestamp
    # are mixed, and the same luma correction goes to all three channels.
    from comfy.model_management import throw_exception_if_processing_interrupted

    if not (source_mix or source_detail):
        return restored
    for i, frame in enumerate(restored):
        throw_exception_if_processing_interrupted()
        source = reference[i] if reference is not None else _resize(images[i:i+1], output)[0]
        if source_mix:
            frame.lerp_(source.to(frame), source_mix)
        if source_detail:
            frame.add_(_source_detail(source).to(frame), alpha=source_detail).clamp_(0, 1)
    return restored


def _auto_limit(latent, frames):
    """Ask native auto about a window of this length, using only its shape."""
    from comfy_extras.nodes_seedvr import SeedVR2TemporalChunk

    shape = list(latent["samples"].shape)
    shape[2] = (frames - 1) // 4 + 1
    probe = {"samples": torch.empty(shape, device="meta")}
    chunks, _ = SeedVR2TemporalChunk.execute(probe, 2, {"chunking_mode": "auto"}).result
    return 4 * (chunks[0]["samples"].shape[2] - 1) + 1


def _sample(model, latent, seed, split_latent, chunk_limit=None):
    from nodes import KSampler
    from comfy_extras.nodes_seedvr import (
        SeedVR2Conditioning, SeedVR2TemporalChunk, SeedVR2TemporalMerge,
    )

    if split_latent:
        mode = {"chunking_mode": "auto"}
        if chunk_limit is not None:
            limit = chunk_limit(latent)
            if limit is not None:
                mode = {"chunking_mode": "manual", "frames_per_chunk": limit}
        chunks, overlap = SeedVR2TemporalChunk.execute(latent, 2, mode).result
    else:
        chunks, overlap = [latent], 0

    samples = []
    for chunk in chunks:
        pos, neg = SeedVR2Conditioning.execute(model, chunk).result
        result = KSampler().sample(model, seed, 1, 1.0, "euler", "simple", pos, neg, chunk)
        samples.append(result[0])
    if len(samples) == 1:
        return samples[0]
    return SeedVR2TemporalMerge.execute(samples, [overlap])[0]


class SeedVR2LongVideoRestore:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE",),
            "images": ("IMAGE",),
            "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 8.0, "step": 0.05}),
            "max_megapixels": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.1,
                "tooltip": "0 uses the scale above. 2 caps delivery near 1080p. Never downscales the source."}),
            "processing_scale": ("FLOAT", {"default": 0.7, "min": 0.25, "max": 1.0, "step": 0.025,
                "tooltip": "Fraction of output width and height processed by SeedVR2. 1 restores at full size. Lower values use Lanczos for the remaining enlargement."}),
            "source_mix": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Fraction of the resized original in each restored frame. 1 skips the restoration pass."}),
            "source_detail": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Recover fine contrast from the original. Lower for noisy or heavily compressed material."}),
            "color_correction": (["lab", "wavelet", "adain", "none"],),
            "tile_size": ("INT", {"default": 768, "min": 256, "max": 1536, "step": 64}),
            "split_latent": ("BOOLEAN", {"default": True,
                "tooltip": "Let native SeedVR2 split sampling according to free VRAM. Disable when the whole window fits."}),
            "seed": ("INT", {"default": 959948902156062, "min": 0, "max": 0xffffffffffffffff,
                             "control_after_generate": False}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "restore"
    CATEGORY = "SeedVR2/Long Video"

    def restore(self, model, vae, images, scale, max_megapixels, processing_scale,
                source_mix, source_detail, color_correction, tile_size, split_latent, seed,
                chunk_limit=None):
        from nodes import VAEEncodeTiled, VAEDecodeTiled
        from comfy_extras.nodes_seedvr import SeedVR2PostProcessing, SeedVR2Preprocess

        if images.ndim != 4 or not len(images) or images.shape[-1] != 3:
            raise ValueError("Expected a batch of RGB frames.")
        working, output = _sizes(*images.shape[1:3], scale, max_megapixels, processing_scale)
        if source_mix == 1:
            baseline = _resize(images, output)
            if source_detail and baseline is images:
                baseline = images.clone()
            return (_finish(baseline, images, baseline, output, 0, source_detail),)

        print(f"[SeedVR2 Long Video] {len(images)} frames, restore at {working[1]}x{working[0]}, "
              f"deliver at {output[1]}x{output[0]}, source mix {source_mix:g}")
        reference = _resize(images, working)
        padded = SeedVR2Preprocess.execute(reference)[0]
        latent = VAEEncodeTiled().encode(vae, padded, tile_size, 64)[0]
        del padded
        sampled = _sample(model, latent, seed, split_latent, chunk_limit)
        del latent
        decoded = VAEDecodeTiled().decode(vae, sampled, tile_size, 64)[0]
        del sampled
        restored = SeedVR2PostProcessing.execute(decoded, reference, color_correction)[0]
        del decoded
        if len(restored) != len(images) or restored.shape[1:3] != working:
            raise RuntimeError("SeedVR2 returned an unexpected video shape. Check the model and VAE.")
        if working != output:
            reference = None
            restored = _resize(restored, output)
        return (_finish(restored, images, reference, output, source_mix, source_detail),)
