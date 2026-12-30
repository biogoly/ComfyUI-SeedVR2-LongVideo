"""Frame interpolation on a VHS stream, including time intervals between batches."""

import math

import torch

from .scene import SceneDetector


def _native_interpolate(model, images, multiplier):
    # Keep the original 1.x workflows usable on Comfy builds without RIFE.
    from comfy_extras.nodes_frame_interpolation import FrameInterpolate

    return FrameInterpolate.execute(model, images, multiplier)[0]


def _cuts(images, threshold):
    if threshold <= 0:
        return []
    # Mean RGB change on a small grid. Work on the actual input pairs, including
    # the preceding batch's endpoint, so a cut on a batch boundary is identical.
    dy = max(1, images.shape[1] // 64)
    dx = max(1, images.shape[2] // 64)
    small = images[:, ::dy, ::dx, :3].float()
    change = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3))
    return torch.where(change >= threshold)[0].tolist()


class SeedVR2StreamFPS:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "meta_batch": ("VHS_BatchManager",),
                "source_fps": ("FLOAT", {"forceInput": True}),
                "multiplier": ("INT", {"default": 2, "min": 1, "max": 4,
                    "tooltip": "1 keeps the original cadence. 2 turns 24 fps into 48 fps."}),
                "cut_threshold": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Hold instead of morphing across large changes. Lower detects more cuts. 0 disables."}),
            },
            "optional": {"interp_model": ("INTERP_MODEL",), "profile": ("SEEDVR2_PROFILE",)},
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"},
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "apply"
    CATEGORY = "SeedVR2/Long Video"

    def apply(self, images, meta_batch, source_fps, multiplier=2, cut_threshold=0.35,
              interp_model=None, unique_id=None, prompt=None, profile=None):
        from .nodes import _batch_requeue_index

        m = int(multiplier)
        if m not in (1, 2, 3, 4) or not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Expected positive source FPS and a 1–4× multiplier.")
        if images.ndim != 4 or not len(images) or images.shape[-1] != 3:
            raise ValueError("Frame interpolation requires non-empty RGB image batches.")

        state = vars(meta_batch).setdefault("_seedvr2_fps", {})
        key = str(unique_id)
        previous = state.pop(key, None)
        if m == 1:
            return (images, source_fps)
        if interp_model is None:
            raise ValueError("Connect Load Frame Interpolation Model (RIFE) or set multiplier to 1.")
        if not _batch_requeue_index(meta_batch, prompt):
            previous = None
        elif previous is None or previous.shape != images[:1].shape:
            raise RuntimeError("Missing or mismatched interpolation endpoint. Restart the video queue.")

        # Each pair produces m frames excluding its right endpoint. Emit the first
        # frame once, then append the m-1 mids and the endpoint for every pair.
        # Only EOF has a hold, making the total N*m instead of (N-1)*m+1.
        final = meta_batch.has_closed_inputs
        count = len(images) * m - (m - 1 if previous is None else 0)
        count += (m - 1 if final else 0)
        out = images.new_empty((count, *images.shape[1:]))
        cursor = 0
        if previous is None:
            out[0] = images[0]
            cursor = 1
        else:
            previous = previous.to(images)

        # Bound temporary native RIFE batches to ~256 MiB of output at high
        # resolutions. VHS receives one tensor; no second full-size concatenation.
        bytes_per_pair = m * images[0].numel() * max(4, images.element_size())
        block_pairs = max(1, (256 * 1024**2) // bytes_per_pair)
        start = 0 if previous is not None else 1
        detector = None
        if profile is not None and profile.enhanced and cut_threshold > 0:
            # The carried endpoint is all the history needed. Reuse the
            # detector across native blocks but never across separate videos.
            detector = SceneDetector(cut_threshold)
            anchor = previous[0] if previous is not None else images[0]
            detector.update(anchor.detach().cpu().float().numpy())
        while start < len(images):
            stop = min(len(images), start + block_pairs)
            if start == 0:
                block = torch.cat((previous, images[:stop]))
            else:
                block = images[start - 1:stop]
            left = 0
            if detector is None:
                cuts = _cuts(block, cut_threshold)
            else:
                cuts = [i for i, frame in enumerate(block[1:])
                        if detector.update(frame.detach().cpu().float().numpy())]
            for right in cuts + [len(block) - 1]:
                if right > left:
                    generated = _native_interpolate(interp_model, block[left:right + 1], m)
                    size = (right - left) * m
                    if len(generated) != size + 1:
                        raise RuntimeError("Unexpected frame count from ComfyUI FrameInterpolate.")
                    out[cursor:cursor + size] = generated[1:]
                    del generated
                    cursor += size
                if right < len(block) - 1:
                    out[cursor:cursor + m - 1] = block[right]
                    out[cursor + m - 1] = block[right + 1]
                    cursor += m
                left = right + 1
            start = stop

        if final:
            out[cursor:] = images[-1]
        else:
            state[key] = images[-1:].detach().to("cpu", copy=True)
        return (out, source_fps * m)
