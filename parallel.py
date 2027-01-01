"""Schedule existing SeedVR2 windows, then join their results in source order."""

from dataclasses import dataclass

import torch

from .gpu_client import GPUWorker
from .detail import DetailPass
from .quality import EnhancedPass, Profile
from .restore import SeedVR2LongVideoRestore, _auto_limit


@dataclass(frozen=True)
class WindowPlan:
    frames: int
    overlap: int
    secondary: str | None


def _secondary_gpu():
    from comfy.model_management import get_torch_device

    primary = get_torch_device()
    if primary.type != "cuda" or not torch.version.cuda or torch.cuda.device_count() < 2:
        raise RuntimeError("ComfyUI needs two visible NVIDIA GPUs")
    index = primary.index if primary.index is not None else torch.cuda.current_device()
    for other in range(torch.cuda.device_count()):
        if other == index or torch.cuda.get_device_capability(other) != torch.cuda.get_device_capability(index):
            continue
        # UUIDs survive CUDA_VISIBLE_DEVICES reordering and --default-device.
        uuid = getattr(torch.cuda.get_device_properties(other), "uuid", None)
        if uuid:
            return "GPU-" + str(uuid).removeprefix("GPU-")
    raise RuntimeError("no second GPU with a matching CUDA compute capability and device UUID")


class SeedVR2GPUPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "window_frames": ("INT", {"forceInput": True}),
            "overlap_frames": ("INT", {"forceInput": True}),
            "dual_gpu": ("BOOLEAN", {"default": False,
                "tooltip": "Restore two consecutive windows at once on compatible NVIDIA GPUs. "
                           "Uses more system RAM. Automatically falls back to one GPU."}),
        }}

    RETURN_TYPES = ("INT", "SEEDVR2_WINDOW_PLAN")
    RETURN_NAMES = ("frames_per_batch", "plan")
    FUNCTION = "plan"
    CATEGORY = "SeedVR2/Long Video"

    def plan(self, window_frames, overlap_frames, dual_gpu=False):
        if (window_frames < 5 or window_frames % 4 != 1 or overlap_frames % 4
                or not 0 <= overlap_frames <= window_frames // 2):
            raise ValueError("Connect window size and overlap from SeedVR2 Long Video Input.")
        secondary = None
        if dual_gpu:
            try:
                secondary = _secondary_gpu()
            except Exception as exc:
                print(f"[SeedVR2 Long Video] Single GPU fallback: {exc}.")
        batch = window_frames * (2 if secondary else 1)
        plan = WindowPlan(window_frames, overlap_frames, secondary)
        return {"ui": {"frames_per_batch": [batch]}, "result": (batch, plan)}


class SeedVR2WindowRestore:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = SeedVR2LongVideoRestore.INPUT_TYPES()["required"]
        return {"required": {
            **{key: inputs.pop(key) for key in ("model", "vae", "images")},
            "meta_batch": ("VHS_BatchManager",),
            "plan": ("SEEDVR2_WINDOW_PLAN",),
            **inputs,
            "join_mode": (["blend", "replace"],),
        }, "optional": {"detail_refiner": ("SEEDVR2_DETAIL",), "profile": ("SEEDVR2_PROFILE",)},
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames_to_write",)
    FUNCTION = "restore"
    CATEGORY = "SeedVR2/Long Video"

    def restore(self, model, vae, images, meta_batch, plan, join_mode="blend",
                unique_id=None, prompt=None, detail_refiner=None, profile=None, **settings):
        from .nodes import SeedVR2BatchOverlapIn, SeedVR2BatchOverlapOut, _batch_requeue_index

        index = _batch_requeue_index(meta_batch, prompt)
        final = meta_batch.has_closed_inputs
        key = str(unique_id)
        # Each VHS manager owns its worker until EOF. A None entry disables
        # further attempts after failure, even if later requeues have two windows.
        workers = vars(meta_batch).setdefault("_seedvr2_workers", {})
        refiners = vars(meta_batch).setdefault("_seedvr2_refiners", {})
        if not index:
            refiners.pop(key, None)
            stale = workers.pop(key, None)
            if stale is not None:
                stale.close()
        worker = workers.get(key)

        def fallback(exc):
            nonlocal worker
            print(f"[SeedVR2 Long Video] Single GPU fallback for the rest of this video: {exc}")
            if worker is not None:
                worker.close()
            worker = workers[key] = None

        complete = False
        try:
            if profile is not None:
                if detail_refiner is not None:
                    raise ValueError("Connect either Quality Presets or the legacy Detail Refiner, not both.")
                detail_refiner = profile.prepare(settings)
            if detail_refiner is not None and key not in refiners:
                factory = EnhancedPass if isinstance(detail_refiner, Profile) else DetailPass
                refiners[key] = factory(detail_refiner)
            batch = meta_batch.frames_per_batch
            if (batch not in (plan.frames, 2 * plan.frames) or not 0 < len(images) <= batch
                    or (not final and len(images) != batch)):
                raise ValueError("Connect GPU Mode to the VHS manager and restore node. Check the video loader.")
            parts = images.split(plan.frames)
            prepared = []
            for i, part in enumerate(parts):
                last = final and i == len(parts) - 1
                window, count = SeedVR2BatchOverlapIn.prepare(
                    part, meta_batch, plan.overlap, key, index or i, last)
                prepared.append((window, count, last))

            single = SeedVR2LongVideoRestore()

            def local(window, limit=None):
                return single.restore(model, vae, window, chunk_limit=limit, **settings)[0]

            if (len(parts) == 2 and plan.secondary and settings["source_mix"] != 1
                    and (worker is not None or key not in workers)):
                try:
                    if worker is None:
                        worker = GPUWorker(plan.secondary, prompt, key, model, vae)
                        workers[key] = worker
                    worker.submit(prepared[1][0], settings)
                except Exception as exc:
                    fallback(exc)

            limit = None

            def share_limit(latent):
                nonlocal limit
                try:
                    # Auto clips to the probed length. The second window can
                    # be longer because the first one has no leading context.
                    limit = _auto_limit(latent, max(len(x) for x, _, _ in prepared))
                    worker.set_limit(limit)
                except Exception as exc:
                    fallback(exc)
                return limit

            outputs = []
            for i, (window, count, last) in enumerate(prepared):
                if not i:
                    restored = local(window, share_limit if worker and len(parts) == 2 else None)
                elif worker is not None:
                    try:
                        restored = worker.result()
                    except Exception as exc:
                        fallback(exc)
                        restored = local(window, lambda _: limit)
                else:
                    restored = local(window)
                emitted, = SeedVR2BatchOverlapOut.join(
                    restored, count, meta_batch, plan.overlap, join_mode, key, index or i, last)
                # Join emits the prefix of the unpadded input, including any
                # withheld timestamps. Refine each timestamp once, before RIFE.
                if detail_refiner is not None:
                    emitted = refiners[key].apply(window[:len(emitted)], emitted)
                outputs.append(emitted)
                del restored

            result = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
            # Flush once per VHS batch, after both windows have been joined.
            # The overlay goes to the node UI only. RIFE receives clean frames.
            preview = getattr(refiners.get(key), "preview", None)
            entries = preview.flush() if preview is not None else []
            complete = True
            if entries:
                return {"ui": {"images": entries}, "result": (result,)}
            return (result,)
        finally:
            if final or not complete:
                refiners.pop(key, None)
                workers.pop(key, None)
                if worker is not None:
                    worker.close()
