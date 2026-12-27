"""Private, single-device Comfy inference process. Never starts a server."""

import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import sys
import threading


def frame_buffer(path, tag, shapes, create):
    # Reuse the input buffer for the result once inference finishes. Windows
    # named mappings live in the paging file and vanish with the last handle.
    size = max(math.prod(shape) for shape in shapes) * 4
    if os.name == "nt":
        return mmap.mmap(-1, size, tagname=tag)
    with path.open("w+b" if create else "r+b") as f:
        if create:
            # Reserve the space before touching mapped pages. On Linux a
            # sparse file on a full volume can raise SIGBUS in the host.
            os.posix_fallocate(f.fileno(), 0, size)
        return mmap.mmap(f.fileno(), size)


def tensor(buffer, shape):
    import torch

    return torch.frombuffer(buffer, dtype=torch.float32, count=math.prod(shape)).view(shape)


def initialize(config):
    # Import core nodes before our extension, which also has a nodes.py file.
    sys.path.insert(0, config["core"])
    sys.argv = [sys.argv[0], *config["flags"]]
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy.cli_args import args
    import cuda_malloc  # noqa: F401 - initialize the allocator before torch
    import comfy_aimdo.control as aimdo

    reserve = None if args.reserve_vram is None else int(args.reserve_vram * 2**30)
    aimdo.init(simple_vram_headroom=reserve, nvml_pressure=not args.disable_nvml_pressure)
    import nodes
    import folder_paths
    import comfy.model_management as mm
    import comfy.memory_management
    import comfy.model_patcher
    import torch
    import cv2

    device = mm.get_torch_device()
    if device.type != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("Could not isolate one CUDA device")
    uuid = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    if "GPU-" + uuid != config["gpu"]:
        raise RuntimeError("Worker CUDA device differs from the requested GPU")
    if config["dynamic"]:
        if not aimdo.init_devices([(device.index, int(args.vram_headroom * 2**30))]):
            raise RuntimeError("Cannot initialize DynamicVRAM on second GPU")
        aimdo.set_log_none()
        comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True

    torch.set_num_threads(min(8, torch.get_num_threads()))
    cv2.setNumThreads(min(4, cv2.getNumThreads()))
    spec = importlib.util.spec_from_file_location("longvideo_restore", Path(__file__).with_name("restore.py"))
    restore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(restore)

    # Resolve the parent's exact files, including external model directories.
    def register(kind):
        file = Path(config[kind])
        folder_paths.add_model_folder_path(kind, str(file.parent), is_default=True)
        if not file.samefile(folder_paths.get_full_path_or_raise(kind, file.name)):
            raise RuntimeError(f"Could not match the selected {kind} file")
        return file.name

    with torch.inference_mode():
        model = nodes.UNETLoader().load_unet(register("diffusion_models"), "default")[0]
        vae = nodes.VAELoader().load_vae(register("vae"))[0]
    return restore, model, vae


def run_window(runtime, job):
    import torch

    restore, model, vae = runtime
    source, target = job["shapes"]

    def read_limit(latent):
        # Both VAEs can encode in parallel. Wait here for the primary's
        # decision so the worker never substitutes different temporal chunks.
        cap = json.loads(sys.stdin.readline())
        if restore._auto_limit(latent, source[0]) < min(cap, source[0]):
            raise RuntimeError("Second GPU has insufficient VRAM for the primary chunk size")
        return cap

    with frame_buffer(Path("frames"), job["tag"], job["shapes"], False) as buffer, torch.inference_mode():
        images = tensor(buffer, source)
        result, = restore.SeedVR2LongVideoRestore().restore(
            model, vae, images, chunk_limit=read_limit, **job["settings"])
        if list(result.shape) != target:
            raise RuntimeError("Unexpected secondary output dimensions")
        tensor(buffer, target).copy_(result)
        del images, result


def main():
    config = json.loads(sys.stdin.readline())
    runtime = initialize(config)
    while True:
        # Release the secondary even if cancellation happens between VHS
        # requeues and Comfy keeps the abandoned manager in its cache.
        timer = threading.Timer(300, os._exit, args=(0,))
        timer.daemon = True
        timer.start()
        line = sys.stdin.readline()
        timer.cancel()
        if not line:
            break
        run_window(runtime, json.loads(line))
        Path("done").touch()


if __name__ == "__main__":
    main()
