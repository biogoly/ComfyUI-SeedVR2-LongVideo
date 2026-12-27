"""Host side of the private, one-job-at-a-time SeedVR2 worker."""

from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

import torch

from .gpu_worker import frame_buffer, tensor
from .restore import _sizes


def _configuration(gpu, prompt, key, model, vae):
    import nodes
    import folder_paths
    from comfy import memory_management, model_management
    from comfy.cli_args import args

    def loader(name, expected):
        connection = prompt[key]["inputs"][name]
        node = prompt[connection[0]]
        if connection[1] != 0 or node["class_type"] != expected:
            raise ValueError(f"Dual GPU requires a direct {expected} connection")
        return node["inputs"]

    unet = loader("model", "UNETLoader")
    encoder = loader("vae", "VAELoader")
    if unet["weight_dtype"] != "default" or getattr(model, "patches", None):
        raise ValueError("Dual GPU needs an unpatched model with default weight dtype")
    device = model_management.get_torch_device()
    if model.load_device != device or vae.device != device:
        raise ValueError("Model and VAE must both use the primary GPU")
    if getattr(sys, "frozen", False):
        raise RuntimeError("A standalone Python interpreter is required")

    # Reproduce numerical and memory options, never server or device flags.
    options = """
        disable_pinned_memory disable_nvml_pressure disable_cuda_malloc cuda_malloc
        force_fp16 force_fp32 fp16_unet fp32_unet fp64_unet bf16_unet supports_fp8_compute
        fp16_vae fp32_vae bf16_vae fp16_intermediates disable_xformers
        use_split_cross_attention use_quad_cross_attention use_pytorch_cross_attention
        use_sage_attention use_flash_attention use_ck_attention force_upcast_attention
        dont_upcast_attention deterministic highvram lowvram novram gpu_only
        disable_smart_memory fast_disk disable_fast_disk disable_cuda_graphs
    """
    flags = ["--" + opt.replace("_", "-") for opt in options.split() if getattr(args, opt, False)]
    for dtype in ("fp8_e4m3fn", "fp8_e5m2", "fp8_e8m0fnu"):
        if getattr(args, dtype + "_unet", False):
            flags.append(f"--{dtype}-unet")
    for opt in ("reserve_vram", "vram_headroom"):
        if getattr(args, opt, None) is not None:
            flags.extend(["--" + opt.replace("_", "-"), str(getattr(args, opt))])
    if getattr(args, "fast", None):
        flags.extend(["--fast", *(feature.value for feature in args.fast)])
    dynamic = bool(getattr(memory_management, "aimdo_enabled", False))
    if not dynamic:
        flags.append("--disable-dynamic-vram")
    return {
        "core": str(Path(nodes.__file__).resolve().parent),
        "gpu": gpu, "dynamic": dynamic, "flags": flags,
        "diffusion_models": folder_paths.get_full_path_or_raise("diffusion_models", unet["unet_name"]),
        "vae": folder_paths.get_full_path_or_raise("vae", encoder["vae_name"]),
    }


class GPUWorker:
    def __init__(self, gpu, prompt, key, model, vae):
        config = _configuration(gpu, prompt, key, model, vae)
        self.temp = tempfile.TemporaryDirectory(prefix="seedvr2-")
        self.root = Path(self.temp.name)
        self.buffer = self.process = None
        try:
            args = [sys.executable, "-B", "-s", "-u", str(Path(__file__).with_name("gpu_worker.py"))]
            with (self.root / "worker.log").open("wb") as log:
                self.process = subprocess.Popen(
                    args, cwd=self.root, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._send(config)
        except BaseException:
            self.close()
            raise
        print(f"[SeedVR2 Long Video] Dual GPU enabled. Started worker {self.process.pid}.")

    def _send(self, data):
        if self.process.poll() is not None:
            self._failed()
        try:
            self.process.stdin.write((json.dumps(data) + "\n").encode("ascii"))
            self.process.stdin.flush()
        except OSError:
            self._failed()

    def _failed(self):
        with (self.root / "worker.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - 1024))
            tail = log.read().decode(errors="replace").strip().splitlines()
        reason = next((line for line in reversed(tail) if "Error:" in line or "Exception:" in line), "")
        raise RuntimeError(f"GPU worker exited ({self.process.poll()})" + (f", {reason}" if reason else ""))

    def submit(self, window, settings):
        if self.process.poll() is not None:
            self._failed()
        if window.dtype != torch.float32:
            raise ValueError("Dual GPU requires float32 VHS input")
        _, output = _sizes(*window.shape[1:3], settings["scale"],
                           settings["max_megapixels"], settings["processing_scale"])
        self.target = (len(window), *output, 3)
        shapes = [tuple(window.shape), self.target]
        tag = "seedvr2-" + uuid.uuid4().hex
        self.buffer = frame_buffer(self.root / "frames", tag, shapes, True)
        tensor(self.buffer, window.shape).copy_(window)
        self._send({"shapes": shapes, "tag": tag, "settings": settings})

    def set_limit(self, limit):
        self._send(limit)

    def result(self):
        from comfy.model_management import throw_exception_if_processing_interrupted

        done = self.root / "done"
        timeout = time.monotonic() + 600
        while not done.exists():
            throw_exception_if_processing_interrupted()
            if self.process.poll() is not None:
                self._failed()
            if time.monotonic() > timeout:
                raise TimeoutError("Timed out waiting for the second GPU")
            time.sleep(0.05)
        done.unlink()
        result = tensor(self.buffer, self.target).clone()
        self.buffer.close()
        self.buffer = None
        print("[SeedVR2 Long Video] Second GPU finished its window.")
        return result

    def close(self):
        proc = self.process
        if proc is not None:
            with suppress(OSError):
                proc.stdin.close()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self.process = None
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None
        with suppress(OSError):
            self.temp.cleanup()
