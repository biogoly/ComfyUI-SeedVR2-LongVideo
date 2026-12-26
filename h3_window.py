"""Supply H3 with the same time window of source frames and conditioning audio."""

import math
import subprocess
from pathlib import Path

import torch


def _audio_window(source_video, first_frame, frame_count, fps):
    """Decode just the first audio track in this window. Remux uses the original file."""
    from .nodes import SeedVR2RemuxOriginalAudio

    path = Path(source_video)
    if not path.is_file():
        raise FileNotFoundError(f"H3 source video not found: {path}")

    rate = 32000  # Native sample rate of MiniMaxH3AudioVAE.
    # Input-side seeking avoids decoding from frame zero on every VHS requeue.
    # Use timestamps to preserve a delayed soundtrack's leading silence.
    cmd = [
        SeedVR2RemuxOriginalAudio._ffmpeg(), "-nostdin", "-v", "error",
        "-ss", f"{first_frame / fps:.9f}", "-t", f"{frame_count / fps:.9f}",
        "-i", str(path.resolve()), "-map", "0:a:0",
        "-af", f"aresample={rate}:async=1:first_pts=0",
        "-ac", "2", "-f", "f32le", "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        if "matches no streams" in error:
            return None
        raise RuntimeError(f"Could not decode H3 conditioning audio: {error}")
    if not result.stdout:
        return None

    # FFmpeg can end on a codec packet boundary or reach the end of a short
    # soundtrack. Keep exactly the window's duration, padding missing samples.
    samples = max(1, round(frame_count * rate / fps))
    pcm = torch.frombuffer(bytearray(result.stdout), dtype=torch.float32).view(-1, 2)
    count = min(samples, len(pcm))
    waveform = torch.zeros((1, 2, samples), dtype=torch.float32)
    waveform[0, :, :count] = pcm[:count].T
    return {"waveform": waveform, "sample_rate": rate}


class SeedVR2H3Window:
    """Reuse the source overlap logic but let H3 handle its own temporal padding."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "meta_batch": ("VHS_BatchManager",),
                "source_video": ("STRING", {"forceInput": True}),
                "source_fps": ("FLOAT", {"forceInput": True}),
                "overlap_frames": ("INT", {"forceInput": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"},
        }

    RETURN_TYPES = ("IMAGE", "INT", "AUDIO")
    RETURN_NAMES = ("images", "valid_frame_count", "audio")
    FUNCTION = "apply"
    CATEGORY = "SeedVR2/Long Video"

    def apply(self, images, meta_batch, source_video, source_fps, overlap_frames,
              unique_id=None, prompt=None):
        from .nodes import SeedVR2BatchOverlapIn, _batch_requeue_index

        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("H3 requires a positive source frame rate.")
        combined, valid_count = SeedVR2BatchOverlapIn().apply(
            images, meta_batch, overlap_frames, unique_id, prompt
        )
        requeue = _batch_requeue_index(meta_batch, prompt)
        carry = valid_count - len(images)
        first_frame = requeue * meta_batch.frames_per_batch - carry
        audio = _audio_window(source_video, first_frame, valid_count, source_fps)
        return combined[:valid_count], valid_count, audio
