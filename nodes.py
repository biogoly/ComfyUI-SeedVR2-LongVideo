import json
import math
import shutil
import subprocess
from functools import lru_cache
from fractions import Fraction
from pathlib import Path

import torch
import folder_paths

from .h3_window import SeedVR2H3Window
from .interpolation import SeedVR2StreamFPS
from .restore import SeedVR2LongVideoRestore
from .parallel import SeedVR2GPUPlan, SeedVR2WindowRestore
from .detail import SeedVR2DetailRefiner
from .quality import SeedVR2FocusProfile, SeedVR2QualityProfile

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mpg", ".mpeg"}


def _input_videos():
    root = Path(folder_paths.get_input_directory())
    items = []
    if root.exists():
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                try:
                    items.append(p.relative_to(root).as_posix())
                except ValueError:
                    items.append(str(p))
    return sorted(items)


def _resolve_input_video(video):
    p = Path(video)
    if not p.is_absolute():
        p = Path(folder_paths.get_input_directory()) / p
    return p.resolve()


def _probe_video(path):
    # OpenCV is already a VideoHelperSuite dependency and reports the same nominal
    # CFR-style FPS that VHS normally uses when force_rate=0.
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video: {path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frames = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
        finally:
            cap.release()
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Video FPS could not be determined")
        duration = frames / fps if frames > 0 else 0.0
        return fps, frames, duration
    except Exception as cv_err:
        # Fallback to ffprobe if OpenCV is unavailable/broken.
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise RuntimeError(f"Video probe failed via OpenCV ({cv_err}) and ffprobe is unavailable")
        cmd = [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-of", "json", str(path)
        ]
        streams = json.loads(subprocess.check_output(cmd)).get("streams", [])
        if not streams:
            raise RuntimeError(f"No video stream in {path}")
        stream = streams[0]
        for field in ("avg_frame_rate", "r_frame_rate"):
            try:
                fps = float(Fraction(stream.get(field, "0")))
            except (ValueError, ZeroDivisionError):
                continue
            if math.isfinite(fps) and fps > 0:
                break
        else:
            raise RuntimeError(f"Cannot determine frame rate of {path}")
        count = str(stream.get("nb_frames", ""))
        frames = int(count) if count.isdigit() else 0
        seconds = stream.get("duration")
        duration = float(seconds) if seconds and seconds != "N/A" else frames / fps
        if frames <= 0 and duration > 0:
            frames = int(round(duration * fps))
        return fps, frames, duration


@lru_cache(maxsize=16)
def _cached_probe(path, mtime_ns, size):
    return _probe_video(path)


def _batch_requeue_index(meta_batch, prompt):
    """Read VHS's requeue counter from the BatchManager prompt node when possible."""
    if prompt is None or meta_batch is None:
        return 0
    uid = getattr(meta_batch, "unique_id", None)
    if uid is None:
        return 0
    for key in (uid, str(uid)):
        try:
            return int(prompt[key]["inputs"].get("requeue", 0))
        except Exception:
            pass
    return 0


class SeedVR2LongVideoInput:
    """Select a Comfy input video and derive the nearest 4n+1 VHS MetaBatch size from seconds."""

    @classmethod
    def INPUT_TYPES(cls):
        videos = _input_videos()
        if not videos:
            videos = [""]
        return {
            "required": {
                "video": (videos,),
                "chunk_seconds": ("FLOAT", {"default": 2.0, "min": 0.20, "max": 60.0, "step": 0.05}),
                "overlap_frames": ("INT", {"default": 8, "min": 0, "max": 128, "step": 4}),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "INT", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("source_path", "fps", "source_frames", "duration", "frames_per_batch", "overlap_frames")
    FUNCTION = "probe"
    CATEGORY = "SeedVR2/Long Video"

    def probe(self, video, chunk_seconds, overlap_frames):
        path = _resolve_input_video(video)
        if not path.is_file():
            raise FileNotFoundError(f"Input video not found: {path}")
        stat = path.stat()
        fps, total_frames, duration = _cached_probe(path, stat.st_mtime_ns, stat.st_size)

        # Choose the nearest SeedVR2-friendly 4n+1 frame count to the requested duration.
        # This keeps chunk_seconds intuitive while preserving SeedVR2's temporal shape.
        target = max(5.0, fps * float(chunk_seconds))
        n = max(1, int(math.floor(((target - 1.0) / 4.0) + 0.5)))
        frames_per_batch = 4 * n + 1

        # Outer overlap must be a multiple of four so prepending it keeps 4n+1 valid.
        overlap_frames = max(0, (int(overlap_frames) // 4) * 4)
        # Prevent pathological overlap; normally 8 with 49-61 frame chunks is ideal.
        max_overlap = max(0, ((frames_per_batch // 2) // 4) * 4)
        overlap_frames = min(overlap_frames, max_overlap)

        print(
            f"[SeedVR2 Long Video] {path.name}: {fps:.6g} fps, {total_frames} frames, "
            f"{duration:.3f}s | window={frames_per_batch} new frames, overlap={overlap_frames}"
        )
        return {
            "ui": {"fps": [fps], "frames_per_batch": [frames_per_batch],
                   "actual_chunk_seconds": [frames_per_batch / fps]},
            "result": (str(path), fps, total_frames, duration, frames_per_batch, overlap_frames),
        }

    @classmethod
    def IS_CHANGED(cls, video, chunk_seconds, overlap_frames):
        # A cached first batch can point at a manager that has already reached EOF.
        # Refresh the stream even if a second run changes only downstream settings.
        return float("nan")


class SeedVR2BatchOverlapIn:
    """
    Prepend source frames deferred from the previous MetaBatch, then pad only the
    final partial model window to the next 4n+1 count. State lives on the VHS
    BatchManager object and is reset on a fresh (requeue=0) run.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "meta_batch": ("VHS_BatchManager",),
                "overlap_frames": ("INT", {"default": 8, "min": 0, "max": 128, "step": 4}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images_with_context", "valid_frame_count")
    FUNCTION = "apply"
    CATEGORY = "SeedVR2/Long Video"

    def apply(self, images, meta_batch, overlap_frames, unique_id=None, prompt=None):
        requeue = _batch_requeue_index(meta_batch, prompt)
        return self.prepare(images, meta_batch, overlap_frames, unique_id, requeue,
                            getattr(meta_batch, "has_closed_inputs", False))

    @staticmethod
    def prepare(images, meta_batch, overlap_frames, unique_id, requeue, final):
        k = max(0, int(overlap_frames))

        if not hasattr(meta_batch, "_seedvr2_lv_state"):
            meta_batch._seedvr2_lv_state = {}
        state = meta_batch._seedvr2_lv_state
        key = str(unique_id)

        # Fresh manual queue or a restarted/aborted run: never reuse stale carry frames.
        if requeue == 0:
            state.pop(key, None)

        carry = state.pop(key, None)
        if requeue and k and carry is None:
            raise RuntimeError("Source overlap lost between batches. Restart the video queue.")
        current = images
        if carry is not None and k > 0:
            carry = carry.to(device=current.device, dtype=current.dtype)
            combined = torch.cat((carry, current), dim=0)
        else:
            combined = current

        valid_count = int(combined.shape[0])
        if valid_count <= 0:
            raise RuntimeError("SeedVR2 overlap node received an empty image batch")

        # Store only unpadded current source frames for the next pass.
        if k > 0 and not final:
            if k >= len(current):
                raise ValueError("Overlap must be shorter than the number of new frames per batch.")
            state[key] = current[-k:].detach().to("cpu", copy=True)
        else:
            state.pop(key, None)

        # SeedVR2's temporal VAE is happiest with 4n+1 pixel frames. Regular batches
        # already satisfy this (and +8 overlap preserves it); pad only irregular tails.
        pad = (1 - valid_count) % 4
        if pad:
            tail = combined[-1:].expand(pad, *combined.shape[1:])
            combined = torch.cat((combined, tail), dim=0)

        return (combined, valid_count)


class SeedVR2BatchOverlapOut:
    """
    Withhold K timestamps until they have future context. Blend both restorations
    of those timestamps or use the second pass, then discard any model padding.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "valid_frame_count": ("INT", {"default": 1, "min": 1, "max": 1_000_000}),
                "meta_batch": ("VHS_BatchManager",),
                "overlap_frames": ("INT", {"default": 8, "min": 0, "max": 128, "step": 4}),
            },
            "optional": {
                "join_mode": (["replace", "blend"], {"default": "replace",
                    "tooltip": "Blend two restorations of each shared frame. Replace preserves the v1.4 join."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames_to_write",)
    FUNCTION = "apply"
    CATEGORY = "SeedVR2/Long Video"

    def apply(self, images, valid_frame_count, meta_batch, overlap_frames,
              join_mode="replace", unique_id=None, prompt=None):
        return self.join(images, valid_frame_count, meta_batch, overlap_frames, join_mode,
                         unique_id, _batch_requeue_index(meta_batch, prompt),
                         getattr(meta_batch, "has_closed_inputs", False))

    @staticmethod
    def join(images, valid_frame_count, meta_batch, overlap_frames, join_mode,
             unique_id, requeue, final):
        valid_count = int(valid_frame_count)
        if not 0 < valid_count <= len(images):
            raise ValueError(f"Expected {valid_count} restored frames but received {len(images)}.")
        real = images[:valid_count]
        k = max(0, int(overlap_frames))
        if not final and k >= valid_count:
            raise ValueError("Overlap leaves no frames for Video Combine. Reduce overlap_frames.")
        state = vars(meta_batch).setdefault("_seedvr2_restored", {})
        key = str(unique_id)
        previous = state.pop(key, None)
        emitted = real if final or not k else real[:-k]
        if k and join_mode == "blend":
            if requeue:
                if previous is None or previous.shape != emitted[:k].shape:
                    raise RuntimeError("Missing or mismatched overlap. Restart the video queue.")
                # Same timestamps, different model contexts. Keep the more reliable
                # shoulders, easing between the two predictions in the middle.
                t = torch.linspace(0, 1, k, device=real.device)
                weight = 0.5 - 0.5 * torch.cos(torch.pi * (2 * t - 0.5).clamp(0, 1))
                head = torch.lerp(previous.to(real), emitted[:k], weight.to(real).view(k, 1, 1, 1))
                emitted = torch.cat((head, emitted[k:]))
            if not final:
                state[key] = real[-k:].detach().to("cpu", copy=True)
        return (emitted,)


class SeedVR2RemuxOriginalAudio:
    """Mux the untouched source audio streams onto VHS's completed video without re-encoding video."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "processed_video": ("VHS_FILENAMES",),
                "source_video": ("STRING", {"default": ""}),
                "filename_prefix": ("STRING", {"default": "video/Upscaled_seedVR2_final"}),
                "container": (["mp4", "mkv", "same"], {"default": "mp4"}),
                "audio_mode": (["copy", "aac_320k"], {"default": "copy"}),
                "delete_intermediate": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("final_video",)
    FUNCTION = "remux"
    OUTPUT_NODE = True
    CATEGORY = "SeedVR2/Long Video"

    @staticmethod
    def _ffmpeg():
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
        raise RuntimeError("ffmpeg was not found. Install ffmpeg or imageio-ffmpeg.")

    @staticmethod
    def _next_output(prefix, ext):
        output_root = Path(folder_paths.get_output_directory()).resolve()
        rel = Path(prefix)
        folder = (output_root / rel.parent).resolve()
        if not folder.is_relative_to(output_root):
            raise ValueError("filename_prefix must be inside the ComfyUI output directory.")
        folder.mkdir(parents=True, exist_ok=True)
        stem = rel.name or "Upscaled_seedVR2_final"
        candidate = folder / f"{stem}.{ext}"
        if not candidate.exists():
            return candidate
        i = 1
        while True:
            candidate = folder / f"{stem}_{i:05d}.{ext}"
            if not candidate.exists():
                return candidate
            i += 1

    def remux(self, processed_video, source_video, filename_prefix, container, audio_mode, delete_intermediate):
        # During MetaBatch's unfinished requeues VHS intentionally returns an empty file list.
        try:
            saved, files = processed_video
        except (TypeError, ValueError):
            return ("",)
        files = list(files or [])
        if not files:
            return ("",)

        candidates = [Path(f) for f in files if Path(f).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}]
        if not candidates:
            return ("",)
        video_in = candidates[-1]
        source = Path(source_video)
        if not source.exists():
            raise FileNotFoundError(f"Original source video not found for audio remux: {source}")

        ext = video_in.suffix.lstrip(".").lower() if container == "same" else container
        out = self._next_output(filename_prefix, ext)
        ffmpeg = self._ffmpeg()

        def build(audio_copy=True):
            cmd = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(video_in), "-i", str(source),
                "-map", "0:v:0", "-map", "1:a?",
                "-c:v", "copy",
            ]
            if audio_copy:
                cmd += ["-c:a", "copy"]
            else:
                cmd += ["-c:a", "aac", "-b:a", "320k"]
            cmd += ["-map_metadata", "0", "-map_chapters", "1"]
            if ext == "mp4":
                cmd += ["-movflags", "+faststart"]
            cmd.append(str(out))
            return cmd

        want_copy = audio_mode == "copy"
        try:
            subprocess.run(build(want_copy), check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            # MP4 in particular may reject Opus/PCM/etc. Preserve video bit-for-bit and
            # only fall back to high-bitrate AAC when stream-copy is container-incompatible.
            if want_copy and ext == "mp4":
                subprocess.run(build(False), check=True, capture_output=True)
            else:
                err = e.stderr.decode(errors="replace") if e.stderr else str(e)
                raise RuntimeError(f"Audio remux failed: {err}")

        if delete_intermediate and not saved:
            temp = Path(folder_paths.get_temp_directory()).resolve()
            for f in files:
                p = Path(f)
                try:
                    resolved = p.resolve()
                    if (p.is_file() and resolved.is_relative_to(temp)
                            and resolved not in (source.resolve(), out.resolve())):
                        p.unlink()
                except OSError as err:
                    print(f"[SeedVR2 Long Video] Could not remove temporary file {p}: {err}")

        print(f"[SeedVR2 Long Video] Final muxed video: {out}")
        # ComfyUI history must point at the finished asset, even when the
        # temporary VHS video has already been removed.
        root = Path(folder_paths.get_output_directory()).resolve()
        subfolder = out.parent.relative_to(root)
        entry = {"filename": out.name, "type": "output",
                 "subfolder": subfolder.as_posix() if subfolder.parts else ""}
        return {"ui": {"images": [entry], "animated": (True,)}, "result": (str(out),)}


NODE_CLASS_MAPPINGS = {
    "SeedVR2FocusProfile": SeedVR2FocusProfile,
    "SeedVR2QualityProfile": SeedVR2QualityProfile,
    "SeedVR2DetailRefiner": SeedVR2DetailRefiner,
    "SeedVR2GPUPlan": SeedVR2GPUPlan,
    "SeedVR2WindowRestore": SeedVR2WindowRestore,
    "SeedVR2H3Window": SeedVR2H3Window,
    "SeedVR2StreamFPS": SeedVR2StreamFPS,
    "SeedVR2LongVideoRestore": SeedVR2LongVideoRestore,
    "SeedVR2LongVideoInput": SeedVR2LongVideoInput,
    "SeedVR2BatchOverlapIn": SeedVR2BatchOverlapIn,
    "SeedVR2BatchOverlapOut": SeedVR2BatchOverlapOut,
    "SeedVR2RemuxOriginalAudio": SeedVR2RemuxOriginalAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SeedVR2FocusProfile": "Long Video · Quality and Focus",
    "SeedVR2QualityProfile": "Long Video · Quality Presets",
    "SeedVR2DetailRefiner": "Long Video · Face and Motion Detail",
    "SeedVR2GPUPlan": "Long Video · GPU Mode",
    "SeedVR2WindowRestore": "Long Video · SeedVR2 Windows",
    "SeedVR2H3Window": "Long Video · H3 Frames and Audio",
    "SeedVR2StreamFPS": "Long Video · Frame Rate (RIFE)",
    "SeedVR2LongVideoRestore": "Long Video · SeedVR2 Restoration",
    "SeedVR2LongVideoInput": "SeedVR2 Long Video Input / Chunk Control",
    "SeedVR2BatchOverlapIn": "SeedVR2 MetaBatch Context Overlap (In)",
    "SeedVR2BatchOverlapOut": "SeedVR2 MetaBatch Context Overlap (Out)",
    "SeedVR2RemuxOriginalAudio": "SeedVR2 Restore Original Audio (Stream Copy)",
}
