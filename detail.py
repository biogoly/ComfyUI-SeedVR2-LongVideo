"""Optional, source-aligned refinement after window joins and before RIFE."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class DetailSettings:
    face_strength: float
    max_face_size: int
    max_faces: int
    motion_strength: float
    temporal_strength: float


class SeedVR2DetailRefiner:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off preserves the original v2.1 output."}),
            "face_strength": ("FLOAT", {"default": 0.8, "min": 0., "max": 1., "step": .05,
                "tooltip": "Blend GFPGAN into small faces. Reduce for greater likeness. 0 skips detection."}),
            "max_face_size": ("INT", {"default": 112, "min": 32, "max": 512, "step": 8,
                "tooltip": "Fade out as face width approaches this many original video pixels."}),
            "max_faces": ("INT", {"default": 4, "min": 1, "max": 16,
                "tooltip": "Limit the number of face crops processed per source frame."}),
            "motion_strength": ("FLOAT", {"default": .45, "min": 0., "max": 1., "step": .05,
                "tooltip": "Recover moving edges from the original source. 0 disables the motion pass."}),
            "temporal_strength": ("FLOAT", {"default": .35, "min": 0., "max": .8, "step": .05,
                "tooltip": "Reuse a fraction of aligned detail when adjacent frames agree."}),
        }}

    RETURN_TYPES = ("SEEDVR2_DETAIL",)
    RETURN_NAMES = ("detail_refiner",)
    FUNCTION = "configure"
    CATEGORY = "SeedVR2/Long Video"

    def configure(self, enabled, face_strength, max_face_size, max_faces, motion_strength,
                  temporal_strength):
        if not enabled or not (face_strength or motion_strength):
            return (None,)
        return (DetailSettings(face_strength, max_face_size, max_faces,
                               motion_strength, temporal_strength),)


def _model_file(folder, filename):
    import folder_paths

    paths = [Path(folder_paths.models_dir) / folder]
    if folder in folder_paths.folder_names_and_paths:
        paths.extend(map(Path, folder_paths.get_folder_paths(folder)))
    return next((p / filename for p in paths if (p / filename).is_file()), None)


# Five standard FFHQ landmarks in a 512 x 512 aligned crop, in YuNet order.
_LANDMARKS = np.float32([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02],
                         [201.26, 371.41], [313.09, 371.15]])


def _alignment(points):
    """Fit only translation, rotation and uniform scale. Never stretch a face."""
    a = points - points.mean(axis=0)
    b = _LANDMARKS - _LANDMARKS.mean(axis=0)
    denom = (a * a).sum()
    if denom < 1:
        return None
    u = (a * b).sum() / denom
    v = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / denom
    linear = np.float32([[u, -v], [v, u]])
    return np.column_stack((linear, _LANDMARKS.mean(axis=0) - linear @ points.mean(axis=0)))


def _candidate(row, limit):
    x, y, w, h = row[:4]
    if not 12 <= w < limit or h < 12 or not np.isfinite(row).all():
        return None
    points = row[4:14].reshape(5, 2)
    eye_distance = np.linalg.norm(points[0] - points[1])
    if eye_distance < 5:
        return None
    # Avoid imposing a frontal face on a profile, or popping in at a size cutoff.
    factors = [(limit - w) / (limit * .28), (row[-1] - .80) / .10,
               (eye_distance / w - .18) / .22, (eye_distance - 5) / 4]
    weight = float(np.clip(min(factors), 0., 1.))
    if not weight:
        return None
    transform = _alignment(points)
    if transform is None:
        return None
    error = np.linalg.norm(points @ transform[:, :2].T + transform[:, 2] - _LANDMARKS, axis=1)
    weight *= float(np.clip((36 - error.mean()) / 15, 0, 1))
    if not weight:
        return None
    return (x + w / 2, y + h / 2, w, h), transform, weight


def _match(box, previous):
    """Consume at most one prior detection, with no tracking through missed frames."""
    x, y, w, h = box
    best = None
    distance = .65
    for i, (old, _, _) in enumerate(previous):
        ox, oy, ow, oh = old
        error = np.hypot((x - ox) / w, (y - oy) / h)
        if .67 < w / ow < 1.5 and .67 < h / oh < 1.5 and error < distance:
            best, distance = i, error
    return previous.pop(best) if best is not None else None


def _blend(output, source_shape, box, transform, target, strength):
    """Inverse-warp just the face ROI with a smooth oval edge."""
    import cv2

    h, w = output.shape[:2]
    sy, sx = h / source_shape[0], w / source_shape[1]
    x, y, bw, bh = box
    x, y = (x + .5) * sx - .5, (y + .5) * sy - .5
    rx, ry = bw * sx * .62, bh * sy * .62
    x0, x1 = max(0, int(x - rx)), min(w, int(x + rx) + 1)
    y0, y1 = max(0, int(y - ry)), min(h, int(y + ry) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    r2 = ((xx - x) / rx)**2 + ((yy - y) / ry)**2
    t = np.clip((1 - r2) / .65, 0, 1).astype(np.float32)
    mask = strength * t * t * (3 - 2 * t)
    inverse = cv2.invertAffineTransform(transform)
    inverse *= np.float32([[sx], [sy]])
    inverse[:, 2] += [(sx - 1) / 2 - x0, (sy - 1) / 2 - y0]
    # The aligned crop is often several times wider than the face on screen.
    # Prefilter it before projection and fade the rim to avoid aliasing or seams.
    scale = np.linalg.norm(inverse[0, :2])
    if scale < 1:
        target = cv2.GaussianBlur(target, (0, 0), min(6, .28 / scale))
    size = (x1 - x0, y1 - y0)
    projected = cv2.warpAffine(target, inverse, size, flags=cv2.INTER_LINEAR)
    mask *= cv2.warpAffine(_CROP_MASK, inverse, size, flags=cv2.INTER_LINEAR)
    roi = output[y0:y1, x0:x1]
    roi += mask[:, :, None] * (projected - roi)
    np.clip(roi, 0, 1, out=roi)


_edge = np.clip(np.minimum(np.arange(512), np.arange(511, -1, -1)) / 36, 0, 1).astype(np.float32)
_CROP_MASK = _edge[:, None] * _edge[None, :]


class FaceDetail:
    def __init__(self, detector_path, weights):
        import cv2

        self.detector = cv2.FaceDetectorYN_create(str(detector_path), "", (320, 320), .80, .3, 5000)
        self.weights = weights
        self.patcher = None
        self.tracks = []
        self.last = None

    def _restore(self, crop):
        # Keep the original v2.2 memory layout for Balanced and existing workflows.
        return self._infer(torch.from_numpy(crop).permute(2, 0, 1)[None])[0]

    def _restore_batch(self, crops):
        # GFPGAN flattens encoder features with view(), requiring NCHW strides.
        return self._infer(torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous())

    def _infer(self, batch):
        from comfy import model_management as mm, model_patcher, utils
        from spandrel import ModelLoader

        if self.patcher is None:
            state = utils.load_torch_file(str(self.weights), safe_load=True)
            model = ModelLoader().load_from_state_dict(state).eval()
            if model.architecture.id != "GFPGAN":
                raise ValueError("Expected the GFPGAN v1.4 face restoration model")
            self.patcher = model_patcher.ModelPatcher(
                model.model, load_device=mm.get_torch_device(), offload_device=torch.device("cpu"))
        mm.load_models_gpu([self.patcher], force_full_load=True)
        tensor = batch.to(self.patcher.load_device)
        # Fixed model noise avoids injecting fresh texture on every timestamp.
        restored = self.patcher.model(tensor * 2 - 1, return_rgb=False, randomize_noise=False)[0]
        rgb = restored.permute(0, 2, 3, 1).float().cpu()
        return ((rgb + 1) * .5).clamp_(0, 1).numpy()

    def frame(self, source, output, settings):
        import cv2
        from comfy.model_management import throw_exception_if_processing_interrupted

        h, w = source.shape[:2]
        scale = min(1.5, 1280 / max(h, w))
        dw, dh = max(32, round(w * scale)), max(32, round(h * scale))
        bgr = cv2.resize(source, (dw, dh), interpolation=cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(np.rint(bgr * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        thumb = cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA)
        previous, self.tracks = self.tracks, []
        if self.last is None or cv2.absdiff(self.last, thumb).mean() > 58:
            previous = []
        self.last = thumb
        self.detector.setInputSize((dw, dh))
        detections = self.detector.detect(bgr)[1]
        if detections is None:
            return 0
        for row in detections:
            throw_exception_if_processing_interrupted()
            row[:14:2] *= w / dw
            row[1:14:2] *= h / dh
            candidate = _candidate(row, settings.max_face_size)
            if candidate is None:
                continue
            box, transform, confidence = candidate
            crop = cv2.warpAffine(source, transform, (512, 512), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REFLECT_101).clip(0, 1)
            restored = self._restore(crop)
            # Restore facial structure but retain the full-frame lighting and hue.
            residual = restored - crop
            residual -= .72 * cv2.GaussianBlur(residual, (0, 0), 14)
            track = _match(box, previous)
            correction = residual
            if track is not None and settings.temporal_strength:
                _, old, last_residual = track
                change = np.abs(old - crop).mean(axis=2)
                trust = np.clip(1 - cv2.GaussianBlur(change, (0, 0), 3) / .08, 0, 1)
                correction = residual + (settings.temporal_strength * trust[:, :, None]
                                         * (last_residual - residual))
            self.tracks.append((box, crop, residual))
            _blend(output, source.shape, box, transform, crop + correction,
                   settings.face_strength * confidence)
            if len(self.tracks) >= settings.max_faces:
                break
        return len(self.tracks)


class DetailPass:
    def __init__(self, settings):
        from .motion import MotionDetail

        self.settings = settings
        self.motion = MotionDetail() if settings.motion_strength else None
        self.faces = None
        if settings.face_strength:
            detector = _model_file("facedetection", "face_detection_yunet_2023mar.onnx")
            weights = _model_file("facerestore_models", "GFPGANv1.4.pth")
            if detector and weights:
                self.faces = FaceDetail(detector, weights)
            else:
                print("[SeedVR2 Long Video] Face pass skipped. Install YuNet in models/facedetection "
                      "and GFPGANv1.4.pth in models/facerestore_models.")

    def apply(self, source, restored):
        if len(source) != len(restored):
            raise ValueError("Refiner requires one source frame per joined output frame")
        if not self.motion and not self.faces:
            return restored
        # The unscaled source-only path can return a view of the input tensor.
        if restored.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
            restored = restored.clone()
        if self.motion:
            self.motion.apply(source, restored, self.settings)
        if self.faces:
            from comfy.model_management import throw_exception_if_processing_interrupted

            count = 0
            for src, frame in zip(source, restored):
                throw_exception_if_processing_interrupted()
                rgb = frame.detach().cpu().float().contiguous()
                count += self.faces.frame(src.detach().cpu().float().numpy(), rgb.numpy(), self.settings)
                if rgb.data_ptr() != frame.data_ptr():
                    frame.copy_(rgb)
            print(f"[SeedVR2 Long Video] Refined {count} faces in {len(source)} frames.")
        return restored
