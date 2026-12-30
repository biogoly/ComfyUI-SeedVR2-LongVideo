"""Multi-scale YuNet detection and bounded GFPGAN batches for v2.3 presets."""

import math

import cv2
import numpy as np
import torch

from .detail import FaceDetail, _blend, _candidate, _model_file
from .tracking import FaceTracker


def _starts(length, size=832, overlap=192):
    if length <= size:
        return [0]
    span = length - size
    count = math.ceil(span / (size - overlap))
    return [round(i * span / count) for i in range(count + 1)]


def _detect(net, source, tiled, check):
    """Keep the whole image for context; add high resolution views for small faces."""
    h, w = source.shape[:2]
    rows = []

    def visit(x, y, patch, scale):
        check()
        ph, pw = patch.shape[:2]
        dw, dh = max(32, round(pw * scale)), max(32, round(ph * scale))
        small = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(np.rint(small * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        net.setInputSize((dw, dh))
        found = net.detect(bgr)[1]
        if found is None:
            return
        for row in found:
            if not np.isfinite(row).all() or row[2] <= 0 or row[3] <= 0:
                continue
            row = row.copy()
            row[:14:2] *= pw / dw
            row[1:14:2] *= ph / dh
            left, top, width, height = row[:4]
            # Discard truncated tile-edge estimates. Neighboring tiles cover the seam.
            if ((x and left < 2) or (y and top < 2) or
                    (x + pw < w and left + width > pw - 2) or
                    (y + ph < h and top + height > ph - 2)):
                continue
            row[0] += x
            row[1] += y
            row[4:14:2] += x
            row[5:14:2] += y
            rows.append(row)

    visit(0, 0, source, min(1.5, 1280 / max(w, h)))
    if tiled and max(w, h) > 960:
        for y in _starts(h):
            for x in _starts(w):
                visit(x, y, source[y:y + 832, x:x + 832], 1.5)
    if not rows:
        return []
    keep = cv2.dnn.NMSBoxes([r[:4].tolist() for r in rows], [float(r[-1]) for r in rows], .80, .35)
    return [rows[int(i)] for i in np.asarray(keep).ravel()]


def _candidates(rows, source, settings, reference):
    """Size cap affects restoration, not collection of sharper views for the same track."""
    eligible, large = [], []
    for row in rows:
        usable = row[2] < settings.max_face_size
        if not usable and not reference:
            continue
        candidate = _candidate(row, settings.max_face_size if usable else 2 * row[2])
        if candidate is None:
            continue
        box, transform, weight = candidate
        (eligible if usable else large).append((box, transform, weight, usable))
    # Bound the number of 512px crops even in very dense crowds. Leave room
    # for recently selected people when detection confidence fluctuates.
    ordered = sorted(eligible, key=lambda v: -v[2])[:max(12, 2 * settings.max_faces)]
    ordered.extend(sorted(large, key=lambda v: -v[2])[:min(settings.max_faces, 8)])
    records, transforms = [], []
    for box, transform, weight, usable in ordered:
        crop = cv2.warpAffine(source, transform, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101).clip(0, 1)
        records.append((box, crop, weight, usable))
        transforms.append(transform)
    return records, transforms


def _adaptive(crop, width, limit):
    """Back off on crisp, well-resolved faces. Never exceed the user's blend."""
    center = cv2.cvtColor(crop[192:392, 134:378], cv2.COLOR_RGB2GRAY)
    sample = cv2.resize(center, (96, 80), interpolation=cv2.INTER_AREA)
    edges = np.abs(sample - cv2.GaussianBlur(sample, (0, 0), 1.3))
    clarity = np.clip((float(edges.mean()) - .007) / .018, 0, 1)
    size = np.clip((width / limit - .38) / .45, 0, 1)
    return float(1 - .6 * clarity * size)


def _combine(crop, restored, track, temporal):
    # Suppress broad changes in exposure and skin tone. Do not accumulate
    # previous corrections or guide future frames from synthetic detail.
    residual = restored - crop
    residual -= .72 * cv2.GaussianBlur(residual, (0, 0), 14)
    correction = residual
    if temporal and track.previous is not None and track.residual is not None:
        change = np.abs(track.previous - crop).mean(axis=2)
        trust = np.clip(1 - cv2.GaussianBlur(change, (0, 0), 3) / .08, 0, 1)
        correction = residual + temporal * trust[:, :, None] * (track.residual - residual)
    track.residual = residual
    return crop + correction


class CrowdFaces:
    @classmethod
    def create(cls, profile):
        detector = _model_file("facedetection", "face_detection_yunet_2023mar.onnx")
        weights = _model_file("facerestore_models", "GFPGANv1.4.pth")
        if detector and weights:
            return cls(profile, FaceDetail(detector, weights))
        print("[SeedVR2 Long Video] Face pass unavailable. Check the YuNet and GFPGAN v1.4 weights.")
        return None

    def __init__(self, profile, model):
        self.profile = profile
        self.model = model
        self.batch_size = profile.face_batch_size
        self.tracker = FaceTracker()

    def _batches(self, jobs, check):
        """Retry OOMs only, without repeating track updates or dropping faces."""
        offset = 0
        while offset < len(jobs):
            check()
            part = jobs[offset:offset + self.batch_size]
            try:
                outputs = self.model._restore_batch(np.stack([job[2] for job in part]))
            except torch.cuda.OutOfMemoryError:
                if len(part) == 1:
                    raise
                self.batch_size = max(1, len(part) // 2)
                print(f"[SeedVR2 Long Video] Retrying face restoration in batches of {self.batch_size}.")
                continue
            if len(outputs) != len(part):
                raise RuntimeError("GFPGAN returned an unexpected number of faces")
            yield from zip(part, outputs)
            offset += len(part)

    def frame(self, source, output, cut):
        from comfy.model_management import throw_exception_if_processing_interrupted as check

        if cut:
            self.tracker = FaceTracker()
        settings = self.profile.detail
        rows = _detect(self.model.detector, source, self.profile.tiled, check)
        candidates, transforms = _candidates(rows, source, settings, self.profile.reference)
        selected = self.tracker.update(candidates, settings.max_faces, self.profile.reference)
        crowded = sum(int(c[3]) for c in candidates) > settings.max_faces
        jobs = []
        for index, track in selected:
            check()
            crop = candidates[index][1]
            jobs.append((index, track, track.guide(crop) if self.profile.reference else crop))
        for (index, track, _), restored in self._batches(jobs, check):
            box, crop, confidence, _ = candidates[index]
            target = _combine(crop, restored, track, settings.temporal_strength)
            # The size/pose gates already fade naturally on a turn. Only ramp
            # competitive slots, avoiding flicker if a solo track is reacquired.
            weight = settings.face_strength * confidence * (track.gain if crowded else 1.)
            weight *= _adaptive(crop, box[2], settings.max_face_size)
            _blend(output, source.shape, box, transforms[index], target, weight)
        return len(jobs), sum(int(track.used_reference) for _, track, _ in jobs)
