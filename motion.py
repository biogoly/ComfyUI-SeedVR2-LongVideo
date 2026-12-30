"""Motion-compensated detail recovery on emitted frames, before interpolation."""

import cv2
import numpy as np
import torch


def _luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _band(y):
    return y - cv2.GaussianBlur(y, (0, 0), 1.25)


def _warp(data, flow):
    """Map an earlier image to the current frame with current-to-previous flow."""
    h, w = data.shape[:2]
    fh, fw = flow.shape[:2]
    if (h, w) != (fh, fw):
        field = cv2.resize(flow, (w, h))
        field *= np.float32([w / fw, h / fh])
    else:
        field = flow.copy()
    field[:, :, 0] += np.arange(w, dtype=np.float32)
    field[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    return cv2.remap(data, field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _motion(current, previous):
    """Motion mask and confidence from a forward/backward consistency check."""
    h, w = current.shape
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    back = estimator.calc(current, previous, None)
    forward = estimator.calc(previous, current, None)
    drift = back + _warp(forward, back)
    err = np.hypot(drift[:, :, 0], drift[:, :, 1])
    photo = cv2.absdiff(current, _warp(previous, back)).astype(np.float32)
    confidence = np.clip(1 - err / 1.8, 0, 1) * np.clip(1 - photo / 28, 0, 1)
    # Never import detail through an image border or an occlusion.
    yy, xx = np.ogrid[:h, :w]
    confidence *= ((xx + back[:, :, 0] >= 1) & (xx + back[:, :, 0] < w - 2)
                   & (yy + back[:, :, 1] >= 1) & (yy + back[:, :, 1] < h - 2))
    speed = np.hypot(back[:, :, 0], back[:, :, 1])
    moving = np.clip((speed - 0.8) / max(2, max(w, h) * 0.012), 0, 1)
    return back, cv2.GaussianBlur(moving, (0, 0), 1.5), confidence


class MotionDetail:
    """Retain one guide and one unfiltered detail band. Never feed a correction back."""

    def __init__(self):
        self.previous = None

    def frame(self, source, output, strength, temporal):
        h, w = output.shape[:2]
        sh, sw = source.shape[:2]
        ratio = min(1, 640 / max(sh, sw))
        size = (round(sw * ratio), round(sh * ratio))
        if min(size) < 24:
            self.previous = None
            return
        y = _luma(source)
        guide = (cv2.resize(y, size, interpolation=cv2.INTER_AREA) * 255).round().astype(np.uint8)
        detail = _band(_luma(output))
        prev = self.previous
        self.previous = (guide, detail)
        if prev is None or prev[0].shape != guide.shape or prev[1].shape != detail.shape:
            return
        old, old_detail = prev
        if cv2.absdiff(guide, old).mean() > 58 or np.array_equal(guide, old):
            return

        back, moving, confidence = _motion(guide, old)
        if moving.max() < 0.01:
            return
        weight = cv2.resize(moving, (w, h))
        # Prefer an edge actually present at this timestamp to sharpening a
        # reconstruction artifact. Limit the boost on noise and sharp edges.
        source_band = _band(cv2.resize(y, (w, h), interpolation=cv2.INTER_LANCZOS4))
        correction = np.clip(1.45 * source_band - detail, -0.055, 0.055)
        correction *= np.clip(np.abs(source_band) * 155, 0, 1) * strength
        if temporal:
            aligned = _warp(old_detail, back)
            delta = aligned - detail
            # Reject polarity changes, large disagreements and inaccurate flow.
            agreement = (aligned * detail >= 0) * np.clip(1 - np.abs(delta) / 0.08, 0, 1)
            correction += temporal * cv2.resize(confidence, (w, h)) * agreement * delta
        output += (weight * correction)[:, :, None]
        np.clip(output, 0, 1, out=output)

    def apply(self, source, restored, settings):
        from comfy.model_management import throw_exception_if_processing_interrupted

        if len(source) != len(restored):
            raise ValueError("Motion detail expects matching input and output frame counts.")
        if not settings.motion_strength and not settings.temporal_strength:
            return
        for src, frame in zip(source, restored):
            throw_exception_if_processing_interrupted()
            rgb = frame.detach().to(device="cpu", dtype=torch.float32).contiguous()
            self.frame(src.detach().cpu().float().numpy(), rgb.numpy(),
                       settings.motion_strength, settings.temporal_strength)
            if rgb.data_ptr() != frame.data_ptr():
                frame.copy_(rgb)
