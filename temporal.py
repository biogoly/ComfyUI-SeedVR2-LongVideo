"""Source-guided texture recovery on joined RGB frames, before faces and RIFE."""

import cv2
import numpy as np


def _pan(current, previous):
    """Estimate a large translation before matching local motion in both directions."""
    h, w = current.shape
    scale = min(1.0, 512 / max(h, w))
    size = (2 * round(w * scale / 2), 2 * round(h * scale / 2))
    a, b = (cv2.resize(y, size, interpolation=cv2.INTER_AREA).astype(np.float32)
            for y in (current, previous))
    (dx, dy), response = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(size, cv2.CV_32F))
    if response > .15 and abs(dx) < .45 * size[0] and abs(dy) < .45 * size[1]:
        return dx * w / size[0], dy * h / size[1]
    return 0., 0.


def _coordinates(flow):
    """Convert a displacement field in place into a map for cv2.remap."""
    h, w = flow.shape[:2]
    flow[..., 0] += np.arange(w, dtype=np.float32)
    flow[..., 1] += np.arange(h, dtype=np.float32)[:, None]
    return flow


def _registration(current, previous):
    h, w = current.shape
    shift = _pan(current, previous)
    seed = None
    if np.hypot(*shift) >= 1:
        seed = np.full((h, w, 2), shift, np.float32)
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    estimator.setFinestScale(1)
    forward = estimator.calc(previous, current, None if seed is None else -seed)
    back = estimator.calc(current, previous, seed)
    coords = _coordinates(back.copy())
    drift = back + cv2.remap(forward, coords, None, cv2.INTER_LINEAR)
    error = cv2.magnitude(drift[..., 0], drift[..., 1])
    confidence = np.clip((1.5 - error) / 1.25, 0, 1)
    # Reject occlusion, mismatched texture and exposed borders. A small local
    # average permits mild compression noise or blur at an otherwise good match.
    warped = cv2.remap(previous, coords, None, cv2.INTER_LINEAR)
    diff = cv2.absdiff(current, warped).astype(np.float32)
    confidence *= np.clip((24 - cv2.blur(diff, (5, 5))) / 20, 0, 1)
    confidence *= np.clip((42 - diff) / 32, 0, 1)
    xx, yy = coords[..., 0], coords[..., 1]
    confidence *= (xx >= 2) & (xx < w - 3) & (yy >= 2) & (yy < h - 3)
    speed = cv2.magnitude(back[..., 0], back[..., 1])
    moving = np.clip((speed - .45) / max(2., .006 * max(w, h)), 0, 1)
    return back, cv2.GaussianBlur(moving, (0, 0), 1.5), confidence


def _band(y):
    return y - cv2.GaussianBlur(y, (0, 0), 1.25)


def _align(detail, flow):
    # Evaluate the previous, unmodified band at output resolution. The axes
    # can scale differently for even-rounded video dimensions.
    h, w = detail.shape
    fh, fw = flow.shape[:2]
    projected = cv2.resize(flow, (w, h))
    projected[..., 0] *= w / fw
    projected[..., 1] *= h / fh
    return cv2.remap(detail, _coordinates(projected), None, cv2.INTER_LINEAR)


def _refine(out, current, source, moving, strength, aligned, confidence, temporal):
    """Adjust only luma. Never replace a color or import low-frequency structure."""
    evidence = np.clip((np.abs(source) - .001) * 175, 0, 1)
    contrast = np.abs(current)
    delta = np.zeros_like(current)
    if moving is not None and strength:
        # Follow the current source where edges disagree. Leave a matching
        # edge alone and attenuate excess unsupported detail in flat areas.
        missing = np.clip((np.abs(source - current) - .002) * 45, 0, 1)
        gap = np.clip(source - current + .45 * source * missing, -.08, .08)
        delta += strength * moving * gap * np.maximum(evidence, np.clip(contrast * 35, 0, 1))
    if aligned is not None:
        # Average small fluctuations on both stationary and moving textures.
        # Allow a larger contribution from a sharper neighbor only where the
        # current source supports that edge. Never copy a disoccluded feature.
        diff = aligned - current
        magnitude = np.abs(diff)
        stable = np.clip((.10 - magnitude) / .07, 0, 1)
        supported = aligned * source > 0
        sharper = (np.abs(aligned) > contrast) & supported
        recover = sharper * evidence * np.clip((.14 - magnitude) / .07, 0, 1)
        weight = np.maximum(stable, recover)
        weight *= (aligned * current >= 0) | (magnitude < .036) | supported
        weight *= np.maximum(evidence, np.clip(contrast * 90, 0, 1))
        delta += temporal * confidence * weight * np.clip(diff, -.065, .065)
    np.clip(delta, -.075, .075, out=delta)
    out += cv2.merge((delta, delta, delta))
    np.clip(out, 0, 1, out=out)


class TemporalDetail:
    """Causal refinement. Keep one guide and one raw detail band between frames."""

    def __init__(self):
        self.previous = None

    def frame(self, source, output, strength, temporal, cut=False):
        """Modify float32 RGB output in place. The caller determines scene cuts."""
        sh, sw = source.shape[:2]
        h, w = output.shape[:2]
        scale = min(1., 1024 / max(sh, sw))
        size = (round(sw * scale), round(sh * scale))
        if min(size) < 24 or not (strength or temporal):
            self.previous = None
            return
        y = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        guide = cv2.convertScaleAbs(cv2.resize(y, size, interpolation=cv2.INTER_AREA), alpha=255)
        detail = _band(cv2.cvtColor(output, cv2.COLOR_RGB2GRAY))
        previous = self.previous
        self.previous = (guide, detail, (sh, sw))
        if cut or previous is None or previous[2] != (sh, sw) or previous[1].shape != (h, w):
            return

        old_guide, old_detail, _ = previous
        moving = aligned = None
        confidence = 1.
        if np.array_equal(guide, old_guide):
            if not temporal or np.array_equal(detail, old_detail):
                return
            aligned = old_detail
        else:
            flow, speed, trust = _registration(guide, old_guide)
            if strength:
                moving = cv2.resize(speed, (w, h))
            if temporal:
                aligned = _align(old_detail, flow)
                confidence = cv2.resize(trust, (w, h))

        support = _band(cv2.resize(y, (w, h), interpolation=cv2.INTER_LANCZOS4))
        # Strips keep temporary weights bounded even at 4K. Filtering and
        # warping run on whole planes, so no strip boundaries enter the image.
        for row in range(0, h, 32):
            r = slice(row, row + 32)
            _refine(output[r], detail[r], support[r],
                    None if moving is None else moving[r], strength,
                    None if aligned is None else aligned[r],
                    confidence if np.isscalar(confidence) else confidence[r], temporal)
