"""Pairwise scene detection for the optional enhanced video profile."""

import numpy as np


def _correlation(a, b):
    """Compare structure after removing exposure and contrast differences."""
    a = a - a.mean()
    b = b - b.mean()
    norm = np.sqrt(np.mean(a * a) * np.mean(b * b))
    return float(np.mean(a * b) / norm) if norm > 1e-6 else 0.0


def _continuous(a, b):
    import cv2

    # A flash can change almost every pixel while preserving the scene.
    if _correlation(a, b) >= 0.65:
        return True
    h, w = a.shape
    if min(h, w) < 8:
        return False
    # Estimate camera translation, then *verify* it on the shared field of
    # view. Phase correlation can also suggest a shift for unrelated shots.
    shift, _ = cv2.phaseCorrelate(a, b)
    if not np.isfinite(shift).all():
        return False
    dx, dy = map(round, shift)
    if (not dx and not dy) or abs(dx) > w // 2 or abs(dy) > h // 2:
        return False
    before = a[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    after = b[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    # A fractional thumbnail shift can straddle two neighbouring pixels.
    before = cv2.GaussianBlur(before, (3, 3), 0.75)
    after = cv2.GaussianBlur(after, (3, 3), 0.75)
    return _correlation(before, after) >= 0.65


class SceneDetector:
    """Pass one HWC float RGB frame in [0, 1] per update, in playback order."""

    def __init__(self, threshold=0.35):
        self.threshold = threshold
        self.previous = None

    def update(self, rgb) -> bool:
        if self.threshold <= 0:
            return False
        import cv2

        # Keep one independent thumbnail even when the caller reuses a buffer.
        h, w = rgb.shape[:2]
        scale = min(1, 160 / max(h, w))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        current = cv2.resize(np.asarray(rgb, dtype=np.float32), size, interpolation=cv2.INTER_AREA)
        old = self.previous
        self.previous = current
        if old is None:
            return False
        if old.shape != current.shape:
            return True

        # Absolute RGB change catches hard transitions to a blank or solid
        # colour. Unrelated textured shots can share a palette and have a
        # much smaller RGB difference. Require both contrast and change for
        # this extra sensitivity so noise in dark areas cannot trigger a cut.
        change = float(np.abs(current - old).mean())
        if 4 * change < self.threshold:
            return False
        a = cv2.cvtColor(old, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
        texture = min(0.75, 4 * change, 6 * min(float(a.std()), float(b.std())))
        # Saturated colour changes can affect only one RGB channel.
        colour = float(np.sqrt(np.mean((current - old) ** 2)))
        if max(colour, texture) < self.threshold:
            return False
        return not _continuous(a, b)
