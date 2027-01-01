"""Limit face restoration to detail supported by the shot.

Estimate focus in source coordinates, before any alignment to a 512 px face.
A second check compares the proposed blend with its local surroundings. These
are heuristics, not a depth map. No frame buffers survive a call to frame().
"""

import math

import cv2
import numpy as np


def _ramp(value, start, end):
    t = max(0., min(1., (value - start) / (end - start)))
    return t * t * (3. - 2. * t)


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _bands(gray):
    # All measurements use a common grid of two samples per source pixel.
    middle = _blur(gray, 2.)
    return np.abs(_blur(gray, .8) - middle), np.abs(middle - _blur(gray, 4.))


def _ratio(bands, mask):
    fine, coarse = bands
    return float(fine[mask].mean()) / (float(coarse[mask].mean()) + 1.e-4)


def _motion_loss(gray, core, velocity, sharpness):
    """Weak gradients along a moving track can indicate directional blur."""
    speed = math.hypot(*velocity)
    if speed < .75 or sharpness > .62:
        return 0.
    # Use the native image: size and texture in the synthetic crop are unreliable.
    g = _blur(gray, .65)
    u, v = velocity[0] / speed, velocity[1] / speed
    dx = cv2.Scharr(g, cv2.CV_32F, 1, 0, scale=1/32)[core]
    dy = cv2.Scharr(g, cv2.CV_32F, 0, 1, scale=1/32)[core]
    along = np.percentile(np.abs(dx*u + dy*v), 90)
    across = np.percentile(np.abs(dx*v - dy*u), 90)
    # Never veto a sharp moving face based on velocity alone.
    imbalance = 1. - _ramp(along / (across + .0001), .53, .94)
    return imbalance * _ramp(speed, .75, 2.5) * (1. - _ramp(sharpness, .43, .62))


class FocusGuard:
    """One small, temporary region per selected face. Only a scalar is tracked."""

    def __init__(self, source, box, track):
        self.track = track
        self.support = 0.
        x, y, w, h = map(float, box)
        rows, cols = source.shape[:2]
        x0, x1 = max(0, int(x - 1.1*w)), min(cols, math.ceil(x + 1.1*w))
        y0, y1 = max(0, int(y - 1.1*h)), min(rows, math.ceil(y + 1.1*h))
        if x1 <= x0 or y1 <= y0:
            return
        self.bounds = x0/cols, x1/cols, y0/rows, y1/rows
        gray = cv2.cvtColor(source[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        # Bound scratch memory even for large custom face-size limits.
        scale = min(1., 384. / max(gray.shape))
        if scale < 1.:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        height, width = gray.shape
        yy, xx = np.ogrid[:2*height, :2*width]
        rx = (x0 + (xx+.5)*(x1-x0)/(2*width) - x) / w
        ry = (y0 + (yy+.5)*(y1-y0)/(2*height) - y) / h
        radius = rx*rx + ry*ry
        self.core = radius < .36**2
        self.ring = (radius > .65**2) & (radius < .94**2)
        if self.core.sum() < 64 or self.ring.sum() < 64:
            return
        self.size = (2*width, 2*height)
        bands = _bands(cv2.resize(gray, self.size, interpolation=cv2.INTER_LANCZOS4))
        self.face = _ratio(bands, self.core)
        self.context = _ratio(bands, self.ring)
        # A nearby high-contrast object must not license sharpening a blurred face.
        nearby = min(self.context, self.face + .06)
        clarity = .75*self.face + .25*nearby
        tone = float(bands[1][self.core].mean())
        self.support = _ramp(clarity, .285, .42) * _ramp(tone, .0015, .007)
        motion = _motion_loss(gray, self.core[::2, ::2], track.velocity, self.face)
        self.support *= 1. - .94*motion

    def allow_reference(self):
        # Only introduce earlier detail when both current evidence and the last
        # decision agree. A sharp earlier shot must not override a focus pull.
        previous = self.track.focus_gain
        return self.support >= .7 and (previous is None or previous >= .55)

    def region(self, image):
        h, w = image.shape[:2]
        l, r, t, b = self.bounds
        # The blend covers at most .62 face widths on either side.
        return image[round(t*h):round(b*h), round(l*w):round(r*w)]

    def _measure(self, patch):
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        if gray.shape[::-1] != self.size:
            gray = cv2.resize(gray, self.size, interpolation=cv2.INTER_LANCZOS4)
        return _bands(gray)

    def finish(self, patch, before):
        """Dampen or undo the entire optional face blend, never blur the base."""
        measured = self._measure(patch)
        # The ring lies outside the face mask. Bound how much unrelated texture
        # in the ring (such as a sharp foreground edge) can affect the decision.
        local = np.clip(_ratio(measured, self.ring) / max(.05, self.context), .88, 1.12)
        growth = _ratio(measured, self.core) / (max(.05, self.face)*local)
        excess = _ramp(growth, 1.29, 1.72)
        gain = self.support * (1. - excess)
        previous = self.track.focus_gain
        # Suppress over-sharp proposals promptly. Recover detail more slowly,
        # and never carry a previous high gain into confirmed defocus.
        if previous is None:
            # A new track has no reliable direction of travel yet.
            gain = min(gain, .65)
        elif gain > previous:
            gain = min(gain, previous + .25*(gain - previous) + .025)
        elif gain > .075:
            # Dampen small dips from detector jitter without prolonging a
            # strong correction where the shot is now visibly soft.
            gain += min(.06, .45*(previous - gain))
        gain = float(gain)
        if gain <= .075:
            patch[:] = before
            self.track.suppress_detail()
            return 0.
        self.track.focus_gain = gain
        if gain < 1.:
            cv2.addWeighted(patch, gain, before, 1. - gain, 0, dst=patch)
        return gain
