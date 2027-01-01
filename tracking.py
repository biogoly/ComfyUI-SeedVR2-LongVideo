"""Short-lived face associations and optional detail guidance from the same shot."""

import math

import cv2
import numpy as np


_MAX_FACES = 32
_MAX_MISSED = 2
_MAX_REFERENCE_AGE = 96


def _appearance(crop):
    # The central region of a 512px FFHQ alignment excludes hair and background.
    small = cv2.resize(crop[128:352, 96:416], (20, 14), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return small.mean(axis=(0, 1)), (y - y.mean()) / (y.std() + .035)


def _difference(a, b):
    return float(np.max(np.abs(a[0] - b[0]))), float(np.sqrt(np.mean((a[1] - b[1])**2)))


def _match_cost(track, box, appearance):
    x, y, w, h = box
    ox, oy, ow, oh = track.box
    scale = max(abs(math.log(w / ow)), abs(math.log(h / oh)))
    if scale > .45:
        return math.inf
    dt = 1 + track.missed
    vx, vy = track.velocity
    distance = math.hypot((x - ox - vx * dt) / max(w, ow), (y - oy - vy * dt) / max(h, oh))
    if distance > .65 + .08 * track.missed:
        return math.inf
    color, shape = _difference(appearance, track.appearance)
    if color > .15 or shape > .76:
        return math.inf
    return distance + .5 * scale + color + .65 * shape + .12 * track.missed


def _unambiguous(costs):
    """Mutual nearest matches with a margin in both directions, or start fresh."""
    if not costs.size:
        return {}
    pairs = {}
    for i, j in enumerate(costs.argmin(axis=1)):
        best = costs[i, j]
        if not math.isfinite(best) or costs[:, j].argmin() != i:
            continue
        if (np.count_nonzero(costs[i] < best + .10) == 1
                and np.count_nonzero(costs[:, j] < best + .10) == 1):
            pairs[i] = j
    return pairs


# A feathered region around the eyes, brows, cheekbones and bridge of the nose.
# The mouth and jaw remain entirely current even when the expression changes.
_y, _x = np.ogrid[:256, :256]
_REGION = np.clip((1 - ((_x - 128) / 73)**2 - ((_y - 120) / 49)**2) / .45,
                  0, 1).astype(np.float32)


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def _detail(crop):
    small = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
    band = _blur(small, .65) - _blur(small, 2.5)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    luma = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY)
    focus = float(np.sqrt(np.mean(_REGION * luma**2)) / (gray[80:160, 72:184].std() + .035))
    return gray, band, luma, focus


class _Track:
    def __init__(self):
        self.box = None
        self.velocity = (0., 0.)
        self.missed = 0
        self.since_selected = 3
        self._reference = None
        self._clear_history()

    def _clear_history(self):
        self.focus_gain = None
        self.run = 0
        self.gain = 0.
        self.previous = self.residual = self._crop = None
        self._guide = None
        self.used_reference = False

    def block_reference(self):
        self._guide = self._reference = None
        self.used_reference = False

    def suppress_detail(self):
        """Keep tracking geometry through defocus, never prior texture."""
        self.focus_gain = 0.
        self.previous = self.residual = None
        self.block_reference()

    def miss(self):
        self.missed += 1
        self.since_selected += 1
        self._clear_history()
        # Reacquisition can retain priority but never carries detail across a gap.
        self._reference = None

    def update_velocity(self, box):
        if self.box is not None:
            self.velocity = tuple(.5 * v + .5 * (x - old) / (1 + self.missed)
                                  for v, x, old in zip(self.velocity, box, self.box))

    def observe(self, candidate, appearance, selected, use_reference):
        box, crop, confidence, eligible = candidate
        self.box, self.appearance, self.missed = box, appearance, 0
        self.since_selected = 0 if selected else self.since_selected + 1
        self.used_reference = False
        if selected:
            self.previous, self._crop = self._crop, crop
            self.run += 1
            self.gain = min(1., .25 + .25 * self.run)
        else:
            self._clear_history()

        self._guide = None
        if not use_reference:
            self._reference = None
            return
        if self._reference is not None:
            self._age += 1
            if self._age > _MAX_REFERENCE_AGE:
                self._reference = None
        if confidence < .55:
            return
        # Compare real texture at the aligned scale, not just detection width.
        # Keep a single source observation, never a generated or guided result.
        gray, band, luma, focus = _detail(crop)
        width = box[2]
        if self._reference is not None:
            rw, rf, old, *_ = self._reference
            # Before a zoom-out reaches the restoration threshold, favor recent
            # sharp views so pose and lighting stay close to the smaller face.
            refresh = not eligible and self._age >= 4 and focus >= .90 * rf
            sharper = width >= .85 * rw and focus > 1.15 * rf
            larger = width >= rw and focus >= .97 * rf
            if not (refresh or sharper or larger):
                color, shape = _difference(old, appearance)
                if (selected and color < .09 and shape < .48 and rw >= .95 * width
                        and rf > max(.012, focus * (1.12 if rw > 1.2 * width else 1.35))):
                    self._guide = gray, band, luma
                return
        self._reference = width, focus, appearance, gray, band, luma
        self._age = 0

    def guide(self, crop):
        """Reinforce agreeing RGB detail while preserving current shape and tone."""
        self.used_reference = False
        if self._guide is None or self._reference is None:
            return crop
        gray, band, y = self._guide
        _, _, _, ref_gray, ref_band, ref_y = self._reference
        # Local edge agreement guards against changed gaze, blinking and occlusion.
        corr = _blur(y * ref_y, 2) / np.sqrt(_blur(y**2, 2) * _blur(ref_y**2, 2) + 1e-9)
        trust = _REGION * np.clip((corr - .55) / .4, 0, 1)
        trust *= np.clip(1 - _blur(np.abs(gray - ref_gray), 2) / .085, 0, 1)
        trust *= (y * ref_y > 0) & (np.abs(ref_y) > np.abs(y))
        delta = np.clip(.5 * (ref_band - band), -.035, .035) * trust[..., None]
        if np.max(np.abs(delta)) < .001:
            return crop
        self.used_reference = True
        return np.clip(crop + cv2.resize(delta, (512, 512)), 0., 1.)


class FaceTracker:
    """One tracker per shot. update() must run even on frames with no detections."""
    def __init__(self):
        self.tracks = []

    def update(self, candidates, limit, use_reference, assess=None):
        # Leave space for alternatives near the selection threshold and the
        # eight large reference candidates retained by the crowd detector.
        limit = min(_MAX_FACES, max(0, limit))
        capacity = max(32, 2 * limit + 8)
        indices = sorted(range(len(candidates)),
                         key=lambda i: (candidates[i][3], candidates[i][2]),
                         reverse=True)[:capacity]
        looks = [_appearance(candidates[i][1]) for i in indices]
        costs = np.empty((len(indices), len(self.tracks)))
        for row, index in enumerate(indices):
            for col, track in enumerate(self.tracks):
                costs[row, col] = _match_cost(track, candidates[index][0], looks[row])
        matched = _unambiguous(costs)
        current = [self.tracks[matched[i]] if i in matched else _Track()
                   for i in range(len(indices))]

        def priority(i):
            age = current[i].since_selected
            bonus = max(0, 3 - age) * .075
            box, _, score, _ = candidates[indices[i]]
            if i not in matched:
                # A pose change can break an appearance match. Prefer the
                # occupied slot without reusing its identity or image data.
                x, y, w, h = box
                for old in self.tracks:
                    if old.since_selected or old.missed:
                        continue
                    ox, oy, ow, oh = old.box
                    if (.75 < w / ow < 1.33 and .75 < h / oh < 1.33
                            and math.hypot((x - ox) / w, (y - oy) / h) < .65):
                        bonus = .20
                        break
            return score + bonus

        eligible = [i for i, index in enumerate(indices) if candidates[index][3]]
        ranked = sorted(eligible, key=priority, reverse=True)
        # Resolve focus after matching but before committing the limited slots.
        # A skipped face keeps its position without blocking a clearer neighbor.
        selected = []
        ranked.extend(i for i, index in enumerate(indices) if not candidates[index][3])
        for i in ranked:
            index, track = indices[i], current[i]
            candidate = candidates[index]
            track.update_velocity(candidate[0])
            available = candidate[3] and len(selected) < limit
            usable, reference = True, use_reference
            # A donor can be too large or below the selection cutoff. Check
            # its focus as well, before observing or reusing any texture.
            if assess is not None and (available or use_reference):
                usable, reference = assess(index, track, available)
            if available and usable:
                selected.append(i)
            track.observe(candidate, looks[i], available and usable, reference)
            if not usable:
                track.suppress_detail()

        # Retire contested tracks immediately so stale identities cannot resurface.
        result = [(indices[i], current[i]) for i in selected]
        for i, track in enumerate(self.tracks):
            if len(current) == capacity:
                break
            if track.missed < _MAX_MISSED and not np.isfinite(costs[:, i]).any():
                track.miss()
                current.append(track)
        self.tracks = current
        return result
