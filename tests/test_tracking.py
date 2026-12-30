"""Offline face association and source guidance tests. No model weights needed."""

import importlib.util
from pathlib import Path
import unittest

import cv2
import numpy as np


spec = importlib.util.spec_from_file_location("tracking", Path(__file__).resolve().parents[1] / "tracking.py")
tracking = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracking)


def pattern():
    image = np.full((512, 512, 3), (.63, .49, .38), np.float32)
    for x in (193, 319):
        cv2.ellipse(image, (x, 240), (37, 13), 0, 0, 360, (.8, .79, .78), -1)
        cv2.circle(image, (x, 240), 12, (.13, .30, .46), -1)
        cv2.circle(image, (x, 240), 5, (.04, .04, .04), -1)
        cv2.line(image, (x - 39, 201), (x + 31, 206), (.27, .22, .14), 8)
    cv2.ellipse(image, (256, 372), (55, 14), 0, 0, 360, (.51, .20, .15), -1)
    return image


SHARP = pattern()
SOFT = cv2.GaussianBlur(SHARP, (0, 0), 4.)


def face(x, crop=SOFT, score=.9, width=80, eligible=True):
    return (x, 220., width, width * 1.25), crop, score, eligible


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = tracking.FaceTracker()

    def update(self, *candidates, limit=1, reference=False):
        return self.tracker.update(candidates, limit, reference)

    def test_slot_priority_survives_a_pose_change_without_reusing_pixels(self):
        [(idx, a)] = self.update(face(120, SHARP, .98), face(400, score=.91))
        self.assertEqual(idx, 0)
        a.residual = SHARP
        [(idx, b)] = self.update(face(400, score=1.), face(164, 1 - SHARP, .86))
        self.assertEqual(idx, 1)
        self.assertIsNot(a, b)
        self.assertIsNone(b.previous)
        self.assertIsNone(b.residual)

    def test_selection_ignores_order_and_small_score_changes(self):
        [(idx, a)] = self.update(face(400, score=.87), face(100))
        self.assertEqual(idx, 1)
        self.assertTrue(0 < a.gain < 1)
        first = a.gain
        a.residual = SOFT
        [(idx, b)] = self.update(face(105, score=.86), face(401, score=.93))
        self.assertEqual(idx, 0)
        self.assertIs(a, b)
        self.assertGreater(b.gain, first)
        self.assertIs(b.previous, SOFT)
        self.assertIs(b.residual, SOFT)
        self.update(face(110))
        self.assertEqual(a.gain, 1.)

    def test_drop_residual_on_deselection_or_miss(self):
        _, a = self.update(face(50))[0]
        a.residual = SOFT
        self.assertEqual(self.update(face(50, score=.55), face(300, score=.96))[0][0], 1)
        self.assertIsNone(a.residual)
        _, b = self.update(face(50))[0]
        self.assertIs(a, b)
        self.assertIsNone(b.previous)
        b.residual = SOFT
        self.assertEqual(self.update(), [])
        self.assertIs(self.update(face(51))[0][1], b)
        self.assertIsNone(b.previous)
        self.assertIsNone(b.residual)
        for _ in range(3):
            self.update()
        self.assertEqual(self.tracker.tracks, [])

    def test_crossing_keeps_only_unambiguous_history(self):
        second = 1 - SOFT
        first, other = self.update(face(100), face(130, second), limit=2)
        swapped = self.update(face(109, second), face(121), limit=2)
        self.assertIs(swapped[0][1], other[1])
        self.assertIs(swapped[1][1], first[1])
        self.tracker = tracking.FaceTracker()
        old = self.update(face(100), face(130), limit=2)
        for _, track in old:
            track.residual = SOFT
        [(idx, merged)] = self.update(face(115))
        self.assertNotIn(merged, [t for _, t in old])
        self.assertIsNone(merged.residual)
        self.assertEqual(len(self.tracker.tracks), 1)

    def test_one_prior_cannot_be_shared_by_two_faces(self):
        previous = self.update(face(110))[0][1]
        found = self.update(face(109), face(111), limit=2)
        self.assertEqual(len(found), 2)
        self.assertIsNot(found[0][1], found[1][1])
        self.assertNotIn(previous, [t for _, t in found])

    def test_reference_from_large_face_changes_only_bounded_detail(self):
        self.assertEqual(self.update(face(100, SHARP, width=115, eligible=False), reference=True), [])
        _, t = self.update(face(101), reference=True)[0]
        saved = SOFT.copy()
        guided = t.guide(SOFT)
        self.assertTrue(t.used_reference)
        self.assertEqual(guided.dtype, np.float32)
        self.assertTrue(0 <= guided.min() <= guided.max() <= 1)
        self.assertGreater(np.max(np.abs(guided - SOFT)), .001)
        self.assertLessEqual(np.max(np.abs(guided - SOFT)), .03501)
        np.testing.assert_array_equal(guided[346:], SOFT[346:])
        np.testing.assert_array_equal(guided[:120], SOFT[:120])
        np.testing.assert_array_equal(SOFT, saved)
        self.update(face(103, SHARP), reference=True)
        self.assertIs(t.guide(SHARP), SHARP)
        self.assertFalse(t.used_reference)

    def test_no_guidance_when_off_missing_unreliable_or_appearance_changed(self):
        for why in ("off", "miss", "weak", "size", "pose", "appearance", "equal"):
            with self.subTest(why=why):
                self.tracker = tracking.FaceTracker()
                self.update(face(50, SHARP, score=.4 if why == "weak" else .96),
                            reference=why != "off")
                if why == "miss":
                    self.update(reference=True)
                crop = {"pose": np.roll(SOFT, 46, axis=1), "appearance": 1 - SOFT,
                        "equal": SHARP}.get(why, SOFT)
                _, t = self.update(face(50, crop, width=35 if why == "size" else 80),
                                   reference=True)[0]
                self.assertIs(t.guide(crop), crop)
                self.assertFalse(t.used_reference)

    def test_state_is_bounded_even_in_crowds(self):
        people = [face(120 * i) for i in range(100)]
        for _ in range(3):
            self.assertEqual(len(self.update(*people, limit=3)), 3)
            self.assertLessEqual(len(self.tracker.tracks), 32)
            self.assertEqual(sum(t._crop is not None for t in self.tracker.tracks), 3)

    def test_full_crowd_keeps_a_recent_face_just_below_the_cutoff(self):
        people = [face(120 * i) for i in range(32)]
        selected = self.update(*people, limit=32)
        extra = face(5000, score=.94)
        kept = self.update(extra, *people, limit=32)
        self.assertEqual(len(kept), 32)
        self.assertEqual([t for _, t in selected], [t for _, t in kept])

    def test_reference_expires_and_switching_off_discards_it(self):
        for reason in ("expiry", "disabled"):
            with self.subTest(reason=reason):
                self.tracker = tracking.FaceTracker()
                self.update(face(50, SHARP), reference=True)
                if reason == "expiry":
                    for _ in range(tracking._MAX_REFERENCE_AGE):
                        self.update(face(50, score=.45), reference=True)
                else:
                    self.update(face(50), reference=False)
                _, track = self.update(face(50), reference=True)[0]
                self.assertIs(track.guide(SOFT), SOFT)
                self.assertFalse(track.used_reference)

    def test_occluded_eye_gets_no_detail_from_the_past(self):
        covered = SOFT.copy()
        covered[204:274, 148:240] = .45
        self.update(face(50, SHARP), reference=True)
        _, t = self.update(face(50, covered), reference=True)[0]
        guided = t.guide(covered)
        np.testing.assert_array_equal(guided[222:258, 165:222], covered[222:258, 165:222])


if __name__ == "__main__":
    unittest.main()
