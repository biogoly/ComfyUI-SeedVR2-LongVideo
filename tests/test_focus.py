"""Source evidence, temporal response and isolation of optional face edits."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from test_detail import row
from test_profile24 import configure
from test_quality import profile
from longvideo_test import crowd
from longvideo_test.focus import FocusGuard, _motion_loss
from longvideo_test.tracking import _Track


class FocusTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.sharp = rng.random((180, 160, 3), dtype=np.float32)
        self.soft = cv2.GaussianBlur(self.sharp, (0, 0), 5)
        self.box = (80, 90, 60, 78)
        self.track = _Track()

    def test_focus_tracks_detail_not_face_width(self):
        self.assertGreater(FocusGuard(self.sharp, self.box, self.track).support, .95)
        self.assertLess(FocusGuard(self.soft, self.box, self.track).support, .075)
        # A sharp object beside an out-of-focus person is not evidence of sharp eyes.
        mixed = self.sharp.copy()
        mixed[60:120, 56:104] = self.soft[60:120, 56:104]
        self.assertLess(FocusGuard(mixed, self.box, self.track).support, .075)
        self.assertEqual(FocusGuard(np.zeros_like(mixed), self.box, self.track).support, 0.)

    def test_directional_loss_needs_both_blur_and_motion(self):
        gray = np.repeat(self.sharp[:, :1, 0], 160, axis=1)
        mask = np.ones_like(gray, dtype=bool)
        self.assertEqual(_motion_loss(gray, mask, (0, 0), .4), 0)
        self.assertEqual(_motion_loss(gray, mask, (9, 0), .7), 0)
        self.assertGreater(_motion_loss(gray, mask, (9, 0), .4), .9)
        self.assertLess(_motion_loss(gray, mask, (0, 9), .4), .1)

    def test_proposal_that_oversharpens_face_is_fully_reversible(self):
        source = cv2.GaussianBlur(self.sharp, (0, 0), 1.2)
        guard = FocusGuard(source, self.box, self.track)
        self.assertGreater(guard.support, .075)
        image = cv2.resize(source, (320, 360), interpolation=cv2.INTER_LANCZOS4)
        original = image.copy()
        roi = guard.region(image)
        before = roi.copy()
        roi[guard.core] = cv2.resize(self.sharp, guard.size)[guard.core]
        self.assertEqual(guard.finish(roi, before), 0.)
        np.testing.assert_array_equal(image, original)

    def test_recovery_after_defocus_is_gradual_and_miss_resets_history(self):
        self.track.suppress_detail()
        gains = []
        for _ in range(10):
            guard = FocusGuard(self.sharp, self.box, self.track)
            image = cv2.resize(self.sharp, (320, 360), interpolation=cv2.INTER_LANCZOS4)
            roi = guard.region(image)
            before = roi.copy()
            roi += .005
            gain = guard.finish(roi, before)
            self.assertAlmostEqual(float(np.mean(roi-before)), .005 * gain, places=5)
            gains.append(gain)
        self.assertLess(gains[0], .3)
        self.assertGreater(gains[-1], .95)
        self.assertEqual(gains, sorted(gains))
        self.track.miss()
        self.assertIsNone(self.track.focus_gain)

    def test_reference_is_blocked_across_blur_and_on_first_recovery(self):
        self.track._reference = self.track._guide = object()
        self.track.residual = self.sharp
        self.track.used_reference = True
        self.assertFalse(FocusGuard(self.soft, self.box, self.track).allow_reference())
        self.track.suppress_detail()
        self.assertIsNone(self.track._guide)
        self.assertIsNone(self.track._reference)
        self.assertIsNone(self.track.residual)
        self.assertFalse(self.track.used_reference)
        self.assertFalse(FocusGuard(self.sharp, self.box, self.track).allow_reference())

    def test_edge_of_frame_and_fractional_scale(self):
        for box in ((2, 3, 40, 56), (158, 179, 23, 27)):
            guard = FocusGuard(self.sharp, box, self.track)
            self.assertGreater(guard.support, .075)
            image = cv2.resize(self.sharp, (218, 258))
            roi = guard.region(image)
            gain = guard.finish(roi, roi.copy())
            self.assertTrue(0 <= gain <= 1)

    def run_face(self, config, source):
        model = Mock()
        model._restore_batch.side_effect = lambda batch: batch * .8 + .1
        stage = crowd.CrowdFaces(config, model)
        module = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        output = cv2.resize(source, (320, 360))
        with patch.dict(sys.modules, {"comfy.model_management": module}), \
                patch.object(crowd, "_detect", return_value=[row()]):
            applied, guided = stage.frame(source, output, False)
        self.assertEqual(guided, 0)
        self.assertEqual(model._restore_batch.call_count, applied)
        return output, stage.decisions

    def test_skipped_face_bypasses_model_and_preserves_every_output_pixel(self):
        config = configure(experimental_reference=True, diagnostic_preview=True)
        out, decisions = self.run_face(config, self.soft)
        self.assertEqual([label for _, label in decisions], ["skip"])
        np.testing.assert_array_equal(out, cv2.resize(self.soft, (320, 360)))

    def test_blurred_candidate_does_not_occupy_last_slot(self):
        model = Mock()
        model._restore_batch.side_effect = lambda batch: batch * .8 + .1
        config = configure(max_faces=1, diagnostic_preview=True)
        stage = crowd.CrowdFaces(config, model)
        source = np.concatenate((self.soft, self.sharp), axis=1)
        module = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        rows = [row(), row(x=240, score=.89)]
        with patch.dict(sys.modules, {"comfy.model_management": module}), \
                patch.object(crowd, "_detect", return_value=rows):
            for frame in range(3):
                output = cv2.resize(source, (640, 360))
                before = output[:, :320].copy()
                self.assertEqual(stage.frame(source, output, False), (1, 0))
                labels = {int(box[0]): label for box, label in stage.decisions}
                # The sharper track has selection priority on later frames.
                self.assertEqual(labels[80], "limit" if frame else "skip")
                self.assertIn(labels[240], ("partial", "full"))
                np.testing.assert_array_equal(output[:, :320], before)

    def test_uncertain_pattern_needs_a_centered_confirmation(self):
        model = Mock()
        model._restore_batch.side_effect = lambda batch: batch
        stage = crowd.CrowdFaces(configure(diagnostic_preview=True), model)
        module = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        with patch.dict(sys.modules, {"comfy.model_management": module}), \
                patch.object(crowd, "_detect", return_value=[row(score=.85)]):
            for confirmation, applied in ((None, 0), (row(x=17, y=64)[None], 0),
                                          (row(x=64, y=64)[None], 1)):
                model.detector.detect.return_value = (1, confirmation)
                out = cv2.resize(self.sharp, (320, 360))
                self.assertEqual(stage.frame(self.sharp, out, True), (applied, 0))
                self.assertEqual(stage.decisions[0][1], "partial" if applied else "skip")
        self.assertEqual(model._restore_batch.call_count, 1)

    def test_unselected_donors_cannot_keep_detail_through_defocus(self):
        model = Mock()
        model._restore_batch.side_effect = lambda batch: batch
        p = configure(max_faces=1, experimental_reference=True)
        stage = crowd.CrowdFaces(p, model)
        module = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        for width in (60, 120):
            rows = [row(), row(x=240, w=width, score=.89)]
            with patch.dict(sys.modules, {"comfy.model_management": module}), \
                    patch.object(crowd, "_detect", return_value=rows):
                source = np.concatenate((self.sharp, self.sharp), axis=1)
                stage.frame(source, cv2.resize(source, (640, 360)), True)
                donor = next(t for t in stage.tracker.tracks if t.box[0] == 240)
                self.assertIsNotNone(donor._reference)
                # Hold the appearance fixed to rule out a lost match.
                with patch.object(crowd, "FocusGuard", wraps=FocusGuard) as guard:
                    guard.side_effect = lambda src, box, t: FocusGuard(
                        np.concatenate((self.sharp, self.soft), axis=1), box, t)
                    stage.frame(source, cv2.resize(source, (640, 360)), False)
                self.assertIn(donor, stage.tracker.tracks)
                self.assertIsNone(donor._reference)

    def test_disabled_mode_matches_legacy_and_preview_never_modifies_output(self):
        old, _ = self.run_face(profile(), self.soft)
        off, _ = self.run_face(configure(preserve_original_focus=False), self.soft)
        np.testing.assert_array_equal(old, off)
        self.assertFalse(np.array_equal(old, cv2.resize(self.soft, (320, 360))))
        on, _ = self.run_face(configure(), self.sharp)
        shown, decisions = self.run_face(configure(diagnostic_preview=True), self.sharp)
        self.assertEqual([label for _, label in decisions], ["partial"])
        np.testing.assert_array_equal(on, shown)
