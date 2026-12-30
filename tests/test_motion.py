"""CPU-only checks for motion detail, including real OpenCV optical flow."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from test_stream import package  # Registers the local package without ComfyUI.
from longvideo_test import motion


def moving_texture():
    """A textured card with one-pixel lines moves right four source pixels per frame."""
    rng = np.random.default_rng(5)
    grey = cv2.GaussianBlur(rng.uniform(.18, .82, (96, 156)).astype(np.float32), (3, 3), .8)
    grey[21:75, 42:98] = .15
    grey[21:75, 42:98:5] = .88
    card = np.stack([grey, .12 + .75 * grey, .14 + .62 * grey], axis=2)
    source = np.stack([card[:, 20 - 4*i:148 - 4*i] for i in range(5)])
    sharp = np.stack([cv2.resize(x, (256, 192), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
                      for x in source])
    soft = np.stack([cv2.GaussianBlur(x, (0, 0), 1.45) for x in sharp])
    return source, sharp, soft


def known_motion(confidence):
    # Flow from current to previous. At the output resolution this is -8 px.
    back = np.zeros((96, 128, 2), dtype=np.float32)
    back[..., 0] = -4
    moving = np.ones(back.shape[:2], dtype=np.float32)
    return back, moving, moving * confidence


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.source, self.sharp, self.soft = moving_texture()
        self.node = motion.MotionDetail()

    def test_first_static_and_hard_cut_do_nothing(self):
        dark = self.source[0] * .25
        light = dark + .7
        with patch.object(motion, "_motion") as flow:
            for src, original in zip((dark, dark, light, light), self.soft):
                out = original.copy()
                self.node.frame(src, out, 1, 1)
                np.testing.assert_array_equal(out, original)
            flow.assert_not_called()

    def test_real_flow_recovers_moving_lines_without_modifying_source(self):
        # Exercise apply() across a requeue boundary, using the real DIS estimator.
        check = Mock()
        mm = SimpleNamespace(throw_exception_if_processing_interrupted=check)
        source = torch.from_numpy(self.source.copy())
        disabled = torch.from_numpy(self.soft.copy())
        out = torch.from_numpy(self.soft.copy())
        off = SimpleNamespace(motion_strength=0., temporal_strength=0.)
        on = SimpleNamespace(motion_strength=.5, temporal_strength=.4)
        with patch.dict(sys.modules, {"comfy.model_management": mm}):
            motion.MotionDetail().apply(source, disabled, off)
            self.node.apply(source[:2], out[:2], on)
            self.node.apply(source[2:], out[2:], on)
        self.assertGreaterEqual(check.call_count, len(source))
        np.testing.assert_array_equal(source.numpy(), self.source)
        np.testing.assert_array_equal(disabled.numpy(), self.soft)
        np.testing.assert_array_equal(out[0].numpy(), self.soft[0])
        for i in range(1, len(out)):
            # Compare with the known sharp target at its current position.
            roi = np.s_[42:150, 46 + 8*i:154 + 8*i]
            target = self.sharp[i][roi]
            error_before = np.abs(self.soft[i][roi] - target).mean()
            error_after = np.abs(out[i].numpy()[roi] - target).mean()
            self.assertLess(error_after, error_before * .95)

    def test_saturated_channels_stay_in_range(self):
        with patch.object(motion, "_motion", return_value=known_motion(1)):
            self.node.frame(self.source[0], self.soft[0].copy(), 1, 1)
            out = np.empty_like(self.soft[1])
            out[:] = [0, .5, 1]
            self.node.frame(self.source[1], out, 1, 1)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreaterEqual(out.min(), 0)
        self.assertLessEqual(out.max(), 1)
        self.assertGreater(out[..., 0].max(), 0)
        self.assertLess(out[..., 2].min(), 1)

    def test_untrusted_flow_never_imports_previous_detail(self):
        def render(confidence):
            node = motion.MotionDetail()
            node.frame(self.source[0], self.soft[0] * .7, 0, 1)
            out = self.soft[1].copy()
            with patch.object(motion, "_motion", return_value=known_motion(confidence)):
                node.frame(self.source[1], out, 0, 1)
            return out

        np.testing.assert_array_equal(render(0), self.soft[1])
        # Positive control ensures a real, compatible detail difference exists.
        self.assertGreater(np.abs(render(1) - self.soft[1]).max(), .001)

    def test_corrected_detail_is_never_fed_back(self):
        def render(boost):
            node = motion.MotionDetail()
            out = self.soft[:3].copy()
            node.frame(self.source[0], out[0], 0, 0)
            node.frame(self.source[1], out[1], boost, 0)
            node.frame(self.source[2], out[2], 0, 1)
            return out

        with patch.object(motion, "_motion", return_value=known_motion(1)):
            plain, boosted = render(0), render(.7)
        self.assertGreater(np.abs(plain[1] - boosted[1]).max(), .01)
        np.testing.assert_array_equal(plain[2], boosted[2])

    def test_consistency_rejects_occlusions_drift_and_border(self):
        prev = np.full((48, 64), 128, dtype=np.uint8)
        curr = prev.copy()
        curr[12, 24] = 220
        back, _, _ = known_motion(1)
        back = back[:48, :64].copy()
        forward = -back
        forward[16, 20] = 0
        with patch.object(cv2, "DISOpticalFlow_create") as create:
            create.return_value.calc.side_effect = [back, forward]
            _, _, trust = motion._motion(curr, prev)
        self.assertEqual(trust[12, 24], 0)  # Sudden intensity change.
        self.assertEqual(trust[16, 24], 0)  # Reverse flow disagrees.
        self.assertEqual(trust[20, 3], 0)   # Projection outside the frame.
        self.assertEqual(trust[20, 24], 1)

    def test_small_or_resized_frames_reset_history(self):
        with patch.object(motion, "_motion") as flow:
            for src, original in ((self.source[0], self.soft[0]),
                                  (self.source[1][:12], self.soft[1][:24]),
                                  (self.source[2], self.soft[2]),
                                  (self.source[3], self.soft[3][:128])):
                out = original.copy()
                self.node.frame(src, out, 1, 1)
                np.testing.assert_array_equal(out, original)
            flow.assert_not_called()
