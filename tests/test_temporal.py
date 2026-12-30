"""CPU-only regression checks for the joined-frame texture pass."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from test_stream import package  # Register the package without ComfyUI.
from longvideo_test import temporal


def pan(shift=22):
    # A high-contrast crop pans right. Its large mean pixel difference alone
    # would look like a shot change, despite the exact translation.
    rng = np.random.default_rng(8)
    card = rng.random((96, 128 + shift), dtype=np.float32)
    card = .82 * card + .18 * cv2.GaussianBlur(card, (0, 0), 1.1)
    rgb = np.stack([card, .02 + .96 * card, .02 + .96 * card], axis=2)
    src = np.stack([rgb[:, shift:], rgb[:, :128]])
    sharp = np.stack([cv2.resize(frame, (256, 192), interpolation=cv2.INTER_LANCZOS4)
                      for frame in src]).clip(0, 1)
    return src, sharp


class TemporalTests(unittest.TestCase):
    def test_sharper_neighbor_helps_during_fast_pan(self):
        source, sharp = pan()
        self.assertGreater(np.abs(source[1] - source[0]).mean() * 255, 58)
        reference = source.copy()
        soft = cv2.GaussianBlur(sharp[1], (0, 0), 1.2)
        roi = np.s_[16:-16, 60:-16]
        error = np.abs(soft[roi] - sharp[1][roi]).mean()
        for strength, ratio in ((0, .97), (.5, .85)):
            with self.subTest(spatial_strength=strength):
                node = temporal.TemporalDetail()
                first, out = sharp[0].copy(), soft.copy()
                node.frame(source[0], first, strength, .45)
                node.frame(source[1], out, strength, .45)
                np.testing.assert_array_equal(first, sharp[0])
                np.testing.assert_array_equal(source, reference)
                self.assertLess(np.abs(out[roi] - sharp[1][roi]).mean(), error * ratio)

    def test_static_texture_flicker_drops_without_color_drift(self):
        source, sharp = pan(0)
        base = sharp[0] * .7 + .15
        ripple = .012 * np.where(np.indices(base.shape[:2]).sum(axis=0) % 2, -1, 1)
        raw = np.stack([base + sign * ripple[..., None] for sign in (-1, 1, -1, 1)]).astype(np.float32)
        result = raw.copy()
        node = temporal.TemporalDetail()
        with patch.object(temporal, "_registration", side_effect=AssertionError("static frames")):
            for out in result:
                node.frame(source[0], out, .55, .45)
        jitter = lambda x: np.abs(np.diff(x[1:], axis=0)).mean()
        self.assertLess(jitter(result), jitter(raw) * .6)
        np.testing.assert_allclose(result[..., 0] - result[..., 2], raw[..., 0] - raw[..., 2],
                                   rtol=0, atol=2e-7)

    def test_occlusion_and_exposed_borders_reject_history(self):
        a = np.full((64, 96), 112, np.uint8)
        b = a.copy()
        b[20:28, 28:36] = 208
        forward = np.zeros((*a.shape, 2), np.float32)
        forward[..., 0] = 6
        back = -forward
        forward[40:44, 34:38] = 0  # inconsistent correspondence
        with patch.object(cv2, "DISOpticalFlow_create") as create:
            create.return_value.calc.side_effect = [forward, back]
            _, _, confidence = temporal._registration(b, a)
        self.assertEqual(confidence[:, :8].max(), 0)
        self.assertEqual(confidence[24, 32], 0)
        self.assertEqual(confidence[42, 42], 0)
        self.assertEqual(confidence[16, 64], 1)

    def test_cut_and_resize_start_fresh_even_if_frames_are_similar(self):
        src, sharp = pan()
        node = temporal.TemporalDetail()
        node.frame(src[0], sharp[0].copy(), .5, .45)
        for frame, target, cut in ((src[1], sharp[1], True),
                                   (src[0], sharp[0][:150], False),
                                   (src[1][:16], sharp[1][:32], False),
                                   (src[0], sharp[0], False)):
            out = cv2.GaussianBlur(target, (0, 0), 1.2)
            original = out.copy()
            node.frame(frame, out, .5, .45, cut=cut)
            np.testing.assert_array_equal(out, original)

    def test_previous_correction_does_not_recirculate(self):
        src, sharp = pan(0)
        soft = cv2.GaussianBlur(sharp[1], (0, 0), .8)

        def render(initial):
            node = temporal.TemporalDetail()
            middle, last = soft.copy(), sharp[0].copy()
            node.frame(src[0], initial.copy(), .45, .6)
            node.frame(src[0], middle, .45, .6)
            node.frame(src[0], last, .45, .6)
            return middle, last

        a, b = render(sharp[0]), render(soft)
        self.assertGreater(np.abs(a[0] - b[0]).max(), .005)
        np.testing.assert_array_equal(a[1], b[1])

    def test_disabled_and_bounded_output(self):
        src, sharp = pan()
        node = temporal.TemporalDetail()
        for strength, amount in ((0, 0), (1, .8)):
            out = np.empty_like(sharp[1])
            out[:] = (0, .5, 1)
            before = out.copy()
            node.frame(src[0], sharp[0].copy(), strength, amount)
            node.frame(src[1], out, strength, amount)
            change = np.abs(before - out).max()
            if not strength:
                self.assertEqual(change, 0)
            else:
                self.assertGreater(change, .01)
                self.assertLessEqual(change, .075001)
                self.assertTrue(np.isfinite(out).all())
                self.assertGreaterEqual(out.min(), 0)
                self.assertLessEqual(out.max(), 1)
