"""CPU scene detection and streaming tests with a deterministic RIFE stand-in."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from test_stream import interpolation, linear, prompt
from longvideo_test.scene import SceneDetector


def decisions(frames, threshold=0.35):
    detector = SceneDetector(threshold)
    return [detector.update(frame) for frame in frames]


def opposite_layouts():
    # Two shots share their entire histogram. Only the layout changes.
    first = np.full((96, 128, 3), 0.3, dtype=np.float32)
    first[:, 64:] = 0.7
    second = np.full_like(first, 0.3)
    second[48:] = 0.7
    return first, second


class SceneTests(unittest.TestCase):
    def test_cuts_with_matching_palette_and_solid_colours(self):
        a, b = opposite_layouts()
        self.assertLess(np.abs(a - b).mean(), 0.35)
        self.assertEqual(decisions([a, a, b, b, a]), [False, False, True, False, True])
        black = np.zeros_like(a)
        red = black.copy()
        red[:, :, 0] = 1
        self.assertEqual(decisions([black, red, black, black + 1]), [False, True, True, True])
        self.assertEqual(decisions([a, b, black, red], 0), [False] * 4)
        self.assertEqual(decisions([a, b], 0.9), [False, False])

    def test_fast_pan_with_new_content_and_fractional_thumbnail_shift(self):
        rng = np.random.default_rng(11)
        # The camera reveals new texture on each step, without wrapping pixels.
        wide = rng.integers(0, 2, (180, 540, 1)).astype(np.float32).repeat(3, axis=2)
        frames = [wide[:, x:x + 320] for x in (0, 73, 146, 219)]
        self.assertGreater(np.abs(frames[1] - frames[0]).mean(), 0.35)
        self.assertEqual(decisions(frames), [False] * 4)
        self.assertEqual(decisions(frames[::-1]), [False] * 4)

    def test_exposure_flash_clipped_highlights_and_dark_noise(self):
        rng = np.random.default_rng(17)
        frame = rng.random((80, 120, 3), dtype=np.float32) * 0.7
        flash = np.clip(frame + 0.55, 0, 1)
        self.assertGreater(np.abs(flash - frame).mean(), 0.35)
        self.assertEqual(decisions([frame, flash, frame]), [False] * 3)
        noise = rng.random((4, 80, 120, 3), dtype=np.float32) * 0.06
        self.assertEqual(decisions(noise), [False] * 4)

    def test_history_owns_its_thumbnail(self):
        detector = SceneDetector()
        a, b = opposite_layouts()
        self.assertFalse(detector.update(a))
        a[:] = b
        self.assertTrue(detector.update(a))
        self.assertFalse(detector.update(a))


class StreamSceneTests(unittest.TestCase):
    def setUp(self):
        self.node = interpolation.SeedVR2StreamFPS()
        self.enhanced = SimpleNamespace(enhanced=True)
        self.manager = SimpleNamespace(unique_id="manager")
        mock = patch.object(interpolation, "_native_interpolate", side_effect=linear)
        self.interpolate = mock.start()
        self.addCleanup(mock.stop)

    def batch(self, x, index, final, profile=None, threshold=0.35, m=2):
        self.manager.has_closed_inputs = final
        out, fps = self.node.apply(x, self.manager, 24, m, threshold, object(),
                                   "fps", prompt(index), profile=profile)
        self.assertEqual(fps, 24 * m)
        return out

    def test_enhanced_cut_and_flash_across_batches(self):
        a, b = opposite_layouts()
        # The exposure change is interpolated. The different shot is held.
        x = torch.from_numpy(np.stack([a, np.clip(a + 0.55, 0, 1), a,
                                      b, np.clip(b - 0.55, 0, 1), b]))
        expected = torch.cat([linear(None, x[:3], 3), x[2:3].repeat_interleave(2, dim=0),
                              linear(None, x[3:], 3), x[-1:].repeat_interleave(2, dim=0)])
        for size in (1, 2, 3, 6):
            with self.subTest(batch=size):
                chunks = x.split(size)
                actual = torch.cat([self.batch(chunk, i, i == len(chunks) - 1, self.enhanced, m=3)
                                    for i, chunk in enumerate(chunks)])
                self.assertTrue(torch.equal(actual, expected))
                self.assertFalse(self.manager._seedvr2_fps)
        # Exercise the 4K path of one RIFE interval per block using tiny tensors.
        with patch.object(torch.Tensor, "element_size", return_value=4096):
            actual = self.batch(x, 0, True, self.enhanced, m=3)
        self.assertTrue(torch.equal(actual, expected))

    def test_legacy_profiles_and_threshold_zero(self):
        optional = self.node.INPUT_TYPES()["optional"]
        self.assertEqual(optional["profile"], ("SEEDVR2_PROFILE",))
        a, b = opposite_layouts()
        x = torch.from_numpy(np.stack([a, b]))
        expected = torch.cat([linear(None, x, 2), x[-1:]])
        with patch.object(interpolation, "SceneDetector") as detector:
            for profile in (None, SimpleNamespace(enhanced=False)):
                actual = self.batch(x, 0, True, profile)
                self.assertTrue(torch.equal(actual, expected))
            actual = self.batch(x, 0, True, self.enhanced, threshold=0)
            self.assertTrue(torch.equal(actual, expected))
            self.assertIs(self.batch(x, 0, True, self.enhanced, m=1), x)
            detector.assert_not_called()
        held = self.batch(x, 0, True, self.enhanced)
        self.assertTrue(torch.equal(held, x.repeat_interleave(2, dim=0)))
        self.assertTrue(torch.equal(self.batch(x, 0, True, self.enhanced, threshold=0.9), expected))

    def test_fresh_queue_discards_abandoned_endpoint(self):
        a, b = opposite_layouts()
        self.batch(torch.from_numpy(a[None]), 0, False, self.enhanced)
        x = torch.from_numpy(np.stack([b, b + 0.1]))
        actual = self.batch(x, 0, True, self.enhanced)
        self.assertTrue(torch.equal(actual, torch.cat([linear(None, x, 2), x[-1:]])))
        self.assertFalse(self.manager._seedvr2_fps)
