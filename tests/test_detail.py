"""Offline face geometry and blending checks, with no model downloads."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from test_stream import package
from longvideo_test import detail, motion


def row(x=80., y=90., w=60., score=.93):
    # A synthetic observation with known scale, translation and eye spacing.
    points = (detail._LANDMARKS - [256., 274.]) * (w / 300.) + [x, y]
    return np.float32([x - w / 2, y - w * .65, w, w * 1.3, *points.ravel(), score])


class FaceTests(unittest.TestCase):
    def setUp(self):
        self.settings = detail.DetailSettings(.8, 160, 2, 0, .35)
        self.addCleanup(patch.stopall)
        mm = SimpleNamespace(throw_exception_if_processing_interrupted=Mock())
        patch.dict(sys.modules, {"comfy.model_management": mm, "longvideo_test.motion": motion}).start()

    def test_similarity_fit_and_profile_gate(self):
        face = row()
        box, transform, weight = detail._candidate(face, 160)
        self.assertAlmostEqual(weight, 1.)
        recovered = cv2.transform(face[4:14].reshape(1, 5, 2), transform)[0]
        np.testing.assert_allclose(recovered, detail._LANDMARKS, atol=.001)
        self.assertLess(detail._candidate(row(w=152), 160)[2], weight)
        for rejected in (row(w=170), row(w=9), row(score=.76)):
            self.assertIsNone(detail._candidate(rejected, 160))
        face[6:8] = face[4:6] + [1, 0]
        self.assertIsNone(detail._candidate(face, 160))

    def test_clipped_face_and_untouched_background(self):
        rgb = np.zeros((360, 400, 3), np.float32)
        box, transform, _ = detail._candidate(row(x=8.), 160)
        detail._blend(rgb, (180, 200, 3), box, transform,
                      np.ones((512, 512, 3), np.float32), .8)
        self.assertAlmostEqual(float(rgb[180, 16, 0]), .8, places=4)
        self.assertFalse(rgb[:, 100:].any())
        self.assertFalse(rgb[:70].any())
        self.assertTrue(np.isfinite(rgb).all())

    def test_no_tracks_across_misses_or_cuts(self):
        detection = row(x=140, y=135, w=90)[None]
        face = detail.FaceDetail.__new__(detail.FaceDetail)
        face.detector = Mock()
        face.detector.detect.side_effect = [(1, detection.copy()), (0, None),
                                           (1, detection.copy()), (1, detection.copy())]
        face.tracks, face.last = [], None
        face._restore = lambda crop: crop + .1
        image = np.full((180, 200, 3), .4, np.float32)
        output = np.full((360, 400, 3), .4, np.float32)
        self.assertEqual(face.frame(image, output, self.settings), 1)
        self.assertEqual(len(face.tracks), 1)
        prior = output.copy()
        self.assertEqual(face.frame(image, output, self.settings), 0)
        self.assertEqual(face.tracks, [])
        np.testing.assert_array_equal(output, prior)
        face.frame(image, output, self.settings)
        with patch.object(detail, "_match", wraps=detail._match) as match:
            face.frame(image + .4, output, self.settings)
            self.assertEqual(match.call_args.args[1], [])

    def test_missing_models_and_no_mutation_of_shared_input(self):
        with patch.object(detail, "_model_file", return_value=None):
            refiner = detail.DetailPass(self.settings)
        source = torch.zeros(1, 8, 8, 3)
        self.assertIs(refiner.apply(source, source), source)
        with self.assertRaises(ValueError):
            refiner.apply(source, source[:0])
        refiner.faces = Mock()
        def paint(src, dst, config):
            dst[:] = 1.
            return 1
        refiner.faces.frame.side_effect = paint
        out = refiner.apply(source, source.view_as(source))
        self.assertFalse(source.any())
        self.assertTrue(out.all())
