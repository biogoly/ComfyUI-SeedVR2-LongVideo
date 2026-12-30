"""Check v2.3 profile wiring, tile fusion, bounded face batches and legacy behavior."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from test_stream import ROOT, package
from test_detail import row
from longvideo_test import crowd, quality


def profile(preset="Quality", **overrides):
    node = quality.SeedVR2QualityProfile()
    settings = {key: spec[1]["default"] for key, spec in node.INPUT_TYPES()["required"].items()}
    settings.update(preset=preset, **overrides)
    return node.configure(**settings)[0]


class ProfileTests(unittest.TestCase):
    def test_v23_upload_defaults(self):
        graph = json.loads((ROOT / "workflows/SeedVR2_LongVideo_RIFE_v2.3.json").read_text(encoding="utf8"))
        nodes = {n["id"]: n for n in graph["nodes"]}
        settings = nodes[116]["widgets_values"]
        self.assertEqual((settings["format"], settings["pix_fmt"], settings["crf"]),
                         ("video/h264-mp4", "yuv420p", 18))
        self.assertFalse(settings["save_output"])
        self.assertEqual(nodes[117]["widgets_values"][2:4], ["mp4", "copy"])
        self.assertNotIn("CRF 12", nodes[116]["title"])
        self.assertIn("MP4", nodes[118]["widgets_values"][0])
        remux = package.NODE_CLASS_MAPPINGS[nodes[117]["type"]]
        choices, options = remux.INPUT_TYPES()["required"]["container"]
        self.assertEqual(options["default"], "mp4")
        self.assertIn("mkv", choices)

    def test_links_and_controls(self):
        graph = json.loads((ROOT / "workflows/SeedVR2_LongVideo_RIFE_v2.3.json").read_text(encoding="utf8"))
        nodes = {n["id"]: n for n in graph["nodes"]}
        control = nodes[124]
        cls = package.NODE_CLASS_MAPPINGS[control["type"]]
        spec = cls.INPUT_TYPES()["required"]
        defaults = {k: v[1]["default"] for k, v in spec.items()}
        self.assertEqual(control["widgets_values"], list(defaults.values()))
        self.assertEqual(control["widgets_values_named"], defaults)
        self.assertFalse(defaults["experimental_reference"])
        self.assertEqual(defaults["preset"], "Quality")
        self.assertEqual(len(graph["links"]), len({link[0] for link in graph["links"]}))
        for key, src, out, dst, slot, kind in graph["links"]:
            self.assertIn(key, nodes[src]["outputs"][out]["links"])
            self.assertEqual(key, nodes[dst]["inputs"][slot]["link"])
        for dst in (114, 120):
            schema = package.NODE_CLASS_MAPPINGS[nodes[dst]["type"]].INPUT_TYPES()
            self.assertEqual(schema["optional"]["profile"], ("SEEDVR2_PROFILE",))
            self.assertEqual(nodes[dst]["inputs"][-1]["name"], "profile")
            self.assertIn(nodes[dst]["inputs"][-1]["link"], control["outputs"][0]["links"])
        self.assertIsNone(nodes[114]["inputs"][5]["link"])

    def test_presets_resolve_before_window_restore(self):
        for name in quality.PRESETS:
            settings = dict(processing_scale=.725, scale=2)
            p = profile(name, experimental_reference=True)
            resolved = p.prepare(settings)
            self.assertEqual(p.enhanced, name in ("Quality", "Crowd", "Maximum"))
            self.assertEqual(p.reference, p.enhanced)
            self.assertEqual(p.tiled, name in ("Crowd", "Maximum"))
            self.assertEqual(p.detail.max_faces, 16 if p.tiled else 4)
            self.assertEqual(settings["processing_scale"], 1. if name == "Maximum" else .725)
            self.assertEqual(settings["scale"], 2)
            self.assertIs(resolved, None if name == "Fast" else p.detail if name == "Balanced" else p)
        self.assertEqual(profile("Crowd", max_faces=32).detail.max_faces, 32)
        self.assertIsNone(profile("Crowd", face_strength=0, motion_strength=0).prepare({}))
        self.assertFalse(profile("Quality", face_strength=0, experimental_reference=True).reference)

    def test_missing_models_leave_motion_available(self):
        with patch.object(crowd, "_model_file", return_value=None):
            stage = quality.EnhancedPass(profile())
            self.assertIsNone(stage.faces)
            self.assertIsNotNone(stage.motion)

    def test_never_overwrite_shared_source_or_use_a_misaligned_source(self):
        module = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        stage = quality.EnhancedPass(profile(face_strength=0))
        data = torch.zeros(2, 32, 48, 3)
        stage.motion.frame = lambda s, dst, *args, **kwargs: dst.fill(.5)
        with patch.dict(sys.modules, {"comfy.model_management": module}):
            out = stage.apply(data, data.view_as(data))
            self.assertFalse(data.any())
            self.assertTrue((out == .5).all())
            with self.assertRaises(ValueError):
                stage.apply(data, data[:1])


class CrowdTests(unittest.TestCase):
    def test_coverage_seams_and_nonduplicate_boxes(self):
        for side in (250, 832, 835, 1392, 2160, 3840, 7680):
            starts = crowd._starts(side)
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1], max(0, side - 832))
            self.assertTrue(all(0 < b - a <= 640 for a, b in zip(starts, starts[1:])))
        # A 1280x512 full view then two scaled tiles. Same face on both tiles.
        net = Mock()
        net.detect.side_effect = [(1, row(630, 180, 40)[None]),
                                  (1, row(945, 270, 60)[None]),
                                  (1, row((630 - 448) * 1.5, 270, 60)[None])]
        check = Mock()
        detections = crowd._detect(net, np.zeros((512, 1280, 3), np.float32), True, check)
        self.assertEqual(check.call_count, 3)
        self.assertEqual(len(detections), 1)
        self.assertAlmostEqual(detections[0][0], 610.)

    def test_large_faces_can_guide_but_never_get_restored(self):
        source = np.ones((360, 640, 3), np.float32)
        rows = [row(300, 180, 172), row(60, 70, 53)]
        ordinary, _ = crowd._candidates(rows, source, profile().detail, False)
        optional, _ = crowd._candidates(rows, source, profile().detail, True)
        self.assertEqual(len(ordinary), 1)
        self.assertEqual([c[3] for c in optional], [True, False])
        self.assertTrue(all(c[1].shape == (512, 512, 3) for c in optional))

    def test_adapt_to_blur_and_face_size(self):
        sharp = np.random.default_rng(32).random((512, 512, 3), dtype=np.float32)
        soft = cv2.GaussianBlur(sharp, (0, 0), 6)
        self.assertLess(crowd._adaptive(sharp, 102, 112), crowd._adaptive(soft, 102, 112))
        self.assertGreater(crowd._adaptive(sharp, 30, 112), crowd._adaptive(sharp, 102, 112))

    def test_out_of_memory_halves_batch_without_dropping_or_reordering(self):
        model = Mock()
        stage = crowd.CrowdFaces(profile(), model)
        sizes = []
        def restore(batch):
            sizes.append(len(batch))
            if len(batch) > 2:
                raise torch.cuda.OutOfMemoryError()
            return batch
        model._restore_batch.side_effect = restore
        jobs = [(i, None, np.array([i])) for i in range(7)]
        outputs = list(stage._batches(jobs, lambda: None))
        self.assertEqual(sizes, [4, 2, 2, 2, 1])
        self.assertEqual([int(img[0]) for _, img in outputs], list(range(7)))
        model._restore_batch.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            list(stage._batches(jobs[:1], lambda: None))
        model._restore_batch.side_effect = RuntimeError("bad model")
        with self.assertRaisesRegex(RuntimeError, "bad model"):
            list(stage._batches(jobs, lambda: None))

    def test_cut_drops_the_entire_tracker(self):
        stage = crowd.CrowdFaces(profile("Crowd"), Mock())
        old = stage.tracker
        module = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        image = np.zeros((64, 64, 3), dtype=np.float32)
        with patch.dict(sys.modules, {"comfy.model_management": module}), patch.object(
                crowd, "_detect", return_value=[]):
            self.assertEqual(stage.frame(image, image, False), (0, 0))
            self.assertIs(stage.tracker, old)
            self.assertEqual(stage.frame(image, image, True), (0, 0))
            self.assertIsNot(stage.tracker, old)
