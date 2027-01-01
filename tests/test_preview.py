"""CPU checks for the diagnostic branch, with no model or ComfyUI runtime."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from test_stream import nodes, prompt, sequence
from longvideo_test import parallel, preview, quality


class FocusPreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "temporary images ü"
        paths = SimpleNamespace(get_temp_directory=lambda: str(self.folder))
        modules = patch.dict(sys.modules, {"folder_paths": paths, "longvideo_test.nodes": nodes})
        modules.start()
        self.addCleanup(modules.stop)

    def read(self, entries):
        entry, = entries
        self.assertEqual(entry["type"], "temp")
        self.assertEqual(entry["subfolder"], "")
        self.assertEqual(Path(entry["filename"]).name, entry["filename"])
        data = (self.folder / entry["filename"]).read_bytes()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def test_restored_view_scales_source_coordinates_and_preserves_both_inputs(self):
        original = np.zeros((180, 320, 3), np.float32)
        restored = np.full((360, 640, 3), [1., .2, 0.], np.float32)
        original.setflags(write=False)
        restored.setflags(write=False)
        # Face centres and dimensions are always measured on the original.
        decisions = [((40 + 80 * i, 90, 30, 40), label)
                     for i, label in enumerate(("full", "partial", "skip", "limit"))]
        view = preview.FocusPreview()
        with patch.object(cv2, "putText", wraps=cv2.putText) as text:
            view.capture(original, decisions, restored)
        labels = [call.args[1] for call in text.call_args_list]
        for caption in ("Full 1", "Partial 1", "Skipped 1", "Not selected 1", "Restored frame 1"):
            self.assertIn(caption, labels)
        pixels = self.read(view.flush())[-360:]
        for i, (_, label) in enumerate(decisions):
            x = 80 + 160 * i
            np.testing.assert_array_equal(pixels[180, x - 30], preview._KEY[label][1])
            np.testing.assert_array_equal(pixels[180, x], [255, 51, 0])
        self.assertFalse(original.any())
        self.assertTrue(np.all(restored == np.float32([1., .2, 0.])))
        self.assertEqual(view.flush(), [])

    def test_one_representative_thumbnail_per_batch_with_bounded_history(self):
        self.folder.mkdir()
        unrelated = self.folder / "SeedVR2_focus_other.png"
        unrelated.write_bytes(b"other run")
        source = np.zeros((1440, 810, 3), np.float32)
        view = preview.FocusPreview()
        view.capture(source, [])
        source[:, :, 2] = 1.
        view.capture(source, [((30, 40, 80, 90), "skip")])
        source.fill(0.)
        view.capture(source, [])
        entries = view.flush()
        image = self.read(entries)
        self.assertLessEqual(image.shape[0], 960 + 84)
        np.testing.assert_array_equal(image[-100, image.shape[1] // 2], [0, 0, 255])
        names = {entries[0]["filename"]}
        for _ in range(preview._KEEP + 2):
            view.capture(source, [])
            entry, = view.flush()
            self.assertNotIn(entry["filename"], names)
            names.add(entry["filename"])
        self.assertFalse((self.folder / entries[0]["filename"]).exists())
        self.assertEqual(len(list(self.folder.glob("*.png"))), preview._KEEP + 1)
        self.assertEqual(unrelated.read_bytes(), b"other run")

    def test_failed_write_skips_only_the_preview(self):
        view = preview.FocusPreview()
        view.capture(np.zeros((32, 48, 3), np.float32), [])
        with patch.object(preview, "NamedTemporaryFile", side_effect=PermissionError("locked")):
            self.assertEqual(view.flush(), [])
        self.assertEqual(view.flush(), [])
        view.capture(np.ones((32, 48, 3), np.float32), [])
        self.read(view.flush())

    def test_ui_is_opt_in_across_windows_requeues_and_eof(self):
        class Refiner:
            def __init__(self, profile):
                self.preview = preview.FocusPreview() if profile.diagnostic_preview else None

            def apply(self, source, restored):
                if self.preview:
                    for original, frame in zip(source, restored):
                        self.preview.capture(original.numpy(), [((1, 1, 1, 1), "full")], frame.numpy())
                return restored

        def restore(model, vae, window, **settings):
            return (window,)

        x = sequence(21).clone()
        plan = parallel.WindowPlan(5, 0, None)
        node = parallel.SeedVR2WindowRestore()
        with patch.object(parallel, "EnhancedPass", Refiner), \
                patch.object(parallel.SeedVR2LongVideoRestore, "restore", side_effect=restore):
            for active in (False, True):
                manager = SimpleNamespace(unique_id="manager", frames_per_batch=10)
                profile, = quality.SeedVR2FocusProfile().configure(
                    "Quality", False, 0, 4, .8, 112, .45, .35, diagnostic_preview=active)
                output = []
                for i, part in enumerate(x.split(10)):
                    manager.has_closed_inputs = i == 2
                    out = node.restore(None, None, part, manager, plan, profile=profile,
                                       unique_id="restore", prompt=prompt(i))
                    if active:
                        self.read(out["ui"]["images"])
                        out = out["result"]
                    else:
                        self.assertIsInstance(out, tuple)
                        self.assertFalse(self.folder.exists())
                    output.append(out[0])
                self.assertFalse(manager._seedvr2_refiners)
                self.assertTrue(torch.equal(torch.cat(output), sequence(21)))
        self.assertEqual(len(list(self.folder.glob("*.png"))), 3)
