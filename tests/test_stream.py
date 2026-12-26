"""Run with python -m unittest discover -s tests. Needs torch, no GPU or weights."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("longvideo_test", ROOT / "__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
with patch.dict(sys.modules, {"folder_paths": SimpleNamespace()}):
    spec.loader.exec_module(package)

from longvideo_test import interpolation, nodes
from longvideo_test.restore import _sizes, _source_detail


def linear(model, frames, m):
    # Stand-in for native RIFE, which preserves each endpoint once.
    return torch.cat([
        torch.lerp(frames[i:i+1], frames[i+1:i+2], j / m)
        for i in range(len(frames) - 1) for j in range(m)
    ] + [frames[-1:]])


def sequence(n):
    return torch.linspace(0, 1, n)[:, None, None, None].expand(n, 2, 3, 3)


def prompt(index):
    return {"manager": {"inputs": {"requeue": index}}}


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.manager = SimpleNamespace(unique_id="manager", has_closed_inputs=False)
        self.enter = nodes.SeedVR2BatchOverlapIn()
        self.join = nodes.SeedVR2BatchOverlapOut()
        self.rate = nodes.SeedVR2StreamFPS()
        mock = patch.object(interpolation, "_native_interpolate", side_effect=linear)
        self.interpolate = mock.start()
        self.addCleanup(mock.stop)

    def run_batch(self, values, index, final, k, m, mode="blend", threshold=0):
        self.manager.has_closed_inputs = final
        p = prompt(index)
        x, n = self.enter.apply(values, self.manager, k, "in", p)
        self.assertEqual(len(x) % 4, 1)
        z, = self.join.apply(x, n, self.manager, k, mode, "join", p)
        result, fps = self.rate.apply(z, self.manager, 24000/1001, m, threshold,
                                      object(), "fps", p)
        self.assertAlmostEqual(fps, m * 24000/1001)
        self.assertGreater(len(result), 0)
        return result

    def test_partition_invariance(self):
        for n in (1, 2, 8, 9, 10, 17, 18, 19, 31):
            x = sequence(n)
            for m in (1, 2, 3, 4):
                expected = torch.cat([linear(None, x, m), x[-1:].expand(m-1, -1, -1, -1)])
                for k in (0, 4):
                    for mode in ("replace", "blend"):
                        with self.subTest(n=n, m=m, k=k, mode=mode):
                            parts = x.split(9)
                            y = torch.cat([self.run_batch(batch, i, i == len(parts)-1, k, m, mode)
                                           for i, batch in enumerate(parts)])
                            torch.testing.assert_close(y, expected)
                            self.assertFalse(self.manager._seedvr2_lv_state)
                            self.assertFalse(self.manager._seedvr2_restored)
                            self.assertFalse(self.manager._seedvr2_fps)

    def test_restarted_queue_ignores_abandoned_state(self):
        self.run_batch(sequence(9), 0, False, 4, 2)
        clean = self.run_batch(torch.zeros_like(sequence(3)), 0, True, 4, 2)
        self.assertEqual(len(clean), 6)
        self.assertEqual(clean.count_nonzero(), 0)

    def test_cut_at_batch_boundary_and_inside_batch(self):
        x = torch.zeros_like(sequence(4))
        x[2:] = 1
        a = self.run_batch(x[:2], 0, False, 0, 3, threshold=0.35)
        b = self.run_batch(x[2:], 1, True, 0, 3, threshold=0.35)
        expected = x.repeat_interleave(3, dim=0)
        torch.testing.assert_close(torch.cat([a, b]), expected)
        torch.testing.assert_close(self.run_batch(x, 0, True, 0, 3, threshold=0.35), expected)

    def test_blend_uses_matching_predictions_and_discards_padding(self):
        a, = self.join.apply(torch.zeros_like(sequence(9)), 9, self.manager, 4,
                             "blend", "join", prompt(0))
        self.manager.has_closed_inputs = True
        b, = self.join.apply(torch.ones_like(sequence(9)), 6, self.manager, 4,
                             "blend", "join", prompt(1))
        self.assertEqual(len(a) + len(b), 11)
        self.assertTrue(torch.all(b[0] == 0))
        self.assertTrue(torch.all(b[3:] == 1))
        self.assertTrue(torch.all((b[1] > 0) & (b[1] < b[2]) & (b[2] < 1)))

    def test_passthrough_and_missing_model(self):
        x = sequence(3)
        out, fps = self.rate.apply(x, self.manager, 24.0, 1)
        self.assertIs(out, x)
        self.assertEqual(fps, 24)
        self.interpolate.assert_not_called()
        with self.assertRaisesRegex(ValueError, "RIFE"):
            self.rate.apply(x, self.manager, 24.0, 2)

    def test_bad_batches_are_not_silently_shortened(self):
        with self.assertRaises(ValueError):
            self.join.apply(sequence(4), 5, self.manager, 0)
        with self.assertRaises(ValueError):
            self.enter.apply(sequence(4), self.manager, 4, "in", prompt(0))
        with self.assertRaisesRegex(RuntimeError, "endpoint"):
            self.rate.apply(sequence(4), self.manager, 24, 2, 0, object(), "fps", prompt(1))

    def test_sizing(self):
        self.assertEqual(_sizes(512, 1024, 2, 0, 0.75), ((768, 1536), (1024, 2048)))
        self.assertEqual(_sizes(2048, 1024, 2, 2, 0.75), ((2048, 1024), (2048, 1024)))
        self.assertEqual(_sizes(1080, 1920, 2, 0, 1)[1], (2160, 3840))

    def test_luma_detail_is_bounded(self):
        flat = torch.full((32, 32, 3), 0.5)
        self.assertLess(_source_detail(flat).abs().max().item(), 1e-6)
        flat[:16] = 1
        self.assertGreater(_source_detail(flat).abs().max().item(), 0)
        self.assertLessEqual(_source_detail(flat).abs().max().item(), 0.060001)

    def test_probe_fallback_uses_named_fields_and_fractional_rates(self):
        data = {"streams": [{"duration": "2.002", "r_frame_rate": "24000/1001",
                             "avg_frame_rate": "0/0"}]}
        with patch.dict(sys.modules, {"cv2": None}), \
                patch.object(nodes.shutil, "which", return_value="ffprobe"), \
                patch.object(nodes.subprocess, "check_output", return_value=json.dumps(data)):
            self.assertEqual(nodes._probe_video("test.mkv"), (24000 / 1001, 48, 2.002))

    def test_history_and_temporary_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp = root / "temp"
            temp.mkdir()
            paths = SimpleNamespace(get_output_directory=lambda: root / "output",
                                    get_temp_directory=lambda: temp)
            source, saved, video = root / "input.mp4", root / "saved.png", temp / "video.mp4"
            for file in (source, saved, video):
                file.touch()
            node = nodes.SeedVR2RemuxOriginalAudio()
            with patch.object(nodes, "folder_paths", paths), \
                    patch.object(node, "_ffmpeg", return_value="ffmpeg"), \
                    patch.object(nodes.subprocess, "run") as run:
                result = node.remux((False, [saved, video]), source, "video/final", "mkv", "copy", True)
                self.assertEqual(result["ui"]["images"][0], {
                    "filename": "final.mkv", "subfolder": "video", "type": "output"})
                self.assertIn("1:a?", run.call_args.args[0])
                self.assertTrue(saved.exists() and source.exists())
                self.assertFalse(video.exists())
                with self.assertRaises(ValueError):
                    node._next_output("../outside", "mkv")

    def test_workflow_links(self):
        for filename in (ROOT / "workflows").glob("*v2.0.json"):
            g = json.loads(filename.read_text(encoding="utf-8"))
            by_id = {node["id"]: node for node in g["nodes"]}
            self.assertEqual(len(by_id), len(g["nodes"]))
            self.assertEqual(len({link[0] for link in g["links"]}), len(g["links"]))
            for lid, src, a, dst, b, kind in g["links"]:
                origin, target = by_id[src]["outputs"][a], by_id[dst]["inputs"][b]
                self.assertIn(lid, origin["links"])
                self.assertEqual(lid, target["link"])
                self.assertEqual(origin["type"], kind)
                self.assertEqual(target["type"], kind)
            incoming = {by_id[dst]["inputs"][b]["name"]: (by_id[src]["type"], a)
                        for _, src, a, dst, b, _ in g["links"]
                        if by_id[dst]["type"] == "VHS_VideoCombine"}
            self.assertEqual(incoming["images"], ("SeedVR2StreamFPS", 0))
            self.assertEqual(incoming["frame_rate"], ("SeedVR2StreamFPS", 1))
            self.assertEqual(incoming["meta_batch"], ("VHS_BatchManager", 0))
