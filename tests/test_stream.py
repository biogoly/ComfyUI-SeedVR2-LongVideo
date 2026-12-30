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
                self.assertNotIn("-movflags", run.call_args.args[0])
                self.assertTrue(saved.exists() and source.exists())
                self.assertFalse(video.exists())
                with self.assertRaises(ValueError):
                    node._next_output("../outside", "mkv")

    def test_mp4_faststart_and_audio_retry_copy_the_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = SimpleNamespace(get_output_directory=lambda: root)
            source, video = root / "input.mov", root / "stream.mp4"
            source.touch()
            video.touch()
            node = nodes.SeedVR2RemuxOriginalAudio()
            rejected = nodes.subprocess.CalledProcessError(1, ["ffmpeg"])
            with patch.object(nodes, "folder_paths", paths), \
                    patch.object(node, "_ffmpeg", return_value="ffmpeg"), \
                    patch.object(nodes.subprocess, "run", side_effect=[rejected, None]) as run:
                result = node.remux((False, [video]), source, "post", "mp4", "copy", False)
            self.assertEqual(Path(result["result"][0]).name, "post.mp4")
            self.assertEqual(run.call_count, 2)
            for call, codec in zip(run.call_args_list, ("copy", "aac")):
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index("-c:v") + 1], "copy")
                self.assertEqual(cmd[cmd.index("-c:a") + 1], codec)
                self.assertEqual(cmd[cmd.index("-movflags") + 1], "+faststart")

    def test_workflow_links(self):
        for filename in (ROOT / "workflows").glob("*v2.*.json"):
            g = json.loads(filename.read_text(encoding="utf-8"))
            by_id = {node["id"]: node for node in g["nodes"]}
            self.assertEqual(len(by_id), len(g["nodes"]))
            ids = [link[0] for link in g["links"]]
            self.assertEqual(len(set(ids)), len(ids))
            self.assertCountEqual(ids, [pin["link"] for n in g["nodes"]
                                        for pin in n["inputs"] if pin.get("link") is not None])
            self.assertCountEqual(ids, [lid for n in g["nodes"] for pin in n["outputs"]
                                        for lid in pin.get("links") or []])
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

    def test_v21_workflow_preserves_settings_and_routes_windows(self):
        def load(version):
            path = ROOT / "workflows" / f"SeedVR2_LongVideo_RIFE_v{version}.json"
            graph = json.loads(path.read_text(encoding="utf-8"))
            return {node["id"]: node for node in graph["nodes"]}, graph["links"]

        old, _ = load("2.0")
        current, links = load("2.1")
        self.assertEqual(set(current), (set(old) - {113, 115}) | {123})
        for uid, node in current.items():
            if uid in (114, 123) or node["type"] == "MarkdownNote":
                continue
            with self.subTest(node=uid):
                for field in ("type", "widgets_values", "widgets_values_named"):
                    self.assertEqual(node.get(field), old[uid].get(field))

        # Verify both positional and named widget formats against the real node
        # schemas so a newly inserted control cannot silently shift saved values.
        def check_node(uid, name, sockets, widgets):
            node = current[uid]
            self.assertEqual(node["type"], name)
            cls = package.NODE_CLASS_MAPPINGS[name]
            required = cls.INPUT_TYPES()["required"]
            self.assertEqual(list(required), list(sockets) + list(widgets))
            self.assertEqual([pin["name"] for pin in node["inputs"]], list(sockets))
            self.assertEqual([pin["type"] for pin in node["inputs"]],
                             [required[key][0] for key in sockets])
            self.assertEqual(tuple(pin["type"] for pin in node["outputs"]), cls.RETURN_TYPES)
            self.assertEqual(node["widgets_values"], list(widgets.values()))
            self.assertEqual(node["widgets_values_named"], widgets)
            incoming = {node["inputs"][b]["name"]: (src, a)
                        for _, src, a, dst, b, _ in links if dst == uid}
            self.assertEqual(incoming, sockets)

        check_node(123, "SeedVR2GPUPlan", {
            "window_frames": (110, 4), "overlap_frames": (110, 5),
        }, {"dual_gpu": False})
        self.assertIs(current[123]["widgets_values"][0], False)
        plan = package.NODE_CLASS_MAPPINGS["SeedVR2GPUPlan"].INPUT_TYPES()["required"]
        self.assertIs(plan["dual_gpu"][1]["default"], False)
        for key in ("window_frames", "overlap_frames"):
            self.assertTrue(plan[key][1]["forceInput"])
        check_node(114, "SeedVR2WindowRestore", {
            "model": (121, 0), "vae": (122, 0), "images": (112, 0),
            "meta_batch": (111, 0), "plan": (123, 1),
        }, {**old[114]["widgets_values_named"], "join_mode": "blend"})
        self.assertEqual(current[114]["widgets_values"], old[114]["widgets_values"] + ["blend"])
        sources = {(dst, current[dst]["inputs"][b]["name"]): (src, a)
                   for _, src, a, dst, b, _ in links}
        self.assertEqual(sources[111, "frames_per_batch"], (123, 0))
        self.assertEqual(sources[112, "meta_batch"], (111, 0))
        self.assertEqual(sources[120, "images"], (114, 0))
        self.assertEqual(sources[120, "meta_batch"], (111, 0))
        self.assertEqual(sources[120, "source_fps"], (110, 1))
        self.assertEqual(sources[120, "interp_model"], (119, 0))
