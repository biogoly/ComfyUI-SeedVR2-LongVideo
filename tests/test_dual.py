"""CPU scheduling tests. No ComfyUI installation, weights or worker process needed."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from test_stream import ROOT, package, nodes, sequence, prompt
from longvideo_test import parallel


DETAIL_WIDGETS = dict(enabled=True, face_strength=0.8, max_face_size=112, max_faces=4,
                      motion_strength=0.45, temporal_strength=0.35)


class DetailWorkflowTests(unittest.TestCase):
    def test_v22_adds_only_the_optional_detail_connection(self):
        def load(version):
            path = ROOT / "workflows" / f"SeedVR2_LongVideo_RIFE_v{version}.json"
            graph = json.loads(path.read_text(encoding="utf-8"))
            controls = {n["id"]: n for n in graph["nodes"] if n["type"] != "MarkdownNote"}
            return controls, [link[1:] for link in graph["links"]]

        old, old_links = load("2.1")
        current, links = load("2.2")
        self.assertEqual(set(current), set(old) | {124})
        for uid, node in old.items():
            with self.subTest(node=uid):
                for field in ("type", "mode", "widgets_values", "widgets_values_named"):
                    self.assertEqual(current[uid].get(field), node.get(field))
        self.assertCountEqual(links, old_links + [[124, 0, 114, 5, "SEEDVR2_DETAIL"]])
        pin = current[114]["inputs"][5]
        self.assertEqual((pin["name"], pin["type"]), ("detail_refiner", "SEEDVR2_DETAIL"))
        restore = package.NODE_CLASS_MAPPINGS[current[114]["type"]]
        self.assertEqual(restore.INPUT_TYPES()["optional"][pin["name"]], (pin["type"],))

        node = current[124]
        self.assertEqual(node["type"], "SeedVR2DetailRefiner")
        self.assertEqual(node["inputs"], [])
        cls = package.NODE_CLASS_MAPPINGS[node["type"]]
        self.assertEqual(cls.RETURN_TYPES, (pin["type"],))
        self.assertEqual(cls.RETURN_NAMES, (pin["name"],))
        required = cls.INPUT_TYPES()["required"]
        self.assertEqual(list(required), list(DETAIL_WIDGETS))
        self.assertEqual({k: v[1]["default"] for k, v in required.items()}, DETAIL_WIDGETS)
        self.assertEqual(node["widgets_values"], list(DETAIL_WIDGETS.values()))
        self.assertEqual(node["widgets_values_named"], DETAIL_WIDGETS)
        self.assertIs(node["widgets_values"][0], True)


def predict(x):
    # The same frame gets different predictions in overlapping windows. Both
    # endpoints and the repeated padding at the tail influence every prediction.
    # Normalize the expanded test fixture so the mean uses the same reduction
    # order before and after a simulated worker transfer.
    x = x.contiguous()
    return 0.5 * x + 0.25 * x.mean(dim=0) + 0.125 * (x[:1] + x[-1:])


def legacy(x, width, overlap, join):
    """v2.0 graph: one window per requeue, with its actual input/output nodes."""
    manager = SimpleNamespace(unique_id="manager", frames_per_batch=width)
    windows, outputs = [], []
    for i, part in enumerate(x.split(width)):
        manager.has_closed_inputs = (i + 1) * width >= len(x)
        window, count = nodes.SeedVR2BatchOverlapIn().apply(
            part, manager, overlap, "in", prompt(i))
        windows.append(window)
        frames, = nodes.SeedVR2BatchOverlapOut().apply(
            predict(window), count, manager, overlap, join, "out", prompt(i))
        outputs.append(frames)
    return torch.cat(outputs), windows


class Cancelled(BaseException):
    """Like ComfyUI's InterruptProcessingException, bypass ordinary fallback."""


class DualWindowTests(unittest.TestCase):
    def setUp(self):
        # test_stream loads the package in an isolated module registry. Keep its
        # original nodes visible to the restore method's deferred relative import.
        self.start_patch(patch.dict(sys.modules, {"longvideo_test.nodes": nodes}))
        self.local = []
        self.remote = []
        self.workers = []
        self.fail_on = None
        self.device = self.start_patch(patch.object(parallel, "_secondary_gpu", return_value="GPU-test"))
        self.factory = self.start_patch(patch.object(parallel, "GPUWorker", side_effect=self.new_worker))
        self.limit = self.start_patch(patch.object(parallel, "_auto_limit", side_effect=lambda _, n: min(n, 13)))
        self.restore = self.start_patch(patch.object(
            parallel.SeedVR2LongVideoRestore, "restore", side_effect=self.run_local))
        self.node = package.NODE_CLASS_MAPPINGS["SeedVR2WindowRestore"]()
        self.planner = package.NODE_CLASS_MAPPINGS["SeedVR2GPUPlan"]()

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def run_local(self, model, vae, window, chunk_limit=None, **settings):
        self.local.append(window)
        if settings["source_mix"] == 1:
            return (window,)
        if chunk_limit is not None and settings["split_latent"]:
            chunk_limit(object())
        return (predict(window),)

    def new_worker(self, device, graph, key, model, vae):
        worker = Mock(spec=["submit", "set_limit", "result", "close"])
        self.workers.append(worker)

        def submit(window, settings):
            self.remote.append(window.clone())

        def result():
            if len(self.remote) == self.fail_on:
                raise RuntimeError("worker stopped")
            return predict(self.remote[-1])

        worker.submit.side_effect = submit
        worker.result.side_effect = result
        return worker

    def plan(self, width=9, overlap=4, dual=True):
        info = self.planner.plan(width, overlap, dual)
        batch, plan = info["result"]
        self.assertEqual(info["ui"]["frames_per_batch"], [batch])
        return SimpleNamespace(unique_id="manager", frames_per_batch=batch), plan

    def step(self, state, x, i, final, join="blend", split=True, mix=0.5, **kwargs):
        manager, plan = state
        manager.has_closed_inputs = final
        out, = self.node.restore(
            object(), object(), x, manager, plan, unique_id="restore", prompt=prompt(i),
            join_mode=join, source_mix=mix, split_latent=split, **kwargs)
        return out

    def video(self, state, x, **kw):
        manager, _ = state
        parts = x.split(manager.frames_per_batch)
        out = torch.cat([self.step(state, part, i, i == len(parts) - 1, **kw)
                         for i, part in enumerate(parts)])
        self.assertEqual(len(out), len(x))
        self.assertFalse(manager._seedvr2_workers)
        self.assertFalse(manager._seedvr2_refiners)
        self.assertFalse(manager._seedvr2_lv_state)
        self.assertFalse(manager._seedvr2_restored)
        return out

    def assert_windows(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertEqual(len(a) % 4, 1)
            self.assertTrue(torch.equal(a, b))

    def test_single_and_paired_match_legacy_for_full_and_partial_windows(self):
        for width, overlap in ((9, 0), (9, 4), (25, 8)):
            for n in (1, 2, width, width + 2, 2 * width, 2 * width + 1,
                      3 * width, 3 * width + 3, 4 * width, 4 * width + 2):
                for join in ("blend", "replace"):
                    x = sequence(n)
                    expected, windows = legacy(x, width, overlap, join)
                    for dual in (False, True):
                        with self.subTest(width=width, k=overlap, n=n, join=join, dual=dual):
                            self.local.clear()
                            self.remote.clear()
                            self.workers.clear()
                            state = self.plan(width, overlap, dual)
                            self.assertEqual(state[0].frames_per_batch, width * (2 if dual else 1))
                            self.assertTrue(torch.equal(self.video(state, x, join=join), expected))
                            self.assert_windows(self.local, windows[::2] if dual else windows)
                            self.assert_windows(self.remote, windows[1::2] if dual else [])
                            self.assertEqual(len(self.workers), int(dual and n > width))
                            for worker in self.workers:
                                worker.close.assert_called_once_with()

    def test_split_budget_uses_longer_window_and_is_shared(self):
        self.video(self.plan(), sequence(18))
        self.assertEqual(self.limit.call_args.args[1], 13)
        self.workers[0].set_limit.assert_called_once_with(13)
        self.video(self.plan(), sequence(18), split=False)
        self.workers[1].set_limit.assert_not_called()

    @patch.object(parallel, "EnhancedPass", autospec=True)
    def test_maximum_is_shared_and_refinement_survives_worker_failure(self, factory):
        profile, = package.NODE_CLASS_MAPPINGS["SeedVR2QualityProfile"]().configure(
            "Maximum", True, 0, 4, .8, 112, .45, .35)
        self.fail_on = 2
        frames = sequence(65)
        apply = factory.return_value.apply
        apply.side_effect = lambda original, restored: restored
        result = self.video(self.plan(), frames, profile=profile, processing_scale=.70)
        expected, _ = legacy(frames, 9, 4, "blend")
        self.assertTrue(torch.equal(result, expected))
        factory.assert_called_once_with(profile)
        self.assertTrue(torch.equal(torch.cat([c.args[0] for c in apply.call_args_list]), frames))
        self.assertTrue(all(c.kwargs["processing_scale"] == 1 for c in self.restore.call_args_list))
        self.assertEqual(self.workers[0].submit.call_count, 2)
        for call in self.workers[0].submit.call_args_list:
            options = call.args[1]
            self.assertEqual(options["processing_scale"], 1.)
            self.assertNotIn("profile", options)
            self.assertNotIn("detail_refiner", options)

    @patch.object(parallel, "DetailPass", autospec=True)
    def test_disabled_detail_is_exact_passthrough(self, factory):
        configure = package.NODE_CLASS_MAPPINGS["SeedVR2DetailRefiner"]().configure
        x = sequence(38)
        expected, _ = legacy(x, 9, 4, "blend")
        for overrides in (dict(enabled=False), dict(face_strength=0, motion_strength=0)):
            settings, = configure(**{**DETAIL_WIDGETS, **overrides})
            self.assertIsNone(settings)
            self.assertTrue(torch.equal(self.video(self.plan(), x, detail_refiner=settings), expected))
        factory.assert_not_called()

    def test_detail_sees_each_source_and_joined_frame_once_across_requeues(self):
        settings, = package.NODE_CLASS_MAPPINGS["SeedVR2DetailRefiner"]().configure(**DETAIL_WIDGETS)
        x = sequence(65)  # Four paired batches, ending with a padded two-frame tail.
        expected, _ = legacy(x, 9, 4, "blend")
        for dual, failure in ((False, None), (True, None), (True, 2)):
            with self.subTest(dual=dual, failure=failure), patch.object(
                    parallel, "DetailPass", autospec=True) as factory:
                self.remote.clear()
                self.fail_on = failure
                apply = factory.return_value.apply
                apply.side_effect = lambda source, joined: joined + 1
                actual = self.video(self.plan(dual=dual), x, detail_refiner=settings)
                factory.assert_called_once_with(settings)
                self.assertEqual(len(self.remote), (failure or 4) if dual else 0)
                sources, joined = zip(*(call.args for call in apply.call_args_list))
                self.assertEqual(list(map(len, sources)), list(map(len, joined)))
                self.assertTrue(torch.equal(torch.cat(sources), x))
                self.assertTrue(torch.equal(torch.cat(joined), expected))
                self.assertTrue(torch.equal(actual, expected + 1))

    @patch.object(parallel, "DetailPass", autospec=True)
    def test_detail_resets_on_restart_and_cleans_up_on_interrupt(self, factory):
        state = self.plan()
        manager, _ = state
        settings, = package.NODE_CLASS_MAPPINGS["SeedVR2DetailRefiner"]().configure(**DETAIL_WIDGETS)
        factory.return_value.apply.side_effect = lambda source, joined: joined
        self.step(state, sequence(18), 0, False, detail_refiner=settings)
        self.assertTrue(manager._seedvr2_refiners)
        factory.return_value.apply.side_effect = Cancelled()
        with self.assertRaises(Cancelled):
            self.step(state, sequence(18), 0, False, detail_refiner=settings)
        self.assertEqual(factory.call_count, 2)
        self.assertFalse(manager._seedvr2_refiners)
        self.assertFalse(manager._seedvr2_workers)
        for worker in self.workers:
            worker.close.assert_called_once_with()

    def test_late_failure_only_replays_failed_window_then_stays_local(self):
        x = sequence(65)
        expected, windows = legacy(x, 9, 4, "blend")
        self.fail_on = 2
        state = self.plan()
        self.assertTrue(torch.equal(self.video(state, x), expected))
        self.assert_windows(self.remote, [windows[1], windows[3]])
        self.assert_windows(self.local, windows[:1] + windows[2:])
        self.factory.assert_called_once()
        self.workers[0].close.assert_called_once_with()
        # A new video on the same manager must be allowed to try again.
        self.assertTrue(torch.equal(self.video(state, x[:18]), legacy(x[:18], 9, 4, "blend")[0]))
        self.assertEqual(len(self.workers), 2)

    def test_worker_start_failure_preserves_each_window(self):
        self.factory.side_effect = OSError("worker unavailable")
        x = sequence(39)
        expected, windows = legacy(x, 9, 4, "replace")
        self.assertTrue(torch.equal(self.video(self.plan(), x, join="replace"), expected))
        self.assert_windows(self.local, windows)
        self.factory.assert_called_once()

    def test_cancellation_during_worker_wait_propagates_and_closes(self):
        state = self.plan()
        self.step(state, sequence(18), 0, False)
        worker, = self.workers
        worker.result.side_effect = Cancelled()
        with self.assertRaises(Cancelled):
            self.step(state, sequence(18), 1, False)
        self.assertEqual(len(self.local), 2)
        worker.close.assert_called_once_with()
        self.assertFalse(state[0]._seedvr2_workers)

    def test_requeue_zero_discards_abandoned_worker_and_overlap(self):
        state = self.plan()
        self.step(state, sequence(18), 0, False)
        self.assertFalse(self.video(state, torch.zeros_like(sequence(2))).count_nonzero())
        self.workers[0].close.assert_called_once_with()

    def test_no_second_gpu_and_lanczos_only_never_launch(self):
        self.plan(dual=False)
        self.device.assert_not_called()
        x = sequence(38)
        self.assertTrue(torch.equal(self.video(self.plan(), x, mix=1), x))
        self.device.side_effect = RuntimeError("one visible GPU")
        state = self.plan()
        self.assertEqual(state[0].frames_per_batch, 9)
        self.assertIsNone(state[1].secondary)
        self.assertTrue(torch.equal(self.video(state, x), legacy(x, 9, 4, "blend")[0]))
        self.factory.assert_not_called()

    def test_invalid_plan_or_short_nonfinal_batch_stops_before_restore(self):
        for width, overlap in ((8, 0), (9, -4), (9, 2), (9, 8)):
            with self.assertRaises(ValueError):
                self.plan(width, overlap)
        with self.assertRaises(ValueError):
            self.step(self.plan(), sequence(17), 0, False)
        self.restore.assert_not_called()
        self.factory.assert_not_called()
