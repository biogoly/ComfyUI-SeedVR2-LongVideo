"""CPU scheduling tests. No ComfyUI installation, weights or worker process needed."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from test_stream import package, nodes, sequence, prompt
from longvideo_test import parallel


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

    def step(self, state, x, i, final, join="blend", split=True, mix=0.5):
        manager, plan = state
        manager.has_closed_inputs = final
        out, = self.node.restore(
            object(), object(), x, manager, plan, unique_id="restore", prompt=prompt(i),
            join_mode=join, source_mix=mix, split_latent=split)
        return out

    def video(self, state, x, **kw):
        manager, _ = state
        parts = x.split(manager.frames_per_batch)
        out = torch.cat([self.step(state, part, i, i == len(parts) - 1, **kw)
                         for i, part in enumerate(parts)])
        self.assertEqual(len(out), len(x))
        self.assertFalse(manager._seedvr2_workers)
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
