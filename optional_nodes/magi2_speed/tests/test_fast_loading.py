import sys
import threading
import time
import types
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
import fast_loading as fl  # noqa: E402


class Buffer:
    def __init__(self):
        self.data = torch.zeros(4)

    def release(self):
        self.data = None


def read(task, buffers):
    buffers["a"].data.fill_(task[0] * 100 + task[1])
    return {"a": buffers["a"].data}


class Plan(unittest.TestCase):
    def test_counts_and_spacing(self):
        layers = list(range(2, 38))
        plan = fl.plan_layers(layers, 6, 14)
        places = list(plan.values())
        self.assertEqual((places.count("card"), places.count("ram")), (6, 14))
        disk = [i for i in layers if i not in plan]
        self.assertEqual(len(disk), 16)
        self.assertLessEqual(max(b - a for a, b in zip(disk, disk[1:])), 3)

    def test_edges(self):
        layers = list(range(5))
        self.assertEqual(fl.plan_layers(layers, 0, 0), {})
        self.assertEqual(len(fl.plan_layers(layers, 9, 9)), 5)
        for total in range(1, 40):
            for count in range(total + 1):
                self.assertEqual(len(fl.spread(count, total)), count)


class Ahead(unittest.TestCase):
    def test_right_data_and_no_overwrite(self):
        ahead = fl.ReadAhead(read, lambda: {"a": Buffer()}, 3)
        tasks = [(i, h) for i in range(6) for h in range(4)]
        for _ in range(2):
            ahead.start(tasks)
            slots = [{"a": Buffer()} for _ in range(2)]
            held = []
            for n, task in enumerate(tasks):
                got = ahead.take(task, slots[n % 2])["a"]
                held = [*held[-1:], (task, got)]
                time.sleep(0.001)
                for (i, h), value in held:  # the last two stay as they were while the thread reads on
                    self.assertTrue(bool((value == i * 100 + h).all()))
        ahead.close()

    def test_reads_ahead_only_as_far_as_allowed(self):
        done = []
        ahead = fl.ReadAhead(lambda t, b: done.append(t) or read(t, b), lambda: {"a": Buffer()}, 3)
        ahead.start([(0, h) for h in range(10)])
        time.sleep(0.1)
        self.assertEqual(len(done), 3)
        ahead.close()

    def test_error_and_stop_reach_the_waiting_thread(self):
        def broken(task, buffers):
            raise OSError("disk")

        ahead = fl.ReadAhead(broken, lambda: {"a": Buffer()}, 2)
        ahead.start([(0, 0)])
        with self.assertRaises(OSError):
            ahead.take((0, 0), {"a": Buffer()})
        ahead.stop()

        ahead = fl.ReadAhead(lambda t, b: time.sleep(0.05) or read(t, b), lambda: {"a": Buffer()}, 2)
        ahead.start([(0, 0)])
        ahead.take((0, 0), {"a": Buffer()})
        seen = []

        def waiting():
            try:
                ahead.take((0, 1), {"a": Buffer()})
            except RuntimeError as exc:
                seen.append(str(exc))

        t = threading.Thread(target=waiting)
        t.start()
        ahead.stop()
        t.join(2)
        self.assertEqual(seen, ["stopped"])


class Install(unittest.TestCase):
    def test_only_marked_models_use_it_and_it_is_undone(self):
        used = []
        pipeline = types.ModuleType("fakepack.backend.pipeline")
        pipeline.StreamingMagi2Wrapper = "own"

        def sample(bundle, fail=False):
            used.append(pipeline.StreamingMagi2Wrapper)
            if fail:
                raise ValueError
            return 7

        pipeline.sample_latents = sample
        sys.modules.update({"fakepack.backend.pipeline": pipeline,
                            "fakepack.backend.w4a8_ops": types.ModuleType("fakepack.backend.w4a8_ops")})
        keep, fl.make_wrapper = fl.make_wrapper, lambda ops, gb: f"fast {gb}"
        try:
            fl.install("fakepack")
            fl.install("fakepack")
            self.assertEqual(pipeline.sample_latents({}), 7)
            pipeline.sample_latents({fl.KEY: 3.0})
            with self.assertRaises(ValueError):
                pipeline.sample_latents({fl.KEY: 2.0}, fail=True)
            pipeline.sample_latents({})
        finally:
            fl.make_wrapper = keep
        self.assertEqual(used, ["own", "fast 3.0", "fast 2.0", "own"])


if __name__ == "__main__":
    unittest.main()
