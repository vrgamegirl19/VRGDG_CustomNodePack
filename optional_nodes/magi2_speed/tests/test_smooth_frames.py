import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smooth_frames import find_cuts, pick_frames  # noqa: E402


def moving(n, seed, speed=1):
    torch.manual_seed(seed)
    base = torch.nn.functional.interpolate(torch.rand(1, 3, 6, 10), size=(72, 128), mode="bicubic").clamp(0, 1)
    return torch.stack([torch.roll(base[0], i * speed, dims=2) for i in range(n)]).movedim(1, -1)


def blend(frames, m=8):
    out = [a * (1 - j / m) + b * (j / m) for a, b in zip(frames[:-1], frames[1:]) for j in range(m)]
    return torch.stack([*out, frames[-1]])


class SmoothFrames(unittest.TestCase):
    def test_finds_only_the_cut(self):
        clip = torch.cat([moving(38, 1), moving(37, 2)])
        self.assertEqual(find_cuts(clip), [37])

    def test_steady_and_fast_motion_are_not_cuts(self):
        self.assertEqual(find_cuts(moving(40, 3)), [])
        self.assertEqual(find_cuts(moving(40, 3, speed=25)), [])

    def test_no_mixed_frame_at_the_cut_and_right_length(self):
        a, b = torch.zeros(10, 4, 4, 3), torch.ones(10, 4, 4, 3)
        clip = torch.cat([a, b])
        out = pick_frames(clip, blend(clip), 12.5, 24, 45, [9])
        self.assertEqual(out.shape[0], 45)
        self.assertEqual(set(out.unique().tolist()), {0.0, 1.0})
        mixed = pick_frames(clip, blend(clip), 12.5, 24, 45, [])
        self.assertGreater(len(mixed.unique()), 2)

    def test_timing_and_held_end(self):
        clip = torch.arange(75.0).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)
        out = pick_frames(clip, blend(clip), 12.5, 24, 158, [])[:, 0, 0, 0]
        self.assertAlmostEqual(float(out[24]), 12.5, delta=0.07)
        self.assertTrue(bool((out[-10:] == 74).all()))

    def test_wrong_pair_is_refused(self):
        with self.assertRaises(ValueError):
            pick_frames(torch.zeros(10, 2, 2, 3), torch.zeros(70, 2, 2, 3), 12.5, 24, 20, [])


if __name__ == "__main__":
    unittest.main()
