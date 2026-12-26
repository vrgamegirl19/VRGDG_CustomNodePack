import importlib.util
from pathlib import Path
import unittest

import numpy as np


path = Path(__file__).resolve().parents[1] / "VRGDG_StandaloneFaceFixNodes.py"
spec = importlib.util.spec_from_file_location("face_fix", path)
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)


class TrackingTests(unittest.TestCase):
    def test_frame_edges_use_face_not_padded_crop(self):
        for x, y in [(0, 40), (40, 1), (219, 40), (40, 141), (50, -2)]:
            self.assertEqual(ff._edge_weight((x, y, 100, 100), 320, 240), 0)
        self.assertAlmostEqual(ff._edge_weight((50, 14, 80, 100), 320, 240), .5)
        self.assertEqual(ff._edge_weight((50, 21, 80, 100), 320, 240), 1)
        self.assertEqual(ff._edge_weight(None, 320, 240), 0)

    def test_scale_cut_requires_visual_change_and_both_dimensions(self):
        far, near = (10, 20, 50, 60), (9, 5, 150, 180)
        self.assertTrue(ff._scale_cut(far, near, .195, .21))
        self.assertTrue(ff._scale_cut(near, far, .183, .21))
        self.assertFalse(ff._scale_cut(far, near, .05, .21))
        self.assertFalse(ff._scale_cut(far, (8, 5, 75, 50), .19, .21))
        self.assertFalse(ff._scale_cut(None, near, .195, .21))

    def weight_track(self, count):
        return [dict(self.entry(20), hard_cut=False, tracking_strength=1.,
                     edge_weight=1., distance_strength=1.) for _ in range(count)]

    def test_clipped_face_uses_source_and_tapers_both_ways(self):
        entries = self.weight_track(15)
        entries[7]["edge_weight"] = 0.
        ff._stabilize_repair_weights(entries)
        self.assertFalse(entries[7]["verified"])
        self.assertEqual(entries[7]["tracking_strength"], 0.)
        for i, entry in enumerate(entries):
            self.assertAlmostEqual(entry["strength"], min(1., abs(7 - i) / 6))

    def test_cut_excludes_both_boundary_frames(self):
        entries = self.weight_track(16)
        entries[8]["hard_cut"] = True
        for entry in entries[8:]:
            entry["shot_id"] = 1
        ff._stabilize_repair_weights(entries)
        self.assertEqual([e["strength"] for e in entries[7:9]], [0., 0.])
        self.assertAlmostEqual(entries[1]["strength"], 1.)
        self.assertAlmostEqual(entries[14]["strength"], 1.)

    def test_distance_pulse_smoothed_without_reviving_skips(self):
        entries = self.weight_track(7)
        entries[2].update(distance_strength=.1, strength=.1)
        entries[5].update(unconfirmed=True, strength=0.)
        entries[6].update(distance_strength=0., strength=0.)
        ff._stabilize_repair_weights(entries)
        self.assertAlmostEqual(entries[2]["strength"], .7)
        self.assertEqual([e["strength"] for e in entries[5:]], [0., 0.])

    def test_crop_boundary_never_beats_complete_face(self):
        class Detector:
            def __init__(self):
                self.locations = iter([(570, 180, 45, 70, .88), None, None,
                                       (570, 0, 45, 38, .95), None])

            def setInputSize(self, size):
                pass

            def detect(self, image):
                box = next(self.locations)
                return None, [box] if box else None

        boxes = ff._detect({"kind": "yunet", "net": Detector()},
                           np.zeros((704, 1280, 3), np.uint8), .4, 12)
        self.assertEqual(boxes, [(570, 180, 45, 70, .88)])

    @staticmethod
    def entry(x, size=100, shot=0, verified=True, fresh=True):
        return dict(box=(x, 0, x + size, size), shot_id=shot,
                    verified=verified, fresh=fresh, strength=1.0)

    def test_missing_frame_interpolates_and_cuts_reset_verification(self):
        entries = [self.entry(20), self.entry(20, fresh=False, verified=False),
                   self.entry(40), self.entry(60, shot=1, verified=False)]
        ff._stabilize_tracks(entries, 500, 500)
        self.assertEqual(entries[1]["box"], (30, 0, 130, 100))
        self.assertEqual(entries[1]["strength"], 1.0)
        self.assertEqual(entries[3]["strength"], 0.0)
        self.assertEqual(entries[2]["box"][0], 40)

    def test_outlier_does_not_pump_crop_scale(self):
        entries = [self.entry(100, s) for s in (100, 100, 100, 74, 100, 100, 100)]
        ff._stabilize_tracks(entries, 500, 500)
        self.assertGreaterEqual(min(e["box"][2] - e["box"][0] for e in entries), 98)

    def test_gap_and_large_jump_do_not_carry_confirmation(self):
        entries = [self.entry(20), self.entry(200, verified=False),
                   dict(box=None, shot_id=0), self.entry(210, verified=False)]
        ff._stabilize_tracks(entries, 500, 500)
        self.assertEqual([entries[i]["strength"] for i in (0, 1, 3)], [1.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
