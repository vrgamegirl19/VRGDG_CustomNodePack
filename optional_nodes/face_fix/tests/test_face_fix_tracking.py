import importlib.util
from pathlib import Path
import unittest

import numpy as np


path = Path(__file__).resolve().parents[1] / "VRGDG_StandaloneFaceFixNodes.py"
spec = importlib.util.spec_from_file_location("face_fix", path)
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)


class TrackingTests(unittest.TestCase):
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
