"""CPU checks for the H3 face pass and the two 2 pass + face fix workflows. No model files are needed."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

PACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACK))
import h3_face_pass_core as core

PROMPT = """subject_definitions:
<Picture 1> is the character sheet of the man, about 40, grey beard.

detailed_description:
[Shot 1] 00:00.000. A wide shot. He sings in the song from 0.2 s to 1.0 s, <d>[English, singing] one</d>.

[Shot 2] At 00:02.000, HARD CUT to him in profile. He says from 2.2 s to 3.0 s, <d>[English] two</d>.

overall_soundscape:
A drum.
"""


class Net:
    """Everything in the middle of the picture is the person."""

    def get_inputs(self):
        return [type("Input", (), {"name": "x"})]

    def run(self, _, feed):
        mask = np.zeros((1, 1, 320, 320), np.float32)
        mask[..., 60:260, 90:230] = 1
        return [mask]


def scene(count=90, cut=46):
    frames = np.full((count, 176, 320, 3), .2, np.float32)
    frames[cut:] = .7
    faces = [[(140 + i * .5, 60, 20, 24, .9)] if i < cut else [] for i in range(count)]
    return frames, faces


class FacePassTests(unittest.TestCase):
    def test_prompt_is_read_in_both_time_formats(self):
        shots, cues = core.parse_prompt(PROMPT)
        self.assertEqual([shot["start"] for shot in shots], [0, 2])
        self.assertEqual([(a, b, how) for a, b, _, how in cues], [(.2, 1, "sing"), (2.2, 3, "speak")])
        self.assertNotIn("soundscape", shots[1]["text"])

    def test_plan_finds_the_real_cut_and_only_fixes_shots_with_a_face(self):
        frames, faces = scene()
        plan = core.make_plan(frames, PROMPT, faces, size=64)
        self.assertEqual([(s["a"], s["z"], s["face"]) for s in plan["shots"]], [(0, 46, True), (46, 90, False)])
        x, y, side = plan["boxes"][20]
        self.assertTrue(x < 150 and x + side > 170 and side >= 144)
        self.assertIn("keeps the normal pass 2", core.shot_list(plan))

    def test_repair_waits_until_the_face_arrives(self):
        self.assertEqual(core.steady_start([None] * 27 + [(0, 0, 9, 9, .9)] * 30), 27)
        self.assertEqual(core.steady_start([None] * 5 + [(0, 0, 9, 9, .9)] * 30), 0)
        self.assertEqual(core.steady_start([(0, 0, 9, 9, .55)] * 40), 0)

    def test_cut_without_shot_times(self):
        frames, faces = scene()
        self.assertEqual([s["a"] for s in core.make_plan(frames, "a man sings", faces)["shots"]], [0, 46])

    def test_close_up_prompt(self):
        frames, faces = scene()
        faces[46:] = [[(100, 60, 20, 24, .9)]] * 44
        plan = core.make_plan(frames, PROMPT, faces)
        text = core.face_prompt(plan, PROMPT, "man")
        for part in ("about 40, grey beard", "His face matches <Picture 2>", "He sings with passion", "[Shot 2] 00:01.917.",
                     "in profile", "He speaks from 2.2 s", "A drum."):
            self.assertIn(part, text)
        text = core.face_prompt(plan, PROMPT, "man", pictures=1, lyric_times=False)
        self.assertNotIn("<Picture 2>", text)
        self.assertNotIn("<d>", text)
        self.assertNotIn("00:0", text)

    def test_paste_changes_only_the_person_in_fixed_shots(self):
        frames, faces = scene()
        plan = core.make_plan(frames, PROMPT, faces, size=64)
        squares = core.cut_squares(plan, frames, np.empty((90, 64, 64, 3), np.float32))
        squares[:, 20:40, 20:40] += .2
        out = frames.copy()
        sheet = core.paste_faces(plan, frames, squares, Net(), out)
        self.assertGreater(np.abs(out[:46] - frames[:46]).max(), .1)
        self.assertTrue(np.array_equal(out[46:], frames[46:]))
        self.assertTrue(np.array_equal(out[:, :, :60], frames[:, :, :60]))
        self.assertEqual(sheet.shape[2], 3)
        out = frames.copy()
        self.assertIsNone(core.paste_faces(plan, frames, squares, Net(), out, skip={1}))
        self.assertTrue(np.array_equal(out, frames))
        with self.assertRaises(ValueError):
            core.paste_faces(plan, frames, squares[:80], Net(), out)


class WorkflowTests(unittest.TestCase):
    def load(self, name):
        folder = PACK / "workflows"
        return (json.loads((folder / f"VRGDG_H3_2Pass_FaceFix_{name}.json").read_text(encoding="utf-8")),
                json.loads((folder / f"VRGDG_H3_2Pass_FaceFix_{name}_API.json").read_text(encoding="utf-8")))

    def test_settings(self):
        for name, steps, sampler, refine, strength, window, face_window in (
                ("LowVRAM", 4, "lcm", 2, .2, 5, 5), ("HQ", 20, "res_multistep", 4, .3, 8, 16)):
            _, api = self.load(name)
            get = {key: node["inputs"] for key, node in api.items()}
            self.assertEqual((get["64"]["steps"], get["63"]["sampler_name"]), (steps, sampler))
            self.assertEqual((get["73"]["steps"], get["73"]["denoise"]), (refine, strength))
            self.assertEqual((get["86"]["steps"], get["86"]["denoise"]), (4, .3))
            self.assertEqual((get["74"]["chunk_seconds"], get["87"]["chunk_seconds"], get["87"]["scale"]), (window, face_window, 1))
            saved = [node["inputs"]["filename_prefix"] for node in api.values() if node["class_type"] == "VHS_VideoCombine"]
            self.assertEqual(sorted(text.rsplit("_", 1)[1] for text in saved), ["FIX", "NORMAL"])
            kinds = {node["class_type"] for node in api.values()}
            self.assertFalse([kind for kind in kinds if any(word in kind for word in ("SelfRefine", "OPSD", "BlockSparse"))])

    def test_canvas_links_and_no_private_paths(self):
        for name in ("LowVRAM", "HQ"):
            canvas, api = self.load(name)
            nodes = {node["id"]: node for node in canvas["nodes"]}
            for link, source, output, target, slot, _ in canvas["links"]:
                self.assertIn(link, nodes[source]["outputs"][output]["links"])
                self.assertEqual(nodes[target]["inputs"][slot]["link"], link)
            text = json.dumps([canvas, api])
            self.assertNotIn("Users", text)
            self.assertNotIn(":\\\\", text)


if __name__ == "__main__":
    unittest.main()
