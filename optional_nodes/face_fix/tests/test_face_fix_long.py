"""Checks for the VHS batch boundary, audio clock and both Long graphs."""
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "workflows"


def load_nodes():
    # Load just the two modules under test without initializing ComfyUI.
    package = ModuleType("face_fix_pr_tests")
    package.__path__ = [str(ROOT)]
    with patch.dict(sys.modules, {package.__name__: package}):
        return importlib.import_module(".VRGDG_FaceFixLongNodes", package.__name__)


stream = load_nodes()

try:
    import torch
except ImportError:
    torch = None


class LongGraphTests(unittest.TestCase):
    def test_standalone_workflows(self):
        for variant in ("Easy", "Long"):
            with self.subTest(variant=variant):
                name = "VRGDG_FaceFix_H3_" + variant
                canvas = json.loads((FOLDER / (name + ".json")).read_text(encoding="utf8"))
                api = json.loads((FOLDER / (name + "_API.json")).read_text(encoding="utf8"))
                sub, = canvas["definitions"]["subgraphs"]
                types = {str(n["id"]): n["type"] for n in canvas["nodes"] + sub["nodes"]
                         if n["type"] not in ("MarkdownNote", sub["id"])}
                if variant == "Easy":
                    types["5309"] = "VHS_LoadVideoPath"
                self.assertEqual(types, {k: n["class_type"] for k, n in api.items()})
                self.assertEqual(types["5359"], "VRGDGFaceFixOptionalLora")
                self.assertEqual(api["5359"]["inputs"], {
                    "model": ["5402", 0], "use_custom_loras": False,
                    "lora_1": "[none]", "first_pass_strength_1": 1})
                for node in api.values():
                    for value in node["inputs"].values():
                        if isinstance(value, list):
                            self.assertIn(value[0], api)

    def test_canvas_and_api(self):
        def read(suffix):
            path = FOLDER / f"VRGDG_FaceFix_H3_Long{suffix}.json"
            return json.loads(path.read_text(encoding="utf8"))

        canvas, graph = read(""), read("_API")
        nodes = {n["id"]: n for n in canvas["nodes"]}
        self.assertEqual(sum(n["class_type"] == "VHS_VideoCombine" for n in graph.values()), 1)
        self.assertEqual(graph["5312"]["inputs"]["frames_per_batch"], 128)
        self.assertEqual(graph["5412"]["inputs"]["frame_load_cap"], 0)
        self.assertEqual(graph["5412"]["inputs"]["video"], ["5309", 0])
        for key in ("5331", "5412"):
            self.assertEqual(graph[key]["inputs"]["meta_batch"], ["5312", 0])
        self.assertEqual(graph["5331"]["inputs"]["images"], ["5413", 0])
        self.assertEqual(graph["5331"]["inputs"]["audio"], ["5412", 7])
        self.assertEqual(graph["5404"]["inputs"]["audio"], ["5412", 5])
        self.assertEqual(graph["4880"]["inputs"]["optional_cond_images"], ["5401", 0])
        self.assertEqual(graph["5330"]["inputs"]["ltx_face_frames"], ["5289", 0])
        self.assertEqual(graph["5330"]["inputs"]["blend"], "Wide face + smoothing")
        for key, src, slot, dest, port, typ in canvas["links"]:
            output, target = nodes[src]["outputs"][slot], nodes[dest]["inputs"][port]
            self.assertIn(key, output["links"])
            self.assertEqual(typ, output["type"])
            self.assertEqual(typ, target["type"])
            self.assertEqual(key, target["link"])
            if src != 5343 and dest != 5343:
                self.assertEqual(graph[str(dest)]["inputs"][target["name"]], [str(src), slot])


@unittest.skipUnless(torch is not None, "Requires ComfyUI torch")
class LongFrameTests(unittest.TestCase):
    def test_exact_ownership_and_audio(self):
        fps, rate = 30000 / 1001, 8000
        emit = stream.VRGDGFaceFixLongEmit()
        for stride, length in [(32, 1), (64, 64), (64, 65), (128, 256), (128, 257), (128, 4320)]:
            with self.subTest(length=length):
                manager = SimpleNamespace(frames_per_batch=stride)
                source = torch.arange(length).reshape(-1, 1, 1, 1)
                wave = torch.arange(round(length * rate / fps)).reshape(1, 1, -1)
                output = []
                for i, images in enumerate(source.split(stride)):
                    manager.has_closed_inputs = (i + 1) * stride >= length
                    audio = {"waveform": wave, "sample_rate": rate} if i == 0 else None
                    window, segment, track = stream._window(images, fps, manager, i, audio)
                    start = max(0, i * stride - 32)
                    stop = min(length, (i + 1) * stride)
                    self.assertEqual(segment["waveform"].flatten()[0].item(), round(start * rate / fps))
                    self.assertEqual(segment["waveform"].flatten()[-1].item(), round(stop * rate / fps) - 1)
                    self.assertEqual(track is not None, manager.has_closed_inputs)
                    window["active"] = bool(i % 2)
                    self.assertEqual(emit.check_lazy_status(window), ["repaired"] if i % 2 else [])
                    output.append(emit.emit(window, window["source"].clone() if i % 2 else None)[0])
                self.assertTrue(torch.equal(source, torch.cat(output)))
                self.assertIsNone(manager._vrgdg_face_fix)

    def test_empty_sections_and_tracking_errors(self):
        manager = SimpleNamespace(frames_per_batch=64, has_closed_inputs=False, unique_id=None, inputs={}, outputs={})
        source = torch.zeros((12, 2, 2, 3))
        class Tracker:
            message = "No face was detected in the video."

            def prepare(self, *args, **kwargs):
                raise ValueError(self.message)

        class Loader:
            def load_video(self, **kwargs):
                manager.has_closed_inputs = True
                return source, len(source), None, {"loaded_fps": 24}

        registry = {"VRGDGFaceFixPrepareShotAware": Tracker, "VHS_LoadVideoPath": Loader}
        video = SimpleNamespace(get_stream_source=lambda: "test.mp4")
        with patch.dict(sys.modules, nodes=SimpleNamespace(NODE_CLASS_MAPPINGS=registry)):
            def run():
                return stream.VRGDGFaceFixLongWindow().prepare(
                    video, manager, stream.DISTANCES[0], 0,
                    {"1": {"inputs": {}}, "2": {"inputs": {"meta_batch": ["1", 0]}}}, "2")
            result = run()
            self.assertEqual(manager.unique_id, "1")
            self.assertFalse(result[0]["active"])
            self.assertIsNone(result[5])
            self.assertIsNone(result[7])
            Tracker.message = "Broken detector"
            manager.has_closed_inputs = False
            with self.assertRaisesRegex(ValueError, "Broken detector"):
                run()

    def test_reject_discontinuous_batches(self):
        manager = SimpleNamespace(frames_per_batch=64, has_closed_inputs=False)
        images = torch.zeros((64, 1, 1, 3))
        stream._window(images, 24, manager, 0, None)
        with self.assertRaisesRegex(RuntimeError, "out of order"):
            stream._window(images, 24, manager, 2, None)


if __name__ == "__main__":
    unittest.main()
