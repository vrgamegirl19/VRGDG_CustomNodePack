"""Offline tests for the read-only Face Fix setup check."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("check_setup", Path(__file__).resolve().parents[1] / "check_setup.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class SetupTests(unittest.TestCase):
    def test_both_canvases_api_and_internal_dependencies(self):
        required = setup.requirements()
        self.assertIn("VRGDGFaceFixOptionalLora", required)
        self.assertIn("VRGDGFaceFixLongEmit", required)
        self.assertIn("VHS_LoadVideo", required)
        self.assertIn("VHS_LoadVideoPath", required)
        self.assertIn("LTXVLoopingSampler", required)
        self.assertIn("MiniMaxH3ImageConditioning", required)
        self.assertNotIn("MarkdownNote", required)
        self.assertIn("closeup_ramp_frames", required["VRGDGFaceFixAudio"])
        self.assertIn("extra_fade_frames", required["VRGDGFaceFixCompositeMode"])

    def test_missing_lora_and_old_audio_schema(self):
        needed = {"VRGDGFaceFixOptionalLora": set(), "VRGDGFaceFixAudio": {"mode", "closeup_hold_frames"}}
        info = {"VRGDGFaceFixAudio": {"input": {"required": {"mode": []}}}}
        self.assertEqual(setup.check(needed, info.get), [
            "VRGDGFaceFixAudio is missing inputs closeup_hold_frames",
            "Missing node VRGDGFaceFixOptionalLora",
        ])
        info["VRGDGFaceFixOptionalLora"] = {"input": {}}
        info["VRGDGFaceFixAudio"]["input"]["optional"] = {"closeup_hold_frames": []}
        self.assertEqual(setup.check(needed, info.get), [])
