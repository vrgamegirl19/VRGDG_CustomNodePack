"""Standalone graph and branch tests. No server, GPU or browser needed."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "workflows"
SPEC = importlib.util.spec_from_file_location("face_fix_h3", ROOT / "VRGDG_FaceFixH3Nodes.py")
fix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fix)


class FaceFixH3Tests(unittest.TestCase):
    def test_h3_default_size(self):
        node = fix.VRGDGFaceFixH3Settings()
        size = node.INPUT_TYPES()["required"]["size"][1]
        self.assertEqual(size["default"], 2048)
        self.assertEqual(size["max"], 4096)
        self.assertEqual(node.settings()[0]["size"], 2048)
        self.assertEqual(node.settings(size=4096)[0]["size"], 4096)
        for variant in ("H3_Easy", "H3_Long"):
            with self.subTest(variant=variant):
                name = "VRGDG_FaceFix_" + variant
                canvas = json.loads((FOLDER / (name + ".json")).read_text(encoding="utf8"))
                api = json.loads((FOLDER / (name + "_API.json")).read_text(encoding="utf8"))
                settings, = [n for n in canvas["nodes"] if n["type"] == "VRGDGFaceFixH3Settings"]
                # ComfyUI inserts a control_after_generate widget after the seed.
                values = api[str(settings["id"])]["inputs"]
                self.assertEqual(settings["widgets_values"], [
                    values["prompt"], values["seed"], "fixed", 2048, values["frame_prompts"]])
                self.assertEqual(api[str(settings["id"])]["inputs"]["size"], 2048)

    def test_workflow_links_and_nodes(self):
        ui = json.loads((FOLDER / "VRGDG_FaceFix_H3_Easy.json").read_text(encoding="utf8"))
        sub, = ui["definitions"]["subgraphs"]
        standalone = (ROOT / "VRGDG_StandaloneFaceFixNodes.py").read_text(encoding="utf8")
        for node in ui["nodes"] + sub["nodes"]:
            if node["type"].startswith("VRGDG"):
                self.assertTrue(node["type"] in fix.NODE_CLASS_MAPPINGS or f'"{node["type"]}":' in standalone, node["type"])
        nodes = {n["id"]: n for n in ui["nodes"]}
        for key, src, slot, dest, port, kind in ui["links"]:
            self.assertIn(key, nodes[src]["outputs"][slot]["links"])
            self.assertEqual(nodes[src]["outputs"][slot]["type"], kind)
            self.assertEqual(nodes[dest]["inputs"][port]["link"], key)
        inner = {n["id"]: n for n in sub["nodes"]}
        for link in sub["links"]:
            if link["origin_id"] in inner:
                self.assertIn(link["id"], inner[link["origin_id"]]["outputs"][link["origin_slot"]]["links"])
            if link["target_id"] in inner:
                self.assertEqual(inner[link["target_id"]]["inputs"][link["target_slot"]]["link"], link["id"])

    def test_optional_lora_is_off_by_default(self):
        node, nodes = fix.VRGDGFaceFixOptionalLora(), Mock()
        nodes.LoraLoaderModelOnly.return_value.load_lora_model_only.return_value = ("patched",)
        with patch.dict(sys.modules, {"nodes": nodes}):
            self.assertEqual(node.apply("model", False, "a.safetensors", 1.0), ("model",))
            self.assertEqual(node.apply("model", True, fix.NO_LORA, 1.0), ("model",))
            self.assertEqual(node.apply("model", True, "a.safetensors", .5), ("patched",))

    def test_sampler_registers_without_ltxvideo(self):
        with patch.dict(sys.modules, {"nodes": SimpleNamespace(NODE_CLASS_MAPPINGS={})}):
            self.assertIn("audio_plan", fix.VRGDGFaceFixSampler.INPUT_TYPES()["optional"])
            with self.assertRaisesRegex(RuntimeError, "ComfyUI-LTXVideo"):
                fix.VRGDGFaceFixSampler().sample(model="model")


    def test_audio_timing_for_arbitrary_source_lengths(self):
        for count in [*range(1, 130), 328, 719, 720, 721, 1440, 3601]:
            offset = (-(count - 1)) % 8 + 8
            padded = count + offset
            positions = list(range(0, padded, 16))
            windows = list(fix._audio_windows(padded, 56, 24, positions))
            self.assertEqual([start * 8 + pos for start, _, guides in windows
                              for _, pos in guides], positions)
            # Three overlapping latent slots in every window after the first.
            length = sum(end - start for start, end, _ in windows) - 3 * (len(windows) - 1)
            self.assertEqual((length - 1) * 8 + 1 - offset, count)

    def test_smoothing_reduces_position_jitter_and_respects_shot_boundaries(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Requires NumPy in the ComfyUI runtime")
        entries = [dict(box=[i * 3, 0, i * 3 + 100, 100], shot_id=0) for i in range(5)]
        points = np.full((106, 2), .5)
        geometry = [(points, points, np.zeros(2)) for _ in entries]
        # Constant speed is preserved, including across a moving crop.
        delta, *_ = fix._smooth_face_geometry(entries, geometry, 2)
        np.testing.assert_allclose(delta, [0, 0], atol=1e-7)
        geometry[2] = (points, points, np.array([.02, 0]))
        delta, *_ = fix._smooth_face_geometry(entries, geometry, 2)
        np.testing.assert_allclose(delta, [.0075, 0], atol=1e-7)
        entries[3]["hard_cut"] = True
        np.testing.assert_allclose(fix._smooth_face_geometry(entries, geometry, 2)[0], [.02, 0])
        entries[3]["hard_cut"] = False
        geometry[1] = None
        np.testing.assert_allclose(fix._smooth_face_geometry(entries, geometry, 2)[0], [.02, 0])

    def test_wide_blend_toggle_does_not_mix_frames_or_change_guide_order(self):
        try:
            import numpy as np
            import cv2
            import torch
        except ImportError:
            self.skipTest("Requires the ComfyUI runtime")
        pts = np.full((106, 2), .5, dtype=np.float32)
        pts[:4] = [[.5, .75], [.3, .5], [.7, .5], [.5, .3]]
        frames = torch.zeros((6, 64, 64, 3))
        frames[3, :, :, 1] = 1
        ctx = dict(original_frames=torch.zeros_like(frames[1:]), ltx_frame_offset=1,
                   entries=[dict(box=[0, 0, 64, 64], strength=1, shot_id=0) for _ in range(5)])
        node = fix.VRGDGFaceFixCompositeMode()
        with patch.object(fix, "_landmarks", return_value=pts):
            for mode in ("Wide face", "Wide face + smoothing", "Wide face"):
                result, masks, count, raw = node.composite(frames, ctx, mode, 6, .65, 36)
                self.assertTrue(torch.equal(raw, frames[1:]))
                self.assertEqual(count, 5)
                self.assertTrue(torch.equal(result[:, 32, 32], frames[1:, 32, 32]))
                self.assertEqual(masks[2, 32, 32], 1)
                self.assertEqual(masks[2, 0, 0], 0)

    def test_face_masks_follow_distance_strength_in_both_directions(self):
        try:
            import cv2
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("Requires the ComfyUI runtime")
        points = np.full((106, 2), .5, dtype=np.float32)
        points[:4] = [[.5, .75], [.3, .5], [.7, .5], [.5, .3]]
        # Full repair, approach the cutoff, leave range, then move back.
        strengths = [1., .30, .20, .11, 0., 0., .11, .20, .30, 1.]
        frames = torch.ones((len(strengths), 64, 64, 3))
        source = torch.full_like(frames, .25)
        ctx = dict(original_frames=source, entries=[
            dict(box=[0, 0, 64, 64], strength=s, shot_id=0) for s in strengths])
        node = fix.VRGDGFaceFixCompositeMode()
        with patch.object(fix, "_landmarks", return_value=points):
            for mode in ("Face only", "Wide face", "Wide face + smoothing"):
                with self.subTest(mode=mode):
                    result, masks, count, _ = node.composite(frames, ctx, mode, 6, .65, 36)
                    expected = torch.tensor(strengths)
                    torch.testing.assert_close(masks[:, 32, 32], expected)
                    torch.testing.assert_close(masks, masks[0] * expected[:, None, None])
                    torch.testing.assert_close(result, source + .75 * masks[..., None])
                    self.assertTrue(torch.equal(result[4:6], source[4:6]))
                    self.assertEqual(count, 8)

    def test_extended_exit_keeps_current_motion_and_reaches_original_on_target(self):
        try:
            import cv2
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("Requires the ComfyUI runtime")
        # Source indices 180..197. Frame 182 is the first close-up.
        weights = [.20, .11] + [0.] * 16
        entries = [dict(box=[0, 0, 64, 64], verified=True, shot_id=1, tracking_strength=1.,
                        strength=s, distance_strength=s) for s in weights]
        frames = torch.arange(1, 20, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 64, 64, 3) / 20
        ctx = dict(entries=entries, original_frames=torch.zeros_like(frames[1:]), ltx_frame_offset=1)
        points = np.full((106, 2), .5, dtype=np.float32)
        points[:4] = [[.5, .75], [.3, .5], [.7, .5], [.5, .3]]
        with patch.object(fix, "_landmarks", return_value=points):
            result, masks, count, raw = fix.VRGDGFaceFixCompositeMode().composite(
                frames, ctx, "Wide face + smoothing", 6, .65, 36, extra_fade_frames=14)
        expected = (16 - torch.arange(18)).clamp(min=0) * (.20 / 16)
        torch.testing.assert_close(masks[:, 32, 32], expected)
        torch.testing.assert_close(result[:, 32, 32, 0], expected * frames[1:, 32, 32, 0])
        self.assertTrue(torch.equal(raw, frames[1:]))
        self.assertTrue(torch.equal(result[16:], ctx["original_frames"][16:]))
        self.assertEqual(count, 16)
        self.assertEqual([e["strength"] for e in entries], weights)

    def test_optional_fade_only_extends_continuous_verified_exits(self):
        entries = [dict(box=[0, 0, 64, 64], verified=True, shot_id=1, tracking_strength=1.,
                        strength=s, distance_strength=s) for s in [1., .25, 0., 0., 0., 0.]]
        self.assertIs(fix._extend_distance_fades(entries, 0), entries)
        self.assertEqual(fix._extend_distance_fades(entries[2:], 2), entries[2:])
        for change in (dict(box=None), dict(verified=False), dict(unconfirmed=True),
                       dict(hard_cut=True), dict(shot_id=2), dict(tracking_strength=0),
                       dict(distance_strength=.5, strength=.5)):
            with self.subTest(change=change):
                interrupted = entries[:3] + [dict(entries[3], **change)] + entries[4:]
                self.assertEqual(fix._extend_distance_fades(interrupted, 3), interrupted)
        entries[2]["tracking_strength"] = .5
        self.assertAlmostEqual(fix._extend_distance_fades(entries, 3)[2]["strength"], .3)

    def test_face_only_mask(self):
        try:
            import numpy as np
            import cv2
        except ImportError:
            self.skipTest("Requires NumPy and OpenCV in the ComfyUI runtime")
        points = np.full((106, 2), 0.5, dtype=np.float32)
        points[:4] = [[.5, .8], [.3, .5], [.7, .5], [.5, .35]]
        alpha = fix._face_alpha(points, 200, 200, 18)
        self.assertEqual(alpha[100, 100], 1)
        self.assertEqual(alpha[100, 20], 0)
        self.assertTrue(0 < alpha[100, 50] < 1)
        self.assertIsNone(fix._face_alpha(points * 0, 200, 200, 18))

    def test_face_alignment_tracks_head_and_covers_original_chin(self):
        try:
            import numpy as np
            import cv2
        except ImportError:
            self.skipTest("Requires NumPy and OpenCV in the ComfyUI runtime")
        rendered = np.full((106, 2), 0.5, dtype=np.float32)
        rendered[:4] = [[.45, .68], [.27, .48], [.7, .48], [.48, .31]]
        original = rendered + [.02, .09]
        original[0] = [.5, .84]
        original[52:72, 1] += .07
        shift = fix._face_shift(rendered, original)
        np.testing.assert_allclose(shift, [.02, .09], atol=1e-6)
        mask = fix._face_alpha(rendered + shift, 100, 100, 18, original, shift)
        self.assertEqual(mask[84, 50], 1)
        self.assertEqual(mask[50, 50], 1)
        self.assertEqual(mask[4, 50], 0)
        self.assertEqual(mask[99, 50], 0)
        self.assertIsNone(fix._face_shift(rendered, original + .3))

    def test_audio_policy_and_original_sampler(self):
        node = fix.VRGDGFaceFixAudio()
        self.assertEqual(node.prepare({}, ("2.3", ()), fix.AUDIO_AUTO), ({},))
        self.assertEqual(node.prepare({}, ("2.5", ()), fix.AUDIO_OFF), ({},))
        with self.assertRaisesRegex(ValueError, "requires LTX 2.5"):
            node.prepare({}, ("2.3", ()), fix.AUDIO_ON)
        with self.assertRaisesRegex(ValueError, "could not read"):
            node.prepare({}, ("2.5", ()), fix.AUDIO_ON)
        with patch.object(fix, "_call_node", return_value=("out",)) as call:
            self.assertEqual(fix.VRGDGFaceFixSampler().sample(audio_plan={}, model="model"), ("out",))
            call.assert_called_once_with("LTXVLoopingSampler", model="model")

    def test_fixed_audio_for_each_window_preserves_all_guides(self):
        positions = [0, 24, 40, 56, 72, 88, 104, 120, 168, 184, 232, 248, 264, 280, 296, 312, 328, 336]
        windows = list(fix._audio_windows(337, 56, 24, positions))
        self.assertEqual([start * 8 + local for start, _, anchors in windows
                          for _, local in anchors], positions)
        calls = []
        def emit(name, **fields):
            calls.append((name, fields))
            return tuple((name, i) for i in range(3 if name in ("LTXVAddGuide", "LTXVAddLatentGuide", "LTXVCropGuides") else 1))
        fix._sample_audio(emit, dict(count=337, fps=24, audio="audio", audio_vae="vae"),
                          model="model", vae="vae", latents="latent", source="crop", images="images",
                          positions=positions, positive="pos", negative="neg", seed=42, cfg=1, sampler="sampler",
                          sigmas="sigmas", temporal_tile_size=56, temporal_overlap=24, guiding_strength=.15,
                          cond_image_strength=.95, temporal_overlap_cond_strength=.5)
        def inputs(name):
            return [fields for key, fields in calls if key == name]
        self.assertEqual(len(inputs("LTXVAddGuide")), len(positions))
        self.assertEqual(inputs("SolidMask")[0]["value"], 0.0)
        for name, field, source in [("SetLatentNoiseMask", "samples", "LTXVAudioVAEEncode"),
                                    ("LTXVConcatAVLatent", "audio_latent", "SetLatentNoiseMask"),
                                    ("SamplerCustomAdvanced", "latent_image", "LTXVConcatAVLatent"),
                                    ("LTXVSeparateAVLatent", "av_latent", "SamplerCustomAdvanced"),
                                    ("LTXVCropGuides", "latent", "LTXVSeparateAVLatent")]:
            self.assertEqual([entry[field] for entry in inputs(name)], [(source, 0)] * len(windows))
        clips = inputs("TrimAudioDuration")
        self.assertEqual(clips[0]["start_index"], 0)
        self.assertEqual(clips[1]["start_index"], 32 / 24)
        self.assertAlmostEqual(clips[-1]["start_index"] + clips[-1]["duration"], 337 / 24)

    def test_exit_ramp_uses_existing_guides_and_padded_source_times(self):
        entries = [dict(verified=True, box=[0, 0, 64, 64], tracking_strength=1.,
                        strength=float(138 <= i < 182), distance_strength=float(138 <= i < 182))
                   for i in range(260)]
        offset = 13
        guides = [offset + i for i in (112, 138, 144, 160, 176)]
        # The initial far face appears after a cut, not a continuous approach.
        entries[138]["hard_cut"] = True
        ramp = fix._closeup_ramp(entries, offset, guides, 32, 14)
        self.assertEqual((min(ramp), max(ramp)), (145 + offset, 195 + offset))
        self.assertEqual([ramp.get(i, 0) for i in guides], [0, 0, 0, .5, 1])
        self.assertEqual([ramp.get(8 * i - 3, 0) for i in range(20, 28)],
                         [0, .25, .5, .75, 1, 1, 1, 0])
        self.assertFalse(fix._closeup_ramp(entries, offset, guides[:1], 32, 14))
        for change in (dict(hard_cut=True), dict(box=None), dict(unconfirmed=True),
                       dict(distance_strength=.4, strength=.4)):
            with self.subTest(change=change):
                interrupted = entries[:186] + [dict(entries[186], **change)] + entries[187:]
                self.assertFalse(fix._closeup_ramp(interrupted, offset, guides, 32, 14))
        entries[170]["hard_cut"] = True
        self.assertEqual(min(fix._closeup_ramp(entries, offset, guides, 32, 14)), offset + 171)

    def test_close_to_far_mirrors_guidance_and_opacity(self):
        weights = [0.] * 27 + [.11, .2, .3, .34, .43, .46] + [.8] * 32
        entries = [dict(box=[0, 0, 64, 64], verified=True, tracking_strength=1.,
                        strength=s, distance_strength=s) for s in weights]
        ramp = fix._closeup_ramp(entries, 8, [40, 56, 72], 32, 14)
        self.assertEqual([ramp.get(i, 0.) for i in [20, 21, 40, 48, 56, 64, 72]],
                         [0., 1., 1., .75, .5, .25, 0.])
        outgoing = fix._closeup_ramp(entries[::-1], 8, [8, 24, 40], 32, 14)
        self.assertEqual(ramp, {80 - k: v for k, v in outgoing.items()})
        adjusted = fix._extend_distance_fades(entries, 14)
        self.assertEqual(adjusted, fix._extend_distance_fades(entries[::-1], 14)[::-1])
        self.assertEqual(adjusted[12]["strength"], 0.)
        self.assertGreater(adjusted[13]["strength"], 0.)
        self.assertEqual([e["strength"] for e in entries], weights)
        for i, change in [(27, dict(hard_cut=True)), (24, dict(verified=False)),
                          (21, dict(box=None)), (15, dict(unconfirmed=True))]:
            with self.subTest(change=change):
                broken = entries[:i] + [dict(entries[i], **change)] + entries[i+1:]
                self.assertFalse(fix._closeup_ramp(broken, 8, [40, 56, 72], 32, 14))
                self.assertEqual(broken, fix._extend_distance_fades(broken, 14))

    def test_both_h3_workflows_enable_mirrored_guidance(self):
        for version in ("Easy", "Long"):
            name = "VRGDG_FaceFix_H3_" + version
            ui = json.loads((FOLDER / (name + ".json")).read_text(encoding="utf8"))
            api = json.loads((FOLDER / (name + "_API.json")).read_text(encoding="utf8"))
            visible = {n["id"]: n for n in ui["nodes"]}
            audio = api["5404"]["inputs"]
            self.assertEqual(visible[5404]["widgets_values"], [fix.AUDIO_AUTO, 32, 14, .6, .15])
            self.assertEqual([audio[k] for k in ("mode", "closeup_ramp_frames", "closeup_hold_frames",
                             "closeup_source_strength", "closeup_guide_strength")], visible[5404]["widgets_values"])
            self.assertEqual(visible[5330]["widgets_values"][-1], audio["closeup_hold_frames"])
            self.assertEqual(api["5330"]["inputs"]["extra_fade_frames"], 14)

    def test_source_ramp_preserves_video_overlap_and_invalid_tokens(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires the ComfyUI runtime")
        base = torch.tensor([1., 1., .5, .5, .7, .7, .7, .7]).view(1, 1, -1, 1, 1)
        mask = base.repeat(1, 1, 1, 2, 1)
        mask[0, 0, -1, 1, 0] = -1
        latent = dict(noise_mask=mask, samples=object())
        updated = fix._ramp_source_mask(latent, 20, [.3, .375, .45, .6], .3)
        self.assertIs(updated["samples"], latent["samples"])
        self.assertEqual(updated["noise_mask"][0, 0, -1, 1, 0], -1.)
        torch.testing.assert_close(updated["noise_mask"][0, 0, :, 0, 0],
                                   torch.tensor([1., 1., .5, .5, .7, .625, .55, .4]))
        torch.testing.assert_close(mask[:, :, :, :1], base)

    def test_preview_skips_models_and_selects_one_anchor(self):
        tracker = {"anchor_indices": [0, 1], "entries": [{"strength": 1}, {"strength": 1}]}
        with patch.dict(sys.modules, {"comfy_execution.graph_utils": SimpleNamespace(ExecutionBlocker=Mock())}):
            with patch.object(fix, "_resolve_models", side_effect=AssertionError):
                source, plan, _ = fix.VRGDGFaceFixPlan().select(["a", "b"], tracker, fix.GPT, "2.5", fix.PREVIEW, 1)
        self.assertEqual(source, ["b"])
        self.assertIsNone(plan["models"])
        switch = fix.VRGDGFaceFixEnhance()
        self.assertEqual(switch.check_lazy_status(plan), [])
        self.assertEqual(switch.check_lazy_status({"enhancer": "Z-Image"}), ["z_image"])

    def test_missing_model_stops_full_run(self):
        folders = SimpleNamespace(get_filename_list=lambda folder: [])
        with patch.dict(sys.modules, {"folder_paths": folders, "nodes": Mock()}):
            with self.assertRaisesRegex(FileNotFoundError, "ltx-2.5-22b-distilled"):
                fix._resolve_models("2.5")

    def test_review_all_excludes_skipped_shot_and_closeups(self):
        class Batch(list):
            def __getitem__(self, index):
                if isinstance(index, list):
                    return Batch(self[i] for i in index)
                return super().__getitem__(index)

        anchors = Batch(["front", "skates", "close", "profile"])
        entries = [{"strength": float(i != 4), "box": [1, 2, 3, 4]} for i in range(7)]
        context = {"anchor_indices": [0, 2, 4, 6], "entries": entries}
        plan = fix.VRGDGFaceFixPlan()
        blocker = Mock()
        with patch.dict(sys.modules, {"comfy_execution.graph_utils": SimpleNamespace(ExecutionBlocker=blocker)}):
            with patch.object(fix, "_resolve_models", side_effect=AssertionError):
                source, review, blocked = plan.select(anchors, context, fix.H3, "2.5", fix.REVIEW, 0, "1-3,5")
                self.assertIs(blocked, blocker.return_value)
                self.assertEqual(source, ["front", "profile"])
                self.assertEqual(review["indices"], [0, 6])
                self.assertIsNone(review["models"])
                with self.assertRaisesRegex(ValueError, "outside the loaded clip"):
                    plan.select(anchors, context, fix.H3, "2.5", fix.REVIEW, 0, "3-7")
            with patch.object(fix, "_resolve_models", return_value={}):
                _, full, filtered = plan.select(anchors, context, fix.H3, "2.5", fix.FULL, 0, "1-3,5")
                self.assertEqual(filtered["anchor_indices"], review["indices"])
                self.assertEqual(full["source"], source)
                for i in [1, 2, 3, 5]:
                    self.assertIsNone(filtered["entries"][i]["box"])
                    self.assertEqual(filtered["entries"][i]["strength"], 0)
                    self.assertIsNotNone(entries[i]["box"])
                    self.assertEqual(entries[i]["strength"], 1)

    def test_h3_settings_are_lazy_and_accept_frame_prompts(self):
        switch = fix.VRGDGFaceFixEnhance()
        plan = {"enhancer": fix.H3}
        self.assertEqual(switch.check_lazy_status(plan, h3_settings=None), ["h3_settings"])
        self.assertEqual(switch.check_lazy_status({"enhancer": fix.GPT}, h3_settings=None), [])
        h3 = fix.VRGDGFaceFixH3Settings()
        settings, = h3.settings(frame_prompts='{"16": "Preserve the note"}')
        self.assertEqual(settings["overrides"], {"16": "Preserve the note"})
        self.assertEqual(switch.check_lazy_status(plan, h3_settings=settings), [])
        for invalid in ('[]', '{"16": ""}', '{"face": "edit"}', '{"16": 1}'):
            with self.assertRaises(ValueError):
                h3.settings(frame_prompts=invalid)

    def test_h3_maybe_preset_and_reference_order(self):
        nodes = Mock()
        nodes.UNETLoader.return_value.load_unet.return_value = ("base",)
        nodes.CLIPLoader.return_value.load_clip.return_value = ("clip",)
        nodes.VAELoader.return_value.load_vae.return_value = ("vae",)
        nodes.ConditioningZeroOut.return_value.zero_out.return_value = ("negative",)
        nodes.KSampler.return_value.sample.return_value = ("samples",)
        nodes.VAEDecode.return_value.decode.return_value = ("decoded",)
        conditioning, resize = Mock(), Mock()
        lora = nodes.LoraLoaderModelOnly.return_value.load_lora_model_only
        lora.return_value = ("model",)
        conditioning.execute.return_value.result = ("positive", "latent")
        resize.return_value.resize.return_value = ("guide",)
        nodes.NODE_CLASS_MAPPINGS = {
            "MiniMaxH3ImageConditioning": conditioning,
            "ImageResizeKJv2": resize}
        settings, = fix.VRGDGFaceFixH3Settings().settings()
        with patch.dict(sys.modules, {"nodes": nodes}), patch.object(
                fix, "_model_filename", side_effect=lambda folder, filename, label: filename):
            render = fix._h3_renderer(settings)
            self.assertEqual(render("crop", "portrait", "sing"), "guide")
            render("crop", "portrait", "sing")
            resize.return_value.resize.side_effect = [ImportError("nvvfx"), ("lanczos guide",)]
            self.assertEqual(render("crop", "portrait", "sing"), "lanczos guide")
        self.assertEqual([c.kwargs["upscale_method"] for c in resize.return_value.resize.call_args_list[-2:]],
                         ["nvidia_rtx_vsr", "lanczos"])
        nodes.UNETLoader.return_value.load_unet.assert_called_once()
        lora.assert_called_once_with("base", "minimaxh3_image_Enhancer_20.safetensors", 1.0)
        conditioning.execute.assert_called_with(
            clip="clip", vae="vae", width=2048, height=2048, prompt="sing",
            images={"image_1": "crop", "image_2": "portrait"})
        nodes.KSampler.return_value.sample.assert_called_with(
            model="model", seed=1218904, steps=8, cfg=1.0, sampler_name="euler",
            scheduler="beta", positive="positive", negative="negative", latent_image="latent", denoise=1.0)

    def test_matched_model_loaders(self):
        unet, clip, gguf, dual, vae = [Mock() for _ in range(5)]
        for loader in (unet, gguf):
            loader.return_value.load_unet.return_value = ("model",)
        for loader in (clip, dual):
            loader.return_value.load_clip.return_value = ("clip",)
        vae.return_value.load_vae.return_value = ("vae",)
        nodes = SimpleNamespace(UNETLoader=unet, CLIPLoader=clip, NODE_CLASS_MAPPINGS={
            "UnetLoaderGGUF": gguf, "DualCLIPLoaderGGUF": dual, "VAELoaderKJ": vae})
        for version, preset in fix.PRESETS.items():
            folders = SimpleNamespace(get_filename_list=lambda key: [f for kind, f in preset if kind == key])
            with patch.dict(sys.modules, {"folder_paths": folders, "nodes": nodes}):
                models = fix._resolve_models(version)
                self.assertEqual(fix.VRGDGFaceFixLoadModels().load(models), ("model", "vae", "clip"))
            vae.return_value.load_vae.assert_called_with(preset[1][1], "main_device", "bf16")
        unet.return_value.load_unet.assert_called_once_with(fix.PRESETS["2.5"][0][1], "default")
        gguf.return_value.load_unet.assert_called_once_with(fix.PRESETS["2.3"][0][1])
        clip.return_value.load_clip.assert_called_once_with(fix.PRESETS["2.5"][2][1], "ltxv")
        dual.return_value.load_clip.assert_called_once_with(
            fix.PRESETS["2.3"][2][1], fix.PRESETS["2.3"][3][1], "ltxv")


if __name__ == "__main__":
    unittest.main()
