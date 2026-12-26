"""Selectable anchor enhancement and matched LTX loaders for standalone Face Fix."""

import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile


CATEGORY = "VRGameDevGirl/Face Fix"
NO_PHOTO = "[Select a face photo for H3 or GPT Image]"
LEGACY_NO_PHOTO = "[Select a face photo for GPT Image]"
NO_LORA = "[none]"
H3 = "H3 Image"
GPT = "GPT Image"
PREVIEW = "Preview one anchor"
REVIEW = "Preview all anchors"
FULL = "Repair video"
H3_PROMPT = """subject_definitions:
<Subject 1> is the person in <Picture 1>. <Picture 2> is the definitive identity reference for that same person. Multiple views show one identity.

summary:
Restore the blurry face in <Picture 1> into one sharp, photorealistic square film still using the closest matching angle of <Picture 2>.

retention_analysis:
Use <Picture 1> for composition, head position and scale, tilt, gaze, expression, performance, hair silhouette, occlusions, background and lighting. Rebuild facial detail from <Picture 2>, including the shape of the lips, eyelids, nose, eyebrows, cheekbones and jawline. Reconstruct damaged features anatomically.

detailed_description:
Preserve the exact camera angle, face placement and apparent motion of <Subject 1> in <Picture 1>. Match the eyelid position, jaw opening and lip shape at this instant, including a resting mouth during pauses. Resolve the lips and any visible teeth naturally using the reference facial proportions. Keep closed lips closed and covered features covered. Crisp eyes and natural skin texture in the original light. One uninterrupted square photograph."""
PROMPT = (
    "Edit image 1, a square face crop from a video. Use image 2 only as the identity "
    "reference for the same person. Restore blurry facial detail while keeping the exact "
    "framing, face position and scale, head angle, gaze, expression, mouth opening, "
    "teeth visibility, lighting, shadows and occlusions of image 1. Preserve hair, "
    "background and all other pixels. Return one square crop without borders or text."
)

# Resolve only the selected preset. Comfy validates even inactive model dropdowns.
PRESETS = {
    "2.5": (
        ("diffusion_models", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
        ("vae", "ltx-2.5-video-vae-conv-bf16.safetensors"),
        ("text_encoders", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
    ),
    "2.3": (
        ("unet_gguf", "LTX-2.3-22B-distilled-1.1-Q8_K.gguf"),
        ("vae", "LTX23_video_vae_bf16.safetensors"),
        ("text_encoders", "gemma-3-12b-it-abliterated-sikaworld-high-fidelity-edition.safetensors"),
        ("text_encoders", "ltx-2.3_text_projection_bf16.safetensors"),
    ),
}


def _model_filename(folder, filename, label):
    import folder_paths

    choices = folder_paths.get_filename_list(folder)
    if filename in choices:
        return filename
    matches = [name for name in choices if os.path.basename(name).lower() == filename.lower()]
    if len(matches) == 1:
        return matches[0]
    directory = "diffusion_models" if folder == "unet_gguf" else folder
    raise FileNotFoundError(f"{label} requires one copy of {filename} in {directory}. Refresh the model list.")


def _resolve_models(version):
    import nodes

    if version == "2.3" and not {"UnetLoaderGGUF", "DualCLIPLoaderGGUF"} <= nodes.NODE_CLASS_MAPPINGS.keys():
        raise RuntimeError("LTX 2.3 needs ComfyUI-GGUF. Install it or select LTX 2.5.")
    return version, tuple(_model_filename(folder, name, f"LTX {version}") for folder, name in PRESETS[version])


class VRGDGFaceFixPlan:
    CATEGORY = CATEGORY
    FUNCTION = "select"
    RETURN_TYPES = ("IMAGE", "VRGDG_ANCHOR_PLAN", "VRGDG_FACE_FIX_CONTEXT")
    RETURN_NAMES = ("z_image_input", "anchor_plan", "video_context")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "anchors": ("IMAGE",),
            "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
            "enhancer": (["Z-Image", H3, GPT], {"tooltip": "H3 Image uses the face photo locally. GPT Image sends the crop and photo to ChatGPT in Chrome."}),
            "ltx_version": (list(PRESETS),),
            "run_mode": ([PREVIEW, REVIEW, FULL],),
            "preview_index": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Zero-based anchor number for a single preview."}),
        }, "optional": {
            "skip_frames": ("STRING", {"default": "", "tooltip": "Exclude false detections from guides and compositing. Zero-based loaded frame numbers, e.g. 5,119-152."}),
        }}

    def select(self, anchors, face_fix_context, enhancer, ltx_version, run_mode, preview_index, skip_frames=""):
        from comfy_execution.graph_utils import ExecutionBlocker

        indices = face_fix_context["anchor_indices"]
        if len(indices) != len(anchors) or not indices:
            raise ValueError("Anchor count does not match the tracked video.")
        # Shot-aware Prepare can include detections outside the repair distance.
        # Avoid sending excluded faces to the browser or using them as guides.
        entries = face_fix_context["entries"]
        if skip_frames.strip():
            entries = list(entries)
            for span in skip_frames.split(","):
                first, sep, last = span.strip().partition("-")
                start, end = int(first), int(last if sep else first)
                if not 0 <= start <= end < len(entries):
                    raise ValueError(f"Excluded range {span} is outside the loaded clip.")
                for frame in range(start, end + 1):
                    entries[frame] = dict(entries[frame], strength=0.0, box=None)
            face_fix_context = dict(face_fix_context, entries=entries)
        keep = [i for i, frame in enumerate(indices) if entries[frame]["strength"] > 0]
        if not keep:
            raise ValueError("No selected anchors qualify for repair. Check repair distance and anchor interval.")
        if len(keep) < len(indices):
            anchors = anchors[keep]
            indices = [indices[i] for i in keep]
            face_fix_context = dict(face_fix_context, anchor_indices=indices)
        preview = run_mode != FULL
        if run_mode == PREVIEW:
            if not 0 <= preview_index < len(indices):
                raise ValueError(f"Choose a preview index between 0 and {len(indices) - 1}.")
            anchors = anchors[preview_index:preview_index + 1]
            indices = indices[preview_index:preview_index + 1]
        # Preflight the selected model before sending any image to the browser.
        models = None if preview else _resolve_models(ltx_version)
        print(f"[Face Fix] {enhancer} source frames: {indices}")
        plan = {"source": anchors, "enhancer": enhancer, "models": models, "indices": indices}
        return anchors, plan, ExecutionBlocker(None) if preview else face_fix_context


def _rgb(batch):
    if batch.ndim != 4 or batch.shape[0] != 1 or batch.shape[-1] not in (3, 4):
        raise ValueError("Expected one RGB face image.")
    return batch[..., :3].detach().cpu().float().clamp(0, 1)


def _fit(batch, provider, size=1024):
    from torch.nn.functional import interpolate

    batch = _rgb(batch)
    height, width = batch.shape[1:3]
    if abs(width - height) > 0.05 * max(width, height):
        raise ValueError(f"{provider} returned a {width}×{height} crop. Retry with square framing to avoid distorting the face.")
    return interpolate(batch.movedim(-1, 1), (size, size), mode="bicubic",
                       align_corners=False, antialias=True).movedim(1, -1).clamp(0, 1)


def _pixels(batch):
    return (batch[0] * 255).round().byte().contiguous().numpy()


class VRGDGFaceFixH3Settings:
    CATEGORY = CATEGORY
    FUNCTION = "settings"
    RETURN_TYPES = ("VRGDG_FACE_H3_SETTINGS",)
    RETURN_NAMES = ("h3_settings",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"default": H3_PROMPT, "multiline": True, "tooltip": "For facial jewelry, specify each piece, its material and placement as seen in the portrait. Only describe jewelry the person wears."}),
            "seed": ("INT", {"default": 1218904, "min": 0, "max": 0xffffffffffffffff}),
            "size": ("INT", {"default": 2048, "min": 1024, "max": 4096, "step": 32}),
            "frame_prompts": ("STRING", {"default": "{}", "multiline": True,
                "tooltip": "Optional JSON mapping source frame numbers to complete replacement prompts. Frame numbers start at 0 in the loaded clip."}),
        }}

    def settings(self, prompt=H3_PROMPT, seed=1218904, size=2048, frame_prompts="{}"):
        overrides = json.loads(frame_prompts.strip() or "{}")
        if not isinstance(overrides, dict) or any(
            not k.isdecimal() or not isinstance(v, str) or not v.strip() for k, v in overrides.items()
        ):
            raise ValueError('H3 frame_prompts must map frame numbers to prompts, e.g. {"16": "Restore ..."}')
        if not prompt.strip():
            raise ValueError("Enter an H3 face restoration prompt.")
        return ({"prompt": prompt, "seed": seed, "size": size, "overrides": overrides},)


def _h3_renderer(settings):
    """MAYBE image preset. Load once per batch, only on the first cache miss."""
    import nodes

    registry = nodes.NODE_CLASS_MAPPINGS
    if "MiniMaxH3ImageConditioning" not in registry:
        raise RuntimeError("H3 Image requires MiniMaxH3ImageConditioning. Update ComfyUI.")
    if "ImageResizeKJv2" not in registry:
        raise RuntimeError("H3 Image requires ComfyUI-KJNodes.")
    unet = _model_filename("diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors", H3)
    clip_name = _model_filename("text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", H3)
    vae_name = _model_filename("vae", "minimax_h3_image_vae_fp16.safetensors", H3)
    lora = _model_filename("loras", "minimaxh3_image_Enhancer_20.safetensors", H3)
    base, = nodes.UNETLoader().load_unet(unet, "default")
    model, = nodes.LoraLoaderModelOnly().load_lora_model_only(base, lora, 1.0)
    clip, = nodes.CLIPLoader().load_clip(clip_name, "minimax")
    vae, = nodes.VAELoader().load_vae(vae_name)
    size = settings["size"]

    def render(crop, photo, prompt):
        positive, latent = registry["MiniMaxH3ImageConditioning"].execute(
            clip=clip, vae=vae, width=size, height=size, prompt=prompt,
            images={"image_1": crop, "image_2": photo},
        ).result
        negative, = nodes.ConditioningZeroOut().zero_out(positive)
        samples, = nodes.KSampler().sample(
            model=model, seed=settings["seed"], steps=8, cfg=1.0, sampler_name="euler",
            scheduler="beta", positive=positive, negative=negative, latent_image=latent, denoise=1.0,
        )
        image, = nodes.VAEDecode().decode(vae, samples)
        resize = dict(
            image=image, width=1440, height=1440, keep_proportion="crop",
            divisible_by=2, pad_color="0, 0, 0",
            crop_position="center", unique_id=None, device="cpu",
        )
        try:
            return registry["ImageResizeKJv2"]().resize(upscale_method="nvidia_rtx_vsr", **resize)[0]
        except ImportError:
            print("[Face Fix] NVIDIA RTX VSR (nvidia-vfx) is not installed. Resizing with Lanczos.")
            return registry["ImageResizeKJv2"]().resize(upscale_method="lanczos", **resize)[0]

    return render


def _reference_anchors(plan, photo, prompt, debug_port, timeout_seconds, cache_revision, h3):
    import folder_paths
    import nodes
    import numpy as np
    import torch
    from PIL import Image
    from comfy.model_management import throw_exception_if_processing_interrupted
    from comfy.utils import ProgressBar

    source, provider = plan["source"], plan["enhancer"]
    render = None
    if provider == GPT:
        browser = nodes.NODE_CLASS_MAPPINGS["VRGDG_ChatGPTImagesBrowser"]()

        def render(crop, photo, text):
            return browser.run_chatgpt_images(
                prompt=text, image_count=2, image1=crop, image2=photo,
                debug_port=debug_port, timeout_seconds=timeout_seconds, reuse_open_project=False,
            )[0]

    cache = Path(folder_paths.get_output_directory()) / "face_fix_standalone" / ("h3_cache" if provider == H3 else "gpt_cache")
    cache.mkdir(parents=True, exist_ok=True)
    # Reuse previews and resume interrupted jobs, even when the tracking job ID changes.
    portrait = _pixels(photo).tobytes()
    keys = {}
    results = []
    progress = ProgressBar(len(source))
    for index, frame in enumerate(plan["indices"]):
        throw_exception_if_processing_interrupted()
        crop = _rgb(source[index:index + 1])
        if provider == H3:
            prompt = h3["overrides"].get(str(frame), h3["prompt"])
        if prompt not in keys:
            key = hashlib.sha256(repr((cache_revision, prompt, tuple(photo.shape))).encode())
            key.update(portrait)
            if provider == H3:
                key.update(repr(("maybe-enhancer20-v1", h3["seed"], h3["size"])).encode())
            keys[prompt] = key
        digest = keys[prompt].copy()
        digest.update(_pixels(crop).tobytes())
        path = cache / (digest.hexdigest() + ".png")
        print(f"[Face Fix] {provider} anchor {index + 1}/{len(source)}, frame {frame} " + ("cached" if path.is_file() else "generating"))
        if not path.is_file():
            if render is None:
                render = _h3_renderer(h3)
            pixels = _pixels(_fit(render(crop, photo, prompt), provider, crop.shape[1]))
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                Image.fromarray(pixels).save(temp_path, format="PNG")
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
        with Image.open(path) as saved:
            results.append(torch.from_numpy(np.array(saved.convert("RGB"))).float() / 255)
        progress.update(1)
    return torch.stack(results)


class VRGDGFaceFixEnhance:
    CATEGORY = CATEGORY
    FUNCTION = "enhance"
    RETURN_TYPES = ("IMAGE", "IMAGE", "VRGDG_FACE_LTX_MODELS")
    RETURN_NAMES = ("enhanced_anchors", "before_after", "ltx_models")

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import LoadImage

        photos = LoadImage.INPUT_TYPES()["required"]["image"][0]
        return {"required": {
            "anchor_plan": ("VRGDG_ANCHOR_PLAN",),
            "image": ([NO_PHOTO, *photos, LEGACY_NO_PHOTO], {"image_upload": True, "default": NO_PHOTO}),
            "prompt": ("STRING", {"default": PROMPT, "multiline": True, "tooltip": "GPT Image only. H3 uses its own settings node."}),
            "cache_revision": ("INT", {"default": 0, "min": 0, "max": 999999, "tooltip": "Increase to regenerate reference edits."}),
            "debug_port": ("INT", {"default": 9223, "min": 1, "max": 65535}),
            "timeout_seconds": ("INT", {"default": 600, "min": 60, "max": 2400}),
        }, "optional": {
            "z_image": ("IMAGE", {"lazy": True}),
            "h3_settings": ("VRGDG_FACE_H3_SETTINGS", {"lazy": True}),
        }}

    @classmethod
    def IS_CHANGED(cls, image, **kwargs):
        from nodes import LoadImage

        return NO_PHOTO if image in (NO_PHOTO, LEGACY_NO_PHOTO) else LoadImage.IS_CHANGED(image)

    def check_lazy_status(self, anchor_plan, z_image=None, **kwargs):
        if anchor_plan["enhancer"] == "Z-Image" and z_image is None:
            return ["z_image"]
        if anchor_plan["enhancer"] == H3 and "h3_settings" in kwargs and kwargs["h3_settings"] is None:
            return ["h3_settings"]
        return []

    def enhance(self, anchor_plan, image, prompt, cache_revision, debug_port, timeout_seconds,
                z_image=None, h3_settings=None):
        import torch
        from nodes import LoadImage
        from comfy_execution.graph_utils import ExecutionBlocker

        source = anchor_plan["source"]
        if anchor_plan["enhancer"] in (H3, GPT):
            if image in (NO_PHOTO, LEGACY_NO_PHOTO):
                raise ValueError("Select a reference face photo.")
            if anchor_plan["enhancer"] == GPT and not prompt.strip():
                raise ValueError("Enter the GPT Image edit prompt.")
            if anchor_plan["enhancer"] == H3 and h3_settings is None:
                h3_settings, = VRGDGFaceFixH3Settings().settings()
            photo = _rgb(LoadImage().load_image(image)[0])
            enhanced = _reference_anchors(anchor_plan, photo, prompt, debug_port, timeout_seconds, cache_revision, h3_settings)
        else:
            if z_image is None:
                raise ValueError("Connect the Z-Image subgraph to z_image.")
            enhanced = z_image
        if enhanced.shape != source.shape:
            raise ValueError(f"Expected ordered anchors {tuple(source.shape)}, got {tuple(enhanced.shape)}.")
        comparison = torch.cat((source, enhanced.to(source)), dim=2)
        if anchor_plan["models"] is None:
            return ExecutionBlocker(None), comparison, ExecutionBlocker(None)
        return enhanced, comparison, anchor_plan["models"]


class VRGDGFaceFixH3Guides:
    """Local H3-only path for the simple canvas, with a normal Load Image portrait."""
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = (*VRGDGFaceFixEnhance.RETURN_TYPES, "VRGDG_FACE_FIX_CONTEXT")
    RETURN_NAMES = (*VRGDGFaceFixEnhance.RETURN_NAMES, "video_context")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "anchors": ("IMAGE",),
            "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
            "portrait": ("IMAGE",),
            "run_mode": ([FULL, REVIEW, PREVIEW], {"tooltip": "Repair video renders the clip. Preview modes stop after showing the H3 guides."}),
            "preview_index": ("INT", {"default": 0, "min": 0, "max": 100000,
                                      "tooltip": "Only used in Preview one anchor. The first guide is 0."}),
            "skip_frames": VRGDGFaceFixPlan.INPUT_TYPES()["optional"]["skip_frames"],
        }, "optional": {"h3_settings": ("VRGDG_FACE_H3_SETTINGS",)}}

    def prepare(self, anchors, face_fix_context, portrait, run_mode, preview_index,
                skip_frames="", h3_settings=None):
        import torch
        from comfy_execution.graph_utils import ExecutionBlocker

        _, plan, context = VRGDGFaceFixPlan().select(
            anchors, face_fix_context, H3, "2.5", run_mode, preview_index, skip_frames)
        # Match the 8-bit input of the advanced canvas without its meta-batch loader.
        source = (plan["source"].clamp(0, 1) * 255).round() / 255
        plan["source"] = source
        if h3_settings is None:
            h3_settings, = VRGDGFaceFixH3Settings().settings()
        guides = _reference_anchors(plan, _rgb(portrait), "", None, None, 0, h3_settings)
        if guides.shape != source.shape:
            raise ValueError("H3 did not return one matching image per selected guide.")
        preview = torch.cat((source, guides.to(source)), dim=2)
        if plan["models"] is None:
            return ExecutionBlocker(None), preview, ExecutionBlocker(None), context
        return guides, preview, plan["models"], context


class VRGDGFaceFixLoadModels:
    CATEGORY = CATEGORY
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL", "VAE", "CLIP")
    RETURN_NAMES = ("model", "vae", "clip")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"ltx_models": ("VRGDG_FACE_LTX_MODELS",)}}

    def load(self, ltx_models):
        import nodes

        version, (unet, vae, clip, *projection) = ltx_models
        if version == "2.5":
            model, = nodes.UNETLoader().load_unet(unet, "default")
            encoder, = nodes.CLIPLoader().load_clip(clip, "ltxv")
        else:
            model, = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]().load_unet(unet)
            encoder, = nodes.NODE_CLASS_MAPPINGS["DualCLIPLoaderGGUF"]().load_clip(clip, projection[0], "ltxv")
        video_vae, = nodes.NODE_CLASS_MAPPINGS["VAELoaderKJ"]().load_vae(vae, "main_device", "bf16")
        return model, video_vae, encoder


class VRGDGFaceFixOptionalLora:
    CATEGORY = CATEGORY
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {"required": {
            "model": ("MODEL",),
            "use_custom_loras": ("BOOLEAN", {"default": False, "tooltip": "Off passes the LTX model through unchanged."}),
            "lora_1": ([NO_LORA, *folder_paths.get_filename_list("loras")], {"default": NO_LORA}),
            "first_pass_strength_1": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
        }}

    def apply(self, model, use_custom_loras, lora_1, first_pass_strength_1):
        if not use_custom_loras or lora_1 == NO_LORA:
            return (model,)
        import nodes

        return nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora_1, first_pass_strength_1)


AUDIO_AUTO = "Auto (LTX 2.5)"
AUDIO_ON = "Use input audio"
AUDIO_OFF = "Video only"
AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"


class VRGDGFaceFixLeadIn:
    CATEGORY = CATEGORY
    FUNCTION = "pad"
    RETURN_TYPES = ("IMAGE", "STRING", "VRGDG_FACE_FIX_CONTEXT", "IMAGE")
    RETURN_NAMES = ("padded_crops", "guide_positions", "timing", "source_crops")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "crops": ("IMAGE",), "anchor_indices": ("STRING", {"forceInput": True}),
            "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
            "lead_in_frames": ("INT", {"default": 8, "min": 0, "max": 64, "step": 8,
                "tooltip": "Repeat the first source crop before LTX sampling. Trim the extra frames from all outputs. Set 0 for the original timing."}),
        }}

    def pad(self, crops, anchor_indices, face_fix_context, lead_in_frames):
        ctx = face_fix_context
        offset = ctx["ltx_frame_offset"]
        if len(crops) != ctx["frame_count"] or len(crops) != offset + ctx["original_frame_count"]:
            raise ValueError("The loaded crop count does not match the tracked video.")
        if lead_in_frames < 0 or lead_in_frames % 8:
            raise ValueError("Face Fix lead-in must be a nonnegative multiple of eight frames.")
        source = crops[offset:]
        if not lead_in_frames:
            return crops, anchor_indices, ctx, source
        import torch

        # Never copy the enhanced image into the motion source. Only a guide
        # that was already at position zero stays at the start of the warm-up.
        indices = [int(i) for i in anchor_indices.split(",")]
        shifted = [0 if i == 0 else i + lead_in_frames for i in indices]
        padded = torch.cat((crops[:1].expand(lead_in_frames, -1, -1, -1), crops))
        timing = dict(ctx, frame_count=len(padded), ltx_frame_offset=offset + lead_in_frames,
                      anchor_indices=shifted, anchor_indices_are_ltx=True)
        return padded, ",".join(map(str, shifted)), timing, source


class VRGDGFaceFixAudio:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("VRGDG_FACE_AUDIO",)
    RETURN_NAMES = ("audio_plan",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
            "ltx_models": ("VRGDG_FACE_LTX_MODELS",),
            "mode": ([AUDIO_AUTO, AUDIO_ON, AUDIO_OFF], {"tooltip":
                "Auto uses the input soundtrack with LTX 2.5 when available. Use input audio requires a track. Video only keeps the original sampler."}),
        }, "optional": {
            "audio": ("AUDIO",),
            "closeup_ramp_frames": ("INT", {"default": 0, "min": 0, "max": 120,
                "tooltip": "LTX 2.5 with input audio. Shift toward the source before a close-up and back toward image guides as the face moves away. Set 0 for constant guidance."}),
            "closeup_hold_frames": ("INT", {"default": 14, "min": 0, "max": 120,
                "tooltip": "Hold the close-up strengths on the close side of either distance crossing. Match extra_fade_frames on the compositor."}),
            "closeup_source_strength": ("FLOAT", {"default": 0.60, "min": 0., "max": 1., "step": .05}),
            "closeup_guide_strength": ("FLOAT", {"default": 0.15, "min": 0., "max": 1., "step": .05}),
        }}

    def prepare(self, face_fix_context, ltx_models, mode, audio=None, closeup_ramp_frames=0,
                closeup_hold_frames=14, closeup_source_strength=.60, closeup_guide_strength=.15):
        if mode == AUDIO_OFF:
            return ({},)
        if ltx_models[0] != "2.5":
            if mode == AUDIO_ON:
                raise ValueError("Input audio conditioning requires LTX 2.5. Choose Auto or Video only for 2.3.")
            return ({},)
        try:
            # VHS decodes lazily, with the loader's start time already applied.
            wave = audio["waveform"] if audio is not None else None
            if wave is None or not wave.shape[-1]:
                raise ValueError("Empty audio track.")
            rate = audio["sample_rate"]
        except Exception as error:
            if mode == AUDIO_ON:
                raise ValueError(f"Face Fix could not read the input audio: {error}") from error
            print(f"[Face Fix] Auto using video only. Audio unavailable: {error}")
            return ({},)

        import torch.nn.functional as F

        fps = float(face_fix_context["fps"])
        offset = face_fix_context["ltx_frame_offset"]
        count = face_fix_context["frame_count"]
        if fps <= 0 or rate <= 0 or count != face_fix_context["original_frame_count"] + offset:
            raise ValueError("Input audio requires valid timing from shot-aware Face Fix.")
        # Mirror Prepare's warm-up frames in the conditioning copy only.
        lead = round(offset * rate / fps)
        size = round(count * rate / fps)
        wave = wave[..., :size - lead]
        wave = F.pad(wave, (lead, size - lead - wave.shape[-1]))
        filename = _model_filename("vae", AUDIO_VAE, "LTX 2.5 input audio")
        print(f"[Face Fix] Conditioning on input audio at {rate} Hz, {lead} leading samples.")
        plan = {"audio": {"sample_rate": rate, "waveform": wave}, "fps": fps,
                "count": count, "audio_vae": filename}
        if closeup_ramp_frames:
            plan["closeup"] = (face_fix_context["entries"], offset, closeup_ramp_frames,
                               closeup_hold_frames, closeup_source_strength, closeup_guide_strength)
        return (plan,)


def _closeup_ramp(entries, offset, positions, duration, hold):
    """Strength fraction at padded times. Never change guide indices or video order."""
    anchors = {max(0, pos - offset) for pos in positions}
    progress = {}
    for cutoff, step, repair in _distance_crossings(entries, max(1, hold), 2 * duration):
        # repair runs from the cutoff into the eligible part of the track.
        guide = next((i for i in repair if i in anchors), None)
        if guide is None or abs(cutoff - guide) > duration:
            continue
        span = min(duration, abs(repair[-1] - guide))
        if not span:
            continue
        far = guide - step * span
        for i in range(far + step, cutoff + step * hold, step):
            # A short excursion can contain both transitions. Keep the
            # stronger close-up bias rather than letting the later pass win.
            fraction = min(1., abs(i - far) / span)
            progress[i + offset] = max(progress.get(i + offset, 0.), fraction)
        label = "Far to close" if step == 1 else "Close to far"
        print(f"[Face Fix] {label}: source frames {min(guide, far)}..{max(guide, far)}, "
              f"guide {guide}, cutoff {cutoff}, hold {hold}.")
    return progress


def _ramp_source_mask(latent, first, weights, base):
    """Adjust only the newly appended source-guide tokens. LTX encodes strength as 1 - noise."""
    mask = latent["noise_mask"]
    if mask.shape[2] < len(weights):
        raise ValueError("LTX returned fewer source guide masks than requested.")
    tail = mask[:, :, -len(weights):]
    delta = mask.new_tensor([w - base for w in weights]).view(1, 1, -1, 1, 1)
    # Preserve masked-out spatial tokens and all temporal overlap conditioning.
    import torch
    adjusted = torch.where(tail < 0, tail, (tail - delta).clamp(0, 1))
    print(f"[Face Fix] Source latent {first} strengths: {[round(w, 4) for w in weights]}")
    return dict(latent, noise_mask=torch.cat((mask[:, :, :-len(weights)], adjusted), dim=2))


def _audio_windows(count, tile_size, overlap, indices):
    """Map padded frame numbers to overlapping blocks of eight-frame LTX latents."""
    if count < 1 or (count - 1) % 8 or tile_size % 8 or overlap % 8 or not 16 <= overlap < tile_size:
        raise ValueError("Audio mode needs 8n+1 frames and tile/overlap multiples of 8, with 16 <= overlap < tile size.")
    if indices != sorted(set(indices)) or any(i < 0 or i >= count for i in indices):
        raise ValueError("Expected unique ascending LTX guide positions inside the padded clip.")
    length = (count - 1) // 8 + 1
    first_unused = 0
    for start in range(0, length, (tile_size - overlap) // 8):
        end = min(start + tile_size // 8, length)
        # Each tile reinterprets its first latent as one frame. Drop it before
        # stitching subsequent tiles. Include overlap audio but attach each guide once.
        stop = (end - 1) * 8 + 1
        guides = [(i, f - start * 8) for i, f in enumerate(indices) if first_unused <= f < stop]
        yield start, end, guides
        if end == length:
            break
        first_unused = stop


def _sample_audio(call, plan, *, model, vae, latents, source, images, positions, positive, negative,
                  seed, cfg, sampler, sigmas, temporal_tile_size, temporal_overlap,
                  guiding_strength, cond_image_strength, temporal_overlap_cond_strength):
    """Run native AV sampling with the same source and guide ordering as the video path."""
    fps = plan["fps"]
    windows = _audio_windows(plan["count"], temporal_tile_size, temporal_overlap, positions)
    audio_vae = call("VAELoaderKJ", vae_name=plan["audio_vae"], device="main_device", weight_dtype="bf16")[0]
    zero = call("SolidMask", value=0.0, width=1, height=1)[0]
    overlap = temporal_overlap // 8
    result = None
    ramp = {}
    if plan.get("closeup"):
        entries, offset, duration, hold, source_target, guide_target = plan["closeup"]
        ramp = _closeup_ramp(entries, offset, positions, duration, hold)
        if ramp and not (0 < guiding_strength <= source_target and guide_target <= cond_image_strength):
            raise ValueError("Close-up ramp requires positive source guidance, a higher source target and a lower image target.")

    def select(batch, start, end=-1):
        return call("LTXVSelectLatents", samples=batch, start_index=start, end_index=end)[0]

    for start, end, guides in windows:
        pos, neg = positive, negative
        latent = select(latents, start, end - 1)
        skip = int(bool(guides and guides[0][1] == 0))
        if start:
            pos, neg, latent = call("LTXVAddLatentGuide", positive=pos, negative=neg,
                                    vae=vae, latent=latent, guiding_latent=select(result, -overlap),
                                    latent_idx=0, strength=temporal_overlap_cond_strength)
            skip = overlap
        if guiding_strength > 0 and start + skip < end:
            pos, neg, latent = call("LTXVAddLatentGuide", positive=pos, negative=neg, vae=vae,
                                    latent=latent, guiding_latent=select(source, start + skip, end - 1),
                                    latent_idx=skip, strength=guiding_strength)
            if ramp:
                # Frame zero stands alone. Subsequent latents span eight frames.
                weights = [guiding_strength + (source_target - guiding_strength)
                           * ramp.get(max(0, i * 8 - 3), 0.) for i in range(start + skip, end)]
                if any(w != guiding_strength for w in weights):
                    latent = _ramp_source_mask(latent, start + skip, weights, guiding_strength)
        for index, local in guides:
            image = call("ImageFromBatch", image=images, batch_index=index, length=1)[0]
            strength = cond_image_strength
            if ramp:
                strength += (guide_target - strength) * ramp.get(positions[index], 0.)
                print(f"[Face Fix] Image guide frame {positions[index] - offset} strength {strength:.4f}")
            pos, neg, latent = call("LTXVAddGuide", positive=pos, negative=neg, vae=vae,
                                    latent=latent, image=image, frame_idx=local, strength=strength)

        # Count actual video time only. Appended guide tokens have no duration.
        audio = call("TrimAudioDuration", audio=plan["audio"], start_index=start * 8 / fps,
                     duration=((end - start - 1) * 8 + 1) / fps)[0]
        encoded = call("LTXVAudioVAEEncode", audio=audio, audio_vae=audio_vae)[0]
        fixed = call("SetLatentNoiseMask", samples=encoded, mask=zero)[0]
        joint = call("LTXVConcatAVLatent", video_latent=latent, audio_latent=fixed)[0]
        guider = call("CFGGuider", model=model, positive=pos, negative=neg, cfg=cfg)[0]
        noise = call("RandomNoise", noise_seed=(seed + start) % (1 << 64))[0]
        sampled = call("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                       sigmas=sigmas, latent_image=joint)[0]
        video = call("LTXVSeparateAVLatent", av_latent=sampled)[0]
        clean = call("LTXVCropGuides", positive=pos, negative=neg, latent=video)[2]
        result = clean if not start else call("LinearOverlapLatentTransition", samples1=result,
                    samples2=select(clean, 1), overlap=overlap - 1, axis=2)[0]
    return result


def _call_node(name, **inputs):
    from nodes import NODE_CLASS_MAPPINGS as registry

    cls = registry.get(name)
    if cls is None:
        raise RuntimeError(f"Missing ComfyUI node {name} required for Face Fix. "
                           "Update ComfyUI and install ComfyUI-LTXVideo and ComfyUI-KJNodes.")
    if hasattr(cls, "execute") and hasattr(cls, "define_schema"):
        return cls.execute(**inputs).result
    return getattr(cls(), cls.FUNCTION)(**inputs)


class VRGDGFaceFixSampler:
    CATEGORY = CATEGORY
    FUNCTION = "sample"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("denoised_output",)

    @classmethod
    def INPUT_TYPES(cls):
        from nodes import NODE_CLASS_MAPPINGS as registry

        # Keep the node registered without ComfyUI-LTXVideo. Sampling then names the missing pack.
        looping = registry.get("LTXVLoopingSampler")
        original = looping.INPUT_TYPES() if looping else {}
        return {**original, "optional": {**original.get("optional", {}),
            "audio_plan": ("VRGDG_FACE_AUDIO",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",)}}

    def sample(self, audio_plan=None, positive=None, negative=None, **params):
        if not audio_plan:
            return _call_node("LTXVLoopingSampler", **params)
        if (params["horizontal_tiles"] != 1 or params["vertical_tiles"] != 1 or params["adain_factor"]
                or params.get("guiding_start_step", 0) or params.get("guiding_end_step", 1000) < len(params["sigmas"]) - 1
                or any(params.get(k) is not None for k in ("optional_positive_conditionings",
                    "optional_negative_index_latents", "optional_normalizing_latents"))):
            raise ValueError("Use the standard Face Fix spatial and step settings with audio, or select Video only.")
        images = params.get("optional_cond_images")
        source = params.get("optional_guiding_latents")
        if images is None or source is None or positive is None or negative is None:
            raise ValueError("Connect the original face video, guide images and LTX conditioning for audio mode.")
        positions = [int(i) for i in params["optional_cond_image_indices"].split(",")]
        if len(images) != len(positions):
            raise ValueError("Guide count does not match the tracked positions.")
        length = params["latents"]["samples"].shape[2]
        if (length - 1) * 8 + 1 != audio_plan["count"]:
            raise ValueError("Audio timing does not match the encoded face video.")
        result = _sample_audio(_call_node, audio_plan, source=source, images=images, positions=positions,
            positive=positive, negative=negative, seed=params["noise"].seed, cfg=params["guider"].cfg,
            **{key: params[key] for key in ("model", "vae", "latents", "sampler", "sigmas",
                "temporal_tile_size", "temporal_overlap", "guiding_strength", "cond_image_strength",
                "temporal_overlap_cond_strength")})
        if result["samples"].shape[2] != length:
            raise ValueError("Audio sampling returned an incomplete face video.")
        return (result,)


@lru_cache(maxsize=1)
def _landmark_session():
    import onnxruntime as ort

    paths = [Path.home() / ".insightface" / "models" / "buffalo_l" / "2d106det.onnx"]
    try:
        import folder_paths
        root = Path(folder_paths.models_dir) / "insightface"
        paths += [root / "models" / "buffalo_l" / "2d106det.onnx", root / "buffalo_l" / "2d106det.onnx"]
    except (ImportError, AttributeError):
        pass
    for path in paths:
        if path.is_file():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    raise FileNotFoundError("Face only and Wide face require models/insightface/models/buffalo_l/2d106det.onnx. "
                            "Extract it from https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip "
                            "or select Opaque.")


def _landmarks(image):
    import cv2

    session = _landmark_session()
    rgb = image.detach().float().cpu().numpy()
    blob = cv2.dnn.blobFromImage(rgb, 255.0, (192, 192), swapRB=False)
    coords = session.run(None, {session.get_inputs()[0].name: blob})[0]
    return (coords.reshape(106, 2) + 1) / 2


def _face_shift(rendered, original):
    """Translate only. Ignore lip and jaw motion when estimating head position."""
    import numpy as np

    # Robust to individual point errors on blurry profiles and closed eyes.
    stable = np.r_[33:52, 72:106]
    delta = original[stable] - rendered[stable]
    if not np.isfinite(delta).all() or not np.isfinite(original).all():
        return None
    shift = np.median(delta, axis=0)
    span = np.ptp(original, axis=0)
    if (span.min() < 0.09 or span.max() > 1.1 or np.linalg.norm(shift) > 0.18
            or np.median(np.linalg.norm(delta - shift, axis=1)) > 0.07):
        return None
    return shift


def _face_alpha(points, height, width, fade_percent, original=None, shift=(0, 0),
                *, wide=False, protect=None):
    """Keep the facial features solid and fade outwards in proportion to the face."""
    import cv2
    import numpy as np

    if not np.isfinite(points).all():
        return None
    span = np.ptp(points, axis=0)
    if span.min() < 0.09 or span.max() > 1.1:
        return None
    # InsightFace 106 points include the jaw and nose tip but stop at the brows.
    # Extend towards the forehead along the head tilt, even in profile.
    brows = np.concatenate((points[43:52], points[97:106]))
    forehead = brows + 0.28 * (brows - points[0])
    contour = np.vstack((points, forehead))
    if original is not None:
        # Cover the source silhouette too. A fade starting at the new chin
        # alone can reveal the previous jaw when the singer opens her mouth.
        contour = np.vstack((contour, original[:33], original[72:87]))
    if protect is not None:
        # Keep both instantaneous jawlines inside the smoothed silhouette.
        contour = np.vstack((contour, protect))
    contour *= [width - 1, height - 1]
    hull = cv2.convexHull(np.rint(contour).astype(np.int32))
    core = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(core, hull, 1)
    if original is not None:
        pad = max(1, round((0.08 if wide else 0.035) * max(span[0] * width, span[1] * height)))
        core = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2))
    if not fade_percent:
        return core.astype(np.float32)
    radius = max(1.0, fade_percent * max(span[0] * width, span[1] * height) / 100)
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    # Guard against a hard crop boundary for off-centre tracks.
    yy, xx = np.ogrid[:height, :width]
    border = np.minimum(np.minimum(yy, height - 1 - yy), np.minimum(xx, width - 1 - xx))
    rx, ry = xx - shift[0] * width, yy - shift[1] * height
    border = np.minimum(border, np.minimum(np.minimum(ry, height - 1 - ry), np.minimum(rx, width - 1 - rx)))
    available = np.maximum(2, distance + border) if wide else radius
    t = np.minimum(1 - distance / radius, border / available).clip(0, 1).astype(np.float32)
    return t * t * (3 - 2 * t)


def _smooth_face_geometry(entries, geometry, index):
    """Filter head position and mask shape, never the rendered RGB frames."""
    import numpy as np

    points, original, shift = geometry[index]
    if original is None:
        return shift, points + shift, original, None
    left, top, right, bottom = entries[index]["box"]
    scale = np.array([right - left, bottom - top])
    # Use full-frame coordinates for placement so crop jitter cancels out.
    # Shape is measured relative to each head, removing motion between frames.
    stable = np.r_[33:52, 72:106]
    def measure(i):
        q, p, delta = geometry[i]
        x, y, r, b = entries[i]["box"]
        center = q[stable].mean(axis=0) + delta
        return (center * [r - x, b - y] + [x, y], q + delta - center, p - center)

    here, silhouette, source_shape = measure(index)
    displacement = np.zeros(2)
    face_shape = silhouette.copy()
    jaw_shape = source_shape.copy()
    # Symmetric 1-4-6-4-1 filter. Shorten it equally on both sides near cuts.
    for step, weight in ((1, 0.25), (2, 0.0625)):
        a, b = index - step, index + step
        if a < 0 or b >= len(entries):
            break
        if any(geometry[j] is None or geometry[j][1] is None
               or entries[j].get("shot_id") != entries[index].get("shot_id") for j in (a, b)):
            break
        if entries[a + 1].get("hard_cut") or entries[b].get("hard_cut"):
            break
        before, after = measure(a), measure(b)
        if any(np.linalg.norm((item[0] - here) / scale) > 0.45 * step for item in (before, after)):
            break
        displacement += weight * (before[0] + after[0] - 2 * here)
        face_shape += weight * (before[1] + after[1] - 2 * silhouette)
        jaw_shape += weight * (before[2] + after[2] - 2 * source_shape)

    # Bound the correction on quick direction changes. Apply a translation
    # only, so the current frame's lip shape and eye movement stay intact.
    correction = displacement / scale
    correction *= min(1.0, 0.025 / max(1e-8, np.linalg.norm(correction)))
    delta = shift + correction
    center = points[stable].mean(axis=0) + delta
    protect = np.vstack((points[:33] + delta, original[:33], original[72:87]))
    return delta, face_shape + center, jaw_shape + center, protect


def _connected_track(entries, i):
    def tracked(e):
        return (e.get("verified") and e.get("box") and not e.get("unconfirmed")
                and e.get("tracking_strength", 0) > 0 and "distance_strength" in e)

    a, b = entries[i - 1], entries[i]
    return (not b.get("hard_cut") and a.get("shot_id") == b.get("shot_id")
            and tracked(a) and tracked(b))


def _distance_crossings(entries, hold, lookback):
    """Walk from repair toward close-up in either direction, without crossing cuts."""
    count = len(entries)
    for step in (1, -1):
        for cutoff in range(count):
            near = cutoff - step
            if (not 0 <= near < count or entries[cutoff].get("distance_strength") != 0
                    or entries[near]["strength"] <= 0):
                continue
            # hard_cut belongs to the later frame even when walking backwards.
            end = cutoff + step * hold
            if not 0 <= end - step < count:
                continue
            if not all(entries[i].get("distance_strength") == 0
                       and _connected_track(entries, max(i, i - step))
                       for i in range(cutoff, end, step)):
                continue
            repair = [near]
            while len(repair) < lookback:
                i = repair[-1] - step
                if (not 0 <= i < count or entries[i]["strength"] <= 0
                        or not _connected_track(entries, max(i, repair[-1]))):
                    break
                repair.append(i)
            yield cutoff, step, repair


def _extend_distance_fades(entries, extra_frames):
    """Stretch both distance transitions using each frame's own LTX crop."""
    if extra_frames <= 0:
        return entries
    adjusted = list(entries)
    for cutoff, step, repair in _distance_crossings(entries, extra_frames, extra_frames):
        end = cutoff + step * extra_frames
        start = max(repair, key=lambda i: entries[i]["distance_strength"])
        peak = entries[start]["distance_strength"]
        for i in range(start + step, end, step):
            entry = entries[i]
            weight = peak * (end - i) / (end - start)
            strength = weight * entry["tracking_strength"]
            if strength > adjusted[i]["strength"]:
                adjusted[i] = dict(entry, strength=strength)
    return adjusted


def _face_composite(frames, context, fade_percent, *, wide=False, smooth=False, extra_fade_frames=0):
    import torch
    import torch.nn.functional as F

    source = context["original_frames"]
    output = source.clone()
    masks = source.new_zeros(source.shape[:3])
    offset = int(context.get("ltx_frame_offset") or 0)
    repaired = 0
    entries = _extend_distance_fades(context["entries"], extra_fade_frames)
    geometry = [None] * len(entries)
    for index, entry in enumerate(entries):
        if not entry.get("box") or entry["strength"] <= 0:
            continue
        left, top, right, bottom = map(int, entry["box"])
        h, w = bottom - top, right - left
        if min(h, w) < 2:
            continue
        face = frames[index + offset, ..., :3]
        target = output[index, top:bottom, left:right, :3]
        points = _landmarks(face)
        original = _landmarks(target)
        shift = _face_shift(points, original)
        if shift is None:
            original = None
            shift = (0.0, 0.0)
        geometry[index] = (points, original, shift)

    for index, item in enumerate(geometry):
        if item is None:
            continue
        left, top, right, bottom = map(int, entries[index]["box"])
        h, w = bottom - top, right - left
        target = output[index, top:bottom, left:right, :3]
        face = frames[index + offset, ..., :3]
        if smooth:
            shift, contour, original, protect = _smooth_face_geometry(entries, geometry, index)
        else:
            points, original, shift = item
            contour, protect = points + shift, None
        alpha = _face_alpha(contour, h, w, fade_percent, original, shift, wide=wide, protect=protect)
        if alpha is None:
            continue
        # Feathering shapes the edge. The tracker fades the whole repair as
        # the face moves out of range or tracking confidence drops.
        strength = min(1.0, float(entries[index]["strength"]))
        mask = torch.as_tensor(alpha, device=source.device, dtype=source.dtype) * strength
        # Apply the offset and resize in one pass to avoid softening the eyes.
        theta = face.new_tensor([[[1, 0, -2 * shift[0]], [0, 1, -2 * shift[1]]]],
                                device=source.device, dtype=torch.float32)
        grid = F.affine_grid(theta, (1, 3, h, w), align_corners=False)
        face = F.grid_sample(face.to(grid).movedim(-1, 0)[None], grid, mode="bicubic",
                             padding_mode="border", align_corners=False)[0].movedim(0, -1).clamp(0, 1).to(source)
        target.lerp_(face, mask[..., None])
        masks[index, top:bottom, left:right] = mask
        repaired += 1
    return output, masks, repaired


class VRGDGFaceFixCompositeMode:
    CATEGORY = CATEGORY
    FUNCTION = "composite"
    RETURN_TYPES = ("IMAGE", "MASK", "INT", "IMAGE")
    RETURN_NAMES = ("repaired_video_frames", "applied_face_mask", "repaired_frame_count", "ltx_crops")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ltx_face_frames": ("IMAGE",),
            "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
            "blend": (["Face only", "Opaque", "Feathered", "Wide face", "Wide face + smoothing"], {"tooltip": "Wide face adds an 8% margin. Smoothing steadies placement and the mask over five frames. Select Wide face to turn smoothing off."}),
            "feather_pixels": ("INT", {"default": 6, "min": 0, "max": 128}),
            "color_match": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "Applies in Feathered mode only."}),
        }, "optional": {
            "face_fade_percent": ("INT", {"default": 18, "min": 0, "max": 50,
                "tooltip": "Outward fade as a percentage of face size for Face only and both Wide face modes. Opaque and Feathered use feather_pixels."}),
            "extra_fade_frames": ("INT", {"default": 0, "min": 0, "max": 120,
                "tooltip": "Face only and Wide face modes. Extend fade-in and fade-out on the close-up side of the cutoff. 0 keeps the original timing. Stops at cuts or lost tracking. Does not add guides."}),
        }}

    def composite(self, ltx_face_frames, face_fix_context, blend, feather_pixels, color_match,
                  face_fade_percent=18, extra_fade_frames=0):
        offset = face_fix_context.get("ltx_frame_offset", 0)
        entries = face_fix_context["entries"]
        if len(ltx_face_frames) < len(entries) + offset:
            raise ValueError("LTX did not return enough frames for this video.")
        if blend in ("Face only", "Wide face", "Wide face + smoothing"):
            result = _face_composite(ltx_face_frames, face_fix_context, face_fade_percent,
                                     wide=blend != "Face only", smooth=blend == "Wide face + smoothing",
                                     extra_fade_frames=extra_fade_frames)
            return (*result, ltx_face_frames[offset:offset + len(entries)])
        from nodes import NODE_CLASS_MAPPINGS
        if blend == "Opaque":
            # The standalone opaque compositor ignores distance strength.
            # Remove boxes that Prepare explicitly excluded from repair.
            context = dict(face_fix_context, entries=[
                entry if entry["strength"] > 0 else dict(entry, box=None) for entry in entries
            ])
            result = NODE_CLASS_MAPPINGS["VRGDGFaceFixCompositeOpaque"]().composite(
                ltx_face_frames, context, feather_pixels)
        else:
            result = NODE_CLASS_MAPPINGS["VRGDGFaceFixComposite"]().composite(
                ltx_face_frames, face_fix_context, feather_pixels, color_match)
        return (*result, ltx_face_frames[offset:offset + len(entries)])


class VRGDGFaceFixComparisonCrops:
    """Compare the final composite at source scale, including untouched frames."""
    CATEGORY = CATEGORY
    FUNCTION = "crop"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("before", "after")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "repaired": ("IMAGE",),
            "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
        }}

    def crop(self, repaired, face_fix_context):
        import torch
        from torch.nn.functional import interpolate

        source = face_fix_context["original_frames"]
        entries = face_fix_context["entries"]
        if len(source) != len(repaired) or len(entries) != len(source):
            raise ValueError("Crop comparisons require the trimmed repaired frames.")
        size = int(face_fix_context.get("crop_size", 512))
        h, w = source.shape[1:3]
        side = min(h, w)
        x, y = (w - side) // 2, (h - side) // 2
        center = (x, y, x + side, y + side)
        pairs = source.new_empty((2, len(entries), size, size, 3))
        for i, entry in enumerate(entries):
            left, top, right, bottom = entry.get("box") or center
            patch = torch.stack([batch[i, top:bottom, left:right, :3] for batch in (source, repaired)])
            pairs[:, i] = interpolate(patch.movedim(-1, 1), (size, size), mode="bicubic",
                                       align_corners=False).movedim(1, -1).clamp(0, 1)
        return pairs[0], pairs[1]


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    VRGDGFaceFixComparisonCrops, VRGDGFaceFixH3Guides,
    VRGDGFaceFixAudio, VRGDGFaceFixSampler, VRGDGFaceFixLeadIn,
    VRGDGFaceFixPlan, VRGDGFaceFixEnhance, VRGDGFaceFixLoadModels, VRGDGFaceFixCompositeMode, VRGDGFaceFixH3Settings,
    VRGDGFaceFixOptionalLora,
)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDGFaceFixH3Guides": "Face Fix • H3 Portrait Guides",
    "VRGDGFaceFixComparisonCrops": "Face Fix • Compare Final Crops",
    "VRGDGFaceFixLeadIn": "Face Fix • LTX Lead-in",
    "VRGDGFaceFixAudio": "Face Fix • Input Audio",
    "VRGDGFaceFixSampler": "Face Fix • LTX Audio / Video Sampler",
    "VRGDGFaceFixPlan": "Face Fix • Choose Enhancer and LTX",
    "VRGDGFaceFixEnhance": "Face Fix • Reference and Anchor Switch",
    "VRGDGFaceFixH3Settings": "Face Fix • H3 Image (MAYBE)",
    "VRGDGFaceFixOptionalLora": "Face Fix • Optional LTX LoRA",
    "VRGDGFaceFixLoadModels": "Face Fix • Load Selected LTX Models",
    "VRGDGFaceFixCompositeMode": "Face Fix • Composite Repaired Video",
}
