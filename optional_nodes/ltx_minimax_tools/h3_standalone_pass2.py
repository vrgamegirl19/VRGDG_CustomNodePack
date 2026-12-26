"""H3 two-pass nodes that work without the Video Builder: the chunked second pass and the model unload before decode."""

from contextlib import nullcontext
import importlib
import os

import comfy.model_management
import folder_paths
import nodes
from safetensors import safe_open
import torch
from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel

from .h3_standalone_pass2_core import run_chunks


if "latent_upscale_models" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("latent_upscale_models", os.path.join(folder_paths.models_dir, "latent_upscale_models"))


class AnyType(str):
    def __ne__(self, other):
        return False


any_typ = AnyType("*")


class _LearnedUpscaler:
    def upscale(self, latent: dict, settings: dict, scale: float) -> tuple:
        backend = nodes.NODE_CLASS_MAPPINGS.get("MinimaxH3LatentUpscalerNode3D")
        if backend is None:
            raise RuntimeError("Install LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler for the learned upscale.")
        return backend().run(latent, settings["path"], scale, settings["device"], settings["precision"])


class _CoreUpscaler:
    """ComfyUI's own H3 latent upscaler. It loads through model management, so the H3 model is offloaded from VRAM
    when the upscale needs the room."""

    def upscale(self, latent: dict, settings: dict, scale: float) -> tuple:
        if "model" not in settings:
            settings["model"] = LatentUpscaleModelLoader.execute(settings["name"]).result[0]
        video = latent["samples"]
        width, height = round(video.shape[-1] * scale) * 16, round(video.shape[-2] * scale) * 16
        return MiniMaxH3LatentUpscaleWithModel.execute(settings["model"], latent, width, height).result


class _CausalUpscaler:
    """The H3-Causal-Upsampler pack. Its own node only does fixed scales, so this calls its model for any scale."""

    def upscale(self, latent: dict, settings: dict, scale: float) -> tuple:
        mm = comfy.model_management
        if "model" not in settings:
            node = nodes.NODE_CLASS_MAPPINGS.get("H3CausalUpsampler")
            if node is None:
                raise RuntimeError("This upscaler file needs the H3-Causal-Upsampler node pack: "
                                   "https://github.com/WillWu111/H3-Causal-Upsampler")
            settings["model"] = importlib.import_module(node.__module__ + ".h3_causal").load_model(settings["path"])
        model, video = settings["model"], latent["samples"]
        device = mm.get_torch_device() if settings["device"] == "cuda" else torch.device("cpu")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[settings["precision"]]
        if device.type != "cpu":
            mm.free_memory(mm.module_size(model) + mm.minimum_inference_memory(), device)
        size = (round(video.shape[-2] * scale), round(video.shape[-1] * scale))
        history, pieces = (None,) * model.temporal_calls, []
        try:
            model.to(device)
            with torch.no_grad(), nullcontext() if dtype == torch.float32 else torch.autocast(device.type, dtype=dtype):
                for chunk in video.split(5, dim=2):
                    piece, history = model._run(chunk.to(device=device, dtype=dtype).contiguous(), size, 1, iter(history))
                    pieces.append(piece.to(device="cpu", dtype=video.dtype))
        finally:
            model.to("cpu")
            mm.soft_empty_cache()
        return ({"samples": torch.cat(pieces, dim=2)},)


class _KeepSize:
    def upscale(self, latent: dict, settings: dict, scale: float) -> tuple:
        return (latent,)


def registered_name(name: str) -> str:
    """The installed file for a name from a shared workflow: the other system's slashes, or another subfolder."""
    installed = folder_paths.get_filename_list("latent_upscale_models")
    wanted = str(name).replace("\\", "/").lower()
    for other in installed:
        if other.replace("\\", "/").lower() == wanted:
            return other
    if "/" not in wanted:
        for other in installed:
            if other.replace("\\", "/").lower().endswith("/" + wanted):
                return other
    raise ValueError(f"{name} is not in models/latent_upscale_models. Download it or select an installed upscaler.")


def pick_upscaler(path: str) -> object:
    """The code that belongs to this checkpoint. Reads only the names of its weights."""
    if path.lower().endswith((".safetensors", ".sft")):
        with safe_open(path, framework="pt", device="cpu") as weights:
            if "temporal_blocks.0.dwconv.weight" in weights.keys():
                return _CausalUpscaler()
    return _LearnedUpscaler() if "MinimaxH3LatentUpscalerNode3D" in nodes.NODE_CLASS_MAPPINGS else _CoreUpscaler()


class VRGDG_H3StandalonePass2:
    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {"required": {
            "latent": ("LATENT",),
            "model": ("MODEL",),
            "conditioning": ("CONDITIONING",),
            "sampler": ("SAMPLER",),
            "sigmas": ("SIGMAS",),
            "upscale_model_name": (folder_paths.get_filename_list("latent_upscale_models"),),
            "device": (["cuda", "cpu"],),
            "precision": (["bf16", "fp16", "fp32"],),
            "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.1}),
            "chunk_seconds": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 120.0, "step": 0.1}),
            "overlap_seconds": ("FLOAT", {"default": 1.6, "min": 0.0, "max": 30.0, "step": 0.1}),
            "overlap_mode": (["locked", "crossfade"],),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                              "control_after_generate": True}),
            "tail_trim_seconds": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 10.0, "step": 0.1}),
            "max_window_tokens": ("INT", {"default": 0, "min": 0, "max": 2000000, "step": 1000}),
            "upscale": (["per_window", "whole_clip"],),
        }, "optional": {
            "upscaler_backend": (["auto", "lbh", "comfy_core"], {"default": "auto", "tooltip":
                "auto: looks at the file. The causal upsampler runs with the H3-Causal-Upsampler pack, any other file with "
                "the Comfyui_Minimax_h3_latent_Upscaler pack or, without that pack, ComfyUI's own H3 upscaler. "
                "lbh: always the Comfyui_Minimax_h3_latent_Upscaler pack. comfy_core: always ComfyUI's own H3 upscaler, "
                "which offloads the H3 model from VRAM when the upscale needs the room."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("refined_av_latent", "chunk_report")
    FUNCTION = "sample"
    CATEGORY = "VRGDG/MiniMax H3"
    DESCRIPTION = "H3 pass two in overlapping windows with the Builder's window planning, overlap and tail trimming. No Builder required. Scale 1 refines at the same size."

    @classmethod
    def VALIDATE_INPUTS(cls, upscale_model_name: str) -> object:
        # A workflow saved on Windows names a file in a subfolder with a backslash, on Linux with a slash.
        try:
            registered_name(upscale_model_name)
        except ValueError as exc:
            return str(exc)
        return True

    def sample(self, latent: dict, model: object, conditioning: list, sampler: object,
               sigmas: object, upscale_model_name: str, device: str, precision: str,
               scale: float, chunk_seconds: float, overlap_seconds: float, overlap_mode: str,
               seed: int, tail_trim_seconds: float, max_window_tokens: int, upscale: str,
               upscaler_backend: str = "auto") -> tuple:
        if device not in ("cuda", "cpu") or precision not in ("bf16", "fp16", "fp32"):
            raise ValueError("Select a supported upscaler device and precision.")
        name = registered_name(upscale_model_name)
        path = folder_paths.get_full_path_or_raise("latent_upscale_models", name)
        settings = {"name": name, "path": path, "device": device, "precision": precision}
        if abs(scale - 1) < 1e-6:
            upscaler = _KeepSize()
        elif upscaler_backend == "auto":
            upscaler = pick_upscaler(path)
        else:
            upscaler = _CoreUpscaler() if upscaler_backend == "comfy_core" else _LearnedUpscaler()
        return run_chunks(latent, model, conditioning, settings, upscaler, sampler, sigmas,
                          scale, chunk_seconds, overlap_seconds, overlap_mode, seed,
                          tail_trim_seconds=tail_trim_seconds, max_window_tokens=max_window_tokens,
                          upscale_mode=upscale)


class VRGDG_H3StandaloneUnloadModels:
    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {"required": {"value": (any_typ,)}}

    RETURN_TYPES = (any_typ,)
    FUNCTION = "unload"
    CATEGORY = "VRGDG/MiniMax H3"
    DESCRIPTION = "Offloads resident models from VRAM after the last pass, before the final video VAE decode."

    @classmethod
    def IS_CHANGED(cls, **kwargs) -> float:
        # A cached sampler output can be decoded again; the unload must still run before that decode.
        return float("nan")

    def unload(self, value: object) -> tuple:
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return (value,)


NODE_CLASS_MAPPINGS = {
    "VRGDG_H3StandalonePass2": VRGDG_H3StandalonePass2,
    "VRGDG_H3StandaloneUnloadModels": VRGDG_H3StandaloneUnloadModels,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDG_H3StandalonePass2": "H3 Chunked Pass 2 - Standalone (VRGDG)",
    "VRGDG_H3StandaloneUnloadModels": "H3 Unload Models Before Decode (VRGDG)",
}
