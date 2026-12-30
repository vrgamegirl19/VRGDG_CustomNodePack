"""ComfyUI bindings. The work is in saved_text.py and fast_loading.py."""

from __future__ import annotations

import importlib
from pathlib import Path


def _magi2_text_encode():
    """MAGI-2's own Text Encode node class, wherever that pack is installed."""
    import nodes as comfy_nodes

    cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("MAGI2W4A8TextEncode")
    if cls is None:
        raise RuntimeError("Install and enable the MAGI-2-ComfyUI nodes first: this node uses their text encoder.")
    return cls


class VRGDG_MAGI2SavedTextEncode:
    CATEGORY = "MAGI-2/VRGDG"
    RETURN_TYPES = ("MAGI2_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"
    DESCRIPTION = (
        "MAGI-2 Text Encode that remembers its work. A prompt you already used loads from disk, also after a "
        "restart. A new prompt with the same reference pictures skips reading the pictures again."
    )

    @classmethod
    def INPUT_TYPES(cls):
        try:
            base = _magi2_text_encode().INPUT_TYPES()
        except RuntimeError:
            base = {"required": {"text_encoder": (["auto"],), "prompt": ("STRING", {"multiline": True})}}
        return {
            "required": dict(base["required"]),
            "optional": {
                **base.get("optional", {}),
                "keep_ready": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep the text encoder prepared for the next prompt. Uses about 1.3 GB of RAM.",
                }),
                "encode_again": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Ignore the saves and encode from scratch.",
                }),
            },
        }

    def encode(self, text_encoder, prompt, clip=None, references=None, tokenizer_dir="",
               keep_ready=True, encode_again=False):
        import folder_paths

        from .saved_text import encode_saved

        original = _magi2_text_encode()
        magi2 = importlib.import_module(original.__module__)
        te_path = None if clip is not None else Path(magi2.resolve_asset("text_encoder", text_encoder))
        # A CLIP wire or the big BF16 folder goes through MAGI-2's own node, unchanged.
        if te_path is None or not (te_path.is_file() and te_path.suffix.lower() == ".safetensors"):
            return original().encode(text_encoder, prompt, clip=clip, references=references,
                                     tokenizer_dir=tokenizer_dir)
        return (encode_saved(
            package=original.__module__.rpartition(".")[0],
            te_path=te_path,
            prompt=prompt,
            code_dir=magi2.find_magi2_code_dir(),
            folder=Path(folder_paths.get_user_directory()) / "vrgdg_magi2_saves",
            tokenizer_dir=tokenizer_dir,
            groups=references["groups"] if references is not None else None,
            keep_ready=keep_ready,
            encode_again=encode_again,
        ),)


class VRGDG_MAGI2FasterLoading:
    CATEGORY = "MAGI-2/VRGDG"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "Put this right before MAGI-2 Sampler. It lets the SSD load layers while the card is still computing others, "
        "instead of taking turns. The weights and the calculation stay MAGI-2's own."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off = MAGI-2's own loading."}),
            "read_ahead_gb": ("FLOAT", {
                "default": 3.0, "min": 0.5, "max": 16.0, "step": 0.5,
                "tooltip": "RAM for layers that are loaded early. It is taken from the RAM MAGI-2 may use, not added.",
            }),
        }}

    def apply(self, model, enabled, read_ahead_gb):
        from .fast_loading import KEY, install

        model = {k: v for k, v in model.items() if k != KEY}
        if enabled:
            install(_magi2_text_encode().__module__.rpartition(".")[0])
            model[KEY] = float(read_ahead_gb)
        return (model,)


NODE_CLASS_MAPPINGS = {
    "VRGDG_MAGI2FasterLoading": VRGDG_MAGI2FasterLoading,
    "VRGDG_MAGI2SavedTextEncode": VRGDG_MAGI2SavedTextEncode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDG_MAGI2FasterLoading": "MAGI-2 · Faster Loading · VRGDG",
    "VRGDG_MAGI2SavedTextEncode": "MAGI-2 · Text Encode (Saved) · VRGDG",
}
