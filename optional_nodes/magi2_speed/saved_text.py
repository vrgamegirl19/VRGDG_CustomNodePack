"""Save and reuse what the MAGI-2 text encoder makes.

Four savings. The first three give the numbers the encoder gave the first time; the fourth does the
same math another way and differs only in rounding:

1. A finished prompt is saved to disk and loaded back, also after a restart.
2. What the encoder saw in each reference picture or video is saved to disk, so a new prompt
   with the same pictures does not read them again.
3. The prepared encoder stays ready between prompts (about 1.3 GB of RAM).
4. Reference pictures are cut into patches with a matrix product. PyTorch 2.9 runs the original
   Conv3d in bfloat16 about 20 ms per patch, which is minutes for one large picture.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors.torch import load_file, save_file

TAG = "[VRGDG MAGI2 Speed]"
FORMAT = 1
# MAGI-2 files that decide what the encoder returns: a change in one of them makes new saves.
CODE_FILES = (
    "qwen_w4a8.py",
    "w4a8_ops.py",
    "prompt_format.py",
    "native/text_encoder.py",
    "native/references.py",
)

_kept: dict[str, Any] = {"id": None, "encoder": None}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def file_hash(path: str | Path) -> str:
    """Hash of a file's content."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def _stamp(path: Path) -> list:
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns]


def encoder_id(te_path: Path, tok_dir: Path, backend_dir: Path) -> str:
    """Identifies the encoder file, its tokenizer and the code that runs it."""
    import transformers

    return _digest({
        "format": FORMAT,
        "encoder": _stamp(Path(te_path)),
        "tokenizer": [_stamp(p) for p in sorted(Path(tok_dir).iterdir()) if p.is_file()],
        "code": [[n, file_hash(backend_dir / n)] for n in CODE_FILES if (backend_dir / n).is_file()],
        "transformers": transformers.__version__,
    })


def reference_id(groups: list[dict]) -> list:
    """What the encoder uses of each reference. It sees pictures and videos; for a standalone
    audio it only gets a placeholder, so another song does not need a new encode."""
    out = []
    for group in groups:
        if "image_path" in group:
            out.append(["image", file_hash(group["image_path"])])
        elif "video_path" in group:
            out.append(["video", file_hash(group["video_path"])])
        else:
            out.append(["audio"])
    return out


def load_saved(path: Path) -> torch.Tensor | None:
    """The saved tensor, or None when there is no usable save."""
    if not path.is_file():
        return None
    try:
        value = load_file(str(path))["value"]
        if value.numel() == 0 or not torch.isfinite(value).all():
            raise ValueError("empty or not finite")
        return value
    except Exception as exc:
        print(f"{TAG} Ignoring an unreadable save ({path.name}): {exc}", flush=True)
        return None


def save_tensor(path: Path, value: torch.Tensor) -> None:
    """Write to a temporary name first, so a stopped run never leaves half a file."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"value": value.detach().cpu().contiguous().clone()}, str(tmp))
        os.replace(tmp, path)
    except Exception as exc:
        print(f"{TAG} Could not save {path.name}: {exc}", flush=True)
        tmp.unlink(missing_ok=True)


def fast_patches(model) -> bool:
    """Replace the picture patch Conv3d by the matrix product it equals. False when it does not apply."""
    embed = getattr(getattr(model, "visual", None), "patch_embed", None)
    proj = getattr(embed, "proj", None)
    if not isinstance(proj, torch.nn.Conv3d):
        return False
    if (proj.stride != proj.kernel_size or proj.groups != 1 or any(proj.dilation[i] != 1 for i in range(3))
            or proj.padding != (0, 0, 0)):
        return False
    size = proj.in_channels * proj.kernel_size[0] * proj.kernel_size[1] * proj.kernel_size[2]

    def _forward(hidden_states: torch.Tensor) -> torch.Tensor:
        weight, bias = proj.weight, proj.bias  # read at every call: they are loaded just before it
        out = torch.nn.functional.linear(
            hidden_states.reshape(-1, size).to(weight.device, weight.dtype).float(),
            weight.reshape(proj.out_channels, size).float(),
            None if bias is None else bias.float(),
        )
        return out.to(weight.dtype)

    embed.forward = _forward
    return True


def _remember_pictures(encoder, enc_id: str, folder: Path) -> None:
    """Wrap the encoder's picture and video readers with a saved copy of their result."""
    encoder.vrgdg_seen = {"seconds": 0.0, "read": 0, "saved": 0, "use": True}

    def _wrap(name: str) -> None:
        original = getattr(encoder.model, name)

        def _features(pixels, grid, **kwargs):
            seen = encoder.vrgdg_seen
            raw = pixels.detach().cpu().contiguous()
            h = hashlib.sha256(f"{enc_id}|{name}|{raw.dtype}|{list(raw.shape)}|{grid.tolist()}".encode())
            h.update(raw.view(torch.uint8).numpy())
            path = folder / "pictures" / f"{h.hexdigest()}.safetensors"
            value = load_saved(path) if seen["use"] else None
            if value is not None:
                seen["saved"] += 1
                return SimpleNamespace(pooler_output=[value.to(pixels.device)])
            t0 = time.perf_counter()
            result = original(pixels, grid, **kwargs)
            save_tensor(path, result.pooler_output[0])
            seen["seconds"] += time.perf_counter() - t0
            seen["read"] += 1
            return result

        setattr(encoder.model, name, _features)

    _wrap("get_image_features")
    _wrap("get_video_features")


def drop_kept_encoder() -> None:
    """Free the encoder kept between prompts."""
    encoder = _kept["encoder"]
    _kept.update(id=None, encoder=None)
    if encoder is not None:
        encoder.close()


def _ready_encoder(pipeline, te_path: Path, tok_dir: Path, device, enc_id: str, folder: Path):
    """The encoder kept from the last prompt, or a new one."""
    if _kept["id"] != enc_id:
        drop_kept_encoder()
        encoder = pipeline.W4A8JointTextEncoder(
            qwen_w4a8_path=te_path, tokenizer_dir=tok_dir, device=device, stream_layers=True
        )
        if not fast_patches(encoder.model):
            print(f"{TAG} Fast picture reading does not fit this encoder and stays off.", flush=True)
        _remember_pictures(encoder, enc_id, folder)
        _kept.update(id=enc_id, encoder=encoder)
    return _kept["encoder"]


def encode_saved(
    package: str,
    te_path: Path,
    prompt: str,
    code_dir: Path,
    folder: Path,
    tokenizer_dir: str = "",
    groups: list[dict] | None = None,
    keep_ready: bool = True,
    encode_again: bool = False,
) -> dict:
    """Same result as MAGI-2's own ``encode_text``, reusing saved work where it can."""
    pipeline = importlib.import_module(f"{package}.backend.pipeline")
    t0 = time.perf_counter()

    pipeline.ensure_magi2_imports(code_dir)
    prompt, _ = pipeline.maybe_render_enhancer_json(prompt)
    parsed: list[dict] = []
    if groups:
        parsed = importlib.import_module(f"{package}.backend.native.references").parse_groups(groups)
        prompt = pipeline.normalize_r2v_tags(prompt)

    tok_dir = Path(pipeline.find_tokenizer_dir(te_path, code_dir, tokenizer_dir))
    enc_id = encoder_id(te_path, tok_dir, Path(pipeline.__file__).parent)
    name = _digest({"encoder": enc_id, "prompt": prompt, "references": reference_id(parsed)})
    path = folder / "prompts" / f"{name}.safetensors"

    text = None if encode_again else load_saved(path)
    if text is not None:
        print(f"{TAG} Prompt loaded from its save in {time.perf_counter() - t0:.1f}s, "
              "text encoder not needed.", flush=True)
        return {"text": text, "prompt": prompt}

    device = pipeline.get_device()
    pipeline.free_memory(device, unload_models=True)

    t1 = time.perf_counter()
    encoder = _ready_encoder(pipeline, te_path, tok_dir, device, enc_id, folder)
    t2 = time.perf_counter()

    done = False
    try:
        encoder.vrgdg_seen = seen = {"seconds": 0.0, "read": 0, "saved": 0, "use": not encode_again}
        # Positions left by an earlier prompt with pictures would shift a prompt without them.
        encoder.model.rope_deltas = None
        text = encoder.encode(prompt, parsed).detach().cpu()
        done = True
    finally:
        # A stopped or failed encode can leave layers half loaded: start clean next time.
        if not done or not keep_ready:
            drop_kept_encoder()
        pipeline.free_memory(device, unload_models=False)
    t3 = time.perf_counter()

    save_tensor(path, text)
    print(
        f"{TAG} Prompt encoded in {t3 - t0:.1f}s: preparing {t2 - t1:.1f}s, "
        f"pictures {seen['seconds']:.1f}s ({seen['read']} read, {seen['saved']} from saves), "
        f"prompt {t3 - t2 - seen['seconds']:.1f}s. Saved for next time.",
        flush=True,
    )
    return {"text": text, "prompt": prompt}
