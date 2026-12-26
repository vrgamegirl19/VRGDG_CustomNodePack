"""Face pass nodes for the MiniMax H3 2 pass workflows: a second refinement that only sees the face, pasted back in.

Order: Find Face Shots -> Face Pass Prompt + Face Pass Latent -> H3 pass 2 at scale 1 -> Paste Faces.
The Video Builder is not needed. All math is in h3_face_pass_core.py.
"""

import hashlib
import os
import re
import urllib.request

import torch

import comfy.utils
from comfy.nested_tensor import NestedTensor
import folder_paths
import nodes

from . import h3_face_pass_core as core

CATEGORY = "VRGDG/MiniMax H3/Face Pass"
PLAN = "VRGDG_H3_FACE_PLAN"
LOG = "[VRGDG H3 Face Pass]"
MASK_FILE = "u2net_human_seg.onnx"
MASK_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/" + MASK_FILE
MASK_SHA256 = "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c"


def _face_detector():
    import cv2

    path = os.path.join(os.path.dirname(__file__), "assets", "face_detection_yunet_2023mar.onnx")
    return {"kind": "yunet", "net": cv2.FaceDetectorYN.create(path, "", (320, 320), .1, .3, 5000)}


def mask_model_path():
    """The person mask model: models/face_fix, the folder rembg uses, or a checked download (168 MB, only once)."""
    target = os.path.join(folder_paths.models_dir, "face_fix", MASK_FILE)
    for path in (target, os.path.join(os.environ.get("U2NET_HOME", os.path.expanduser("~/.u2net")), MASK_FILE)):
        if os.path.isfile(path):
            return path
    os.makedirs(os.path.dirname(target), exist_ok=True)
    print(f"{LOG} Downloading the person mask model (168 MB, only once): {MASK_URL}")
    part, digest = target + ".part", hashlib.sha256()
    try:
        with urllib.request.urlopen(MASK_URL, timeout=60) as response, open(part, "wb") as handle:
            while block := response.read(1 << 20):
                digest.update(block)
                handle.write(block)
        if digest.hexdigest() != MASK_SHA256:
            raise RuntimeError("the downloaded file is not complete")
        os.replace(part, target)
    except Exception as exc:
        if os.path.exists(part):
            os.remove(part)
        raise RuntimeError(f"Could not download the person mask model ({exc}). Download {MASK_URL} yourself and put it in "
                           f"{os.path.dirname(target)}") from exc
    return target


def _mask_net():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 8) // 2))
    return onnxruntime.InferenceSession(mask_model_path(), options, providers=["CPUExecutionProvider"])


def _numbers(text):
    return {int(number) for number in re.findall(r"\d+", text)}


def _to_fix(plan, skip_shots):
    skip = _numbers(skip_shots)
    return [shot for number, shot in enumerate(plan["shots"], 1) if shot["face"] and number not in skip]


class VRGDG_H3FacePassPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pass1_frames": ("IMAGE", {"tooltip": "The decoded pass 1, all frames, not trimmed."}),
            "prompt": ("STRING", {"forceInput": True, "tooltip": "The scene prompt. Its shot times help to find the real cuts."}),
            "face_size": ("INT", {"default": 1024, "min": 512, "max": 1536, "step": 64,
                                  "tooltip": "Size of the enlarged face square H3 works on. 1024 is tested."}),
            "zoom": ("FLOAT", {"default": 2.4, "min": 1.5, "max": 5.0, "step": 0.1,
                               "tooltip": "Side of the square, counted in face heights. 2.4 holds the head, hair and shoulders."}),
            "force_shots": ("STRING", {"default": "", "tooltip": "Shot numbers to repair although the face was hard to find, for example "
                                                                 "3. Only for shots the list calls NO FACE while a face is visible."}),
        }}

    RETURN_TYPES = (PLAN, "IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("face_plan", "face_squares", "shot_list", "check_picture")
    FUNCTION = "plan"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Finds the cuts and the main face of every shot in a finished pass 1, and cuts a smooth, enlarged square "
                   "around it. Follows one person. Shots without a clear face are left alone.")

    def plan(self, pass1_frames, prompt, face_size, zoom, force_shots):
        from .VRGDG_StandaloneFaceFixNodes import _detect

        frames = pass1_frames[..., :3].cpu().float().numpy()
        if len(frames) < 5:
            raise ValueError("Connect the whole decoded pass 1 video.")
        bar = comfy.utils.ProgressBar(len(frames))
        found = core.detect_faces(frames, _detect, _face_detector, lambda done: bar.update_absolute(done))
        plan = core.make_plan(frames, prompt, found, face_size, zoom, _numbers(force_shots))
        squares = torch.empty((len(frames), face_size, face_size, 3), dtype=torch.float32)
        core.cut_squares(plan, frames, squares.numpy())
        text = core.shot_list(plan)
        print(f"{LOG}\n{text}")
        return (plan, squares, text, torch.from_numpy(core.plan_sheet(plan, frames).copy())[None])


class VRGDG_H3FacePassPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "face_plan": (PLAN,),
            "prompt": ("STRING", {"forceInput": True, "tooltip": "The scene prompt of pass 1."}),
            "person": ("STRING", {"default": "woman", "tooltip": "Who it is, in one or two words: woman, man, girl, old man, robot."}),
            "lyric_times": ("BOOLEAN", {"default": True, "tooltip":
                "On: the face pass runs in one piece and reads when each line is sung. Off: it runs in windows, which each "
                "start their own clock at 0, so times would mislead it."}),
            "character": ("STRING", {"default": "", "multiline": True, "tooltip":
                "Optional: age, hair, eyes, jewelry and top, as seen in a close-up. Empty: uses the <Picture 1> line of your prompt."}),
            "place": ("STRING", {"default": "", "tooltip": "Optional: where it is, for example: an old roller rink."}),
            "look": ("STRING", {"default": "live-action footage of a real person, skin with pores, loose strands of hair that swing with every move",
                                "multiline": True, "tooltip": "What the video looks like. Change it for animation."}),
            "shot_notes": ("STRING", {"default": "", "multiline": True, "tooltip":
                "Optional: one line per shot, how the head is seen, for example: in profile, looking to the left. Empty lines are fine."}),
        }, "optional": {
            "character_sheet": ("IMAGE", {"tooltip": "<Picture 1> of the face pass."}),
            "face_closeup": ("IMAGE", {"tooltip": "<Picture 2> of the face pass. Leave it out if you have no close-up picture."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("face_prompt",)
    FUNCTION = "write"
    CATEGORY = CATEGORY
    DESCRIPTION = "Writes the close-up prompt of the face pass from your scene prompt and the shots that are really in the video."

    def write(self, face_plan, prompt, person, lyric_times, character, place, look, shot_notes, character_sheet=None, face_closeup=None):
        pictures = 1 if face_closeup is None else 2
        return (core.face_prompt(face_plan, prompt, person, pictures, character, place, look, shot_notes, lyric_times),)


class VRGDG_H3FacePassLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pass1_latent": ("LATENT", {"tooltip": "The finished pass 1 latent. Only its sound is used."}),
            "face_squares": ("IMAGE",),
            "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
        }}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("face_latent",)
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = "Encodes the face squares and joins them with the locked sound of pass 1, ready for an H3 refinement at scale 1."

    def encode(self, pass1_latent, face_squares, vae):
        samples = pass1_latent["samples"]
        if not getattr(samples, "is_nested", False):
            raise ValueError("Connect the joint video + audio latent of pass 1.")
        old, audio = samples.unbind()
        video = vae.encode(face_squares[..., :3])
        if video.shape[2] != old.shape[2]:
            raise ValueError(f"The face squares give {video.shape[2]} video tokens, pass 1 has {old.shape[2]}. Use all frames of the same pass 1.")
        return ({"samples": NestedTensor((video, audio)),
                 "noise_mask": NestedTensor((torch.ones_like(video), torch.zeros_like(audio)))},)


class VRGDG_H3FacePassPaste:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "face_plan": (PLAN,),
            "normal_frames": ("IMAGE", {"tooltip": "The finished normal pass 2, in its final size."}),
            "skip_shots": ("STRING", {"default": "", "tooltip": "Shot numbers that keep the normal pass 2, for example 2, 5. The numbers "
                                                                "are in the shot list. The face pass is not rendered again for this."}),
        }, "optional": {
            "face_frames": ("IMAGE", {"lazy": True, "tooltip": "The decoded face pass. It is not rendered when no shot needs it."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("fixed_frames", "before_after")
    FUNCTION = "paste"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Shrinks the new face and hair and pastes them over the normal pass 2, for whole shots, without fades. A person mask "
                   "keeps the background of the normal video.")

    def check_lazy_status(self, face_plan, normal_frames, skip_shots, face_frames=None):
        return ["face_frames"] if face_frames is None and _to_fix(face_plan, skip_shots) else []

    def paste(self, face_plan, normal_frames, skip_shots, face_frames=None):
        shots = _to_fix(face_plan, skip_shots)
        if not shots:
            return (normal_frames, normal_frames[:1])
        if face_frames is None:
            raise ValueError("Connect the decoded face pass.")
        normal = normal_frames[..., :3].cpu().float()
        fixed = normal.clone()
        bar = comfy.utils.ProgressBar(sum(shot["z"] - shot["on"] for shot in shots))
        sheet = core.paste_faces(face_plan, normal.numpy(), face_frames[..., :3].cpu().float().numpy(), _mask_net(),
                                 fixed.numpy(), _numbers(skip_shots), lambda done: bar.update_absolute(done))
        return (fixed, torch.from_numpy(sheet)[None])


class VRGDG_H3FinalSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "width": ("INT", {"default": 1920, "min": 64, "max": 8192, "step": 8}),
            "height": ("INT", {"default": 1080, "min": 64, "max": 8192, "step": 8}),
            "method": (["auto", "nvidia_rtx_vsr", "lanczos"], {"tooltip":
                "auto: NVIDIA RTX Video Super Resolution when it is installed (pip install nvidia-vfx), otherwise lanczos."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "resize"
    CATEGORY = CATEGORY
    DESCRIPTION = "Last small step from H3's size to the exact video size, cropped in the middle. Uses ComfyUI-KJNodes."

    def resize(self, image, width, height, method):
        if image.shape[1:3] == (height, width):
            return (image,)
        resizer = nodes.NODE_CLASS_MAPPINGS.get("ImageResizeKJv2")
        if resizer is None:
            raise RuntimeError("Install ComfyUI-KJNodes.")

        def run(name):
            return resizer().resize(image, width, height, "crop", name, 0, "0, 0, 0", "center", None, device="cpu")[0]

        if method == "auto":
            try:
                return (run("nvidia_rtx_vsr"),)
            except Exception as exc:
                print(f"{LOG} RTX Video Super Resolution is not available ({exc}). Using lanczos.")
                method = "lanczos"
        return (run(method),)


NODE_CLASS_MAPPINGS = {
    "VRGDG_H3FacePassPlan": VRGDG_H3FacePassPlan,
    "VRGDG_H3FacePassPrompt": VRGDG_H3FacePassPrompt,
    "VRGDG_H3FacePassLatent": VRGDG_H3FacePassLatent,
    "VRGDG_H3FacePassPaste": VRGDG_H3FacePassPaste,
    "VRGDG_H3FinalSize": VRGDG_H3FinalSize,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDG_H3FacePassPlan": "H3 Face Pass 1 - Find Face Shots (VRGDG)",
    "VRGDG_H3FacePassPrompt": "H3 Face Pass 2 - Close-up Prompt (VRGDG)",
    "VRGDG_H3FacePassLatent": "H3 Face Pass 3 - Face Latent (VRGDG)",
    "VRGDG_H3FacePassPaste": "H3 Face Pass 4 - Paste Faces (VRGDG)",
    "VRGDG_H3FinalSize": "H3 Final Size (VRGDG)",
}
