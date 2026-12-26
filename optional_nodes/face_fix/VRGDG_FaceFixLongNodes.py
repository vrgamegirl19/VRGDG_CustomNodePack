"""Streaming H3 Face Fix. VHS owns the decoder, requeue loop and single encoder."""

from .VRGDG_FaceFixH3Nodes import CATEGORY, FULL, VRGDGFaceFixH3Guides


OVERLAP = 32
DISTANCES = ["Far faces (recommended)", "Very far faces only", "Far and medium faces", "All detected faces"]


def _soundtrack(audio):
    if audio is None:
        return None
    try:
        wave = audio["waveform"]
        if wave is not None and wave.shape[-1]:
            return {"waveform": wave, "sample_rate": audio["sample_rate"]}
    except Exception as exc:
        # VHS exposes even silent videos as a lazy ffmpeg audio mapping.
        if "does not contain any stream" not in str(exc) and "no audio" not in str(exc).lower():
            raise RuntimeError("Cannot read the source soundtrack. Check the audio format in VHS.") from exc
    return None


def _window(images, fps, manager, index, audio):
    import torch

    stride = manager.frames_per_batch
    if stride < OVERLAP or stride % 16:
        raise ValueError("Use at least 32 frames per batch in multiples of 16, for example 64 or 128.")
    if not 0 < len(images) <= stride or not fps > 0:
        raise ValueError("Face Fix needs a nonempty VHS batch with a positive frame rate.")
    if index == 0:
        state = dict(index=0, cursor=0, tail=None, fps=fps, audio=_soundtrack(audio))
    else:
        state = getattr(manager, "_vrgdg_face_fix", None)
        if not state or state["index"] != index or fps != state["fps"]:
            raise RuntimeError("Face Fix batches arrived out of order. Queue a fresh run from the start.")

    # The join lies halfway through the shared context. Do not dissolve two
    # different lip positions together. Only one pass owns each output frame.
    tail = state["tail"]
    start = state["cursor"] - (len(tail) if tail is not None else 0)
    stop = state["cursor"] + len(images)
    work = torch.cat((tail.to(images), images)) if tail is not None else images
    final = manager.has_closed_inputs
    if not final and len(images) != stride:
        raise RuntimeError("VHS returned an incomplete batch before EOF. Check the loader format.")
    begin = OVERLAP // 2 if index else 0
    end = len(work) if final else len(work) - OVERLAP // 2
    track = state["audio"]
    segment = None
    if track is not None:
        rate = track["sample_rate"]
        # Absolute sample boundaries avoid cumulative drift at fractional FPS.
        left, right = round(start * rate / fps), round(stop * rate / fps)
        segment = dict(track, waveform=track["waveform"][..., left:right])
    if final:
        manager._vrgdg_face_fix = None
    else:
        state.update(index=index + 1, cursor=stop, tail=images[-OVERLAP:].detach().cpu().clone())
        manager._vrgdg_face_fix = state
    print(f"[Face Fix Long] Batch {index + 1}, source {start}..{stop - 1}, writing {start + begin}..{start + end - 1}")
    return dict(source=work, begin=begin, end=end, active=False), segment, track if final else None


class VRGDGFaceFixLongWindow:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("VRGDG_FACE_FIX_WINDOW", "IMAGE", "IMAGE", "VRGDG_FACE_FIX_CONTEXT",
                    "STRING", "AUDIO", "FLOAT", "AUDIO")
    RETURN_NAMES = ("window", "crops", "anchors", "context", "indices", "batch_audio", "fps", "soundtrack")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",), "meta_batch": ("VHS_BatchManager",),
            "repair_distance": (DISTANCES, {"default": DISTANCES[0]}),
            "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": 2147483647,
                                       "tooltip": "Set to zero for the whole video."}),
        }, "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def prepare(self, video, meta_batch, repair_distance, frame_load_cap, prompt, unique_id):
        from nodes import NODE_CLASS_MAPPINGS as registry

        # VHS resets the writer (including unique_id) at EOF. ComfyUI may
        # reuse that same manager object on a subsequent manual Queue.
        manager_id = str(prompt[unique_id]["inputs"]["meta_batch"][0])
        index = int(prompt[manager_id]["inputs"].get("requeue", 0))
        if not index:
            if meta_batch.inputs or meta_batch.outputs or meta_batch.has_closed_inputs:
                meta_batch.reset()
            meta_batch.unique_id = manager_id
            meta_batch._vrgdg_face_fix = None
        path = video.get_stream_source()
        if not isinstance(path, str):
            raise ValueError("Connect Load Video directly to Face Fix Long so VHS can stream the file.")
        # Keep VHS's lazy audio mapping out of the executor's cache traversal.
        # Otherwise ComfyUI can decode the entire track on every pass, and
        # videos with no audio can fail before the first window is reached.
        images, _, audio, video_info = registry["VHS_LoadVideoPath"]().load_video(
            video=path, force_rate=0, custom_width=0, custom_height=0, frame_load_cap=frame_load_cap,
            skip_first_frames=0, select_every_nth=1, format="AnimateDiff",
            meta_batch=meta_batch, unique_id=unique_id)
        fps = float(video_info["loaded_fps"])
        window, segment, track = _window(images, fps, meta_batch, index, audio)
        unchanged = (window, None, None, None, "", segment, fps, track)
        try:
            crops, anchors, _, _, ctx = registry["VRGDGFaceFixPrepareShotAware"]().prepare(
                window["source"], detection_confidence=0.4, crop_padding=0.30, minimum_face_pixels=12,
                rotation_assist="Off (fastest)", repair_distance=repair_distance, custom_distance_threshold=9,
                anchor_interval="16 frames (recommended)", short_gap_tracking=2, cut_sensitivity=0.21,
                crop_smoothing=0.30, crop_size=512, stabilize_tracking=True)
        except ValueError as exc:
            if not str(exc).startswith(("No face was detected in the video.", "No fresh face detections were found")):
                raise
            return unchanged

        entries = ctx["entries"]
        keep = [i for i, frame in enumerate(ctx["anchor_indices"])
                if entries[frame]["box"] and entries[frame]["strength"] > 0]
        if not keep or not any(e["box"] and e["strength"] > 0 for e in entries[window["begin"]:window["end"]]):
            return unchanged
        # The tracker adds an end anchor for short clips. Internal boundaries
        # already have context on both sides and need no extra end guide.
        if not meta_batch.has_closed_inputs and len(keep) > 1 and ctx["anchor_indices"][keep[-1]] == len(entries) - 1:
            keep.pop()
        indices = [ctx["anchor_indices"][i] for i in keep]
        positions = registry["VRGDGFaceFixLTXInputs"]._safe_indices(
            [i + ctx["ltx_frame_offset"] for i in indices], ctx["frame_count"])
        window["active"] = True
        return (window, crops, anchors[keep], dict(ctx, fps=fps, anchor_indices=indices),
                ",".join(map(str, positions)), segment, fps, track)


class VRGDGFaceFixLongGuides:
    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("IMAGE", "VRGDG_FACE_LTX_MODELS")
    RETURN_NAMES = ("guides", "ltx_models")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"anchors": ("IMAGE",), "face_fix_context": ("VRGDG_FACE_FIX_CONTEXT",),
                             "portrait": ("IMAGE",)}, "optional": {"h3_settings": ("VRGDG_FACE_H3_SETTINGS",)}}

    def prepare(self, anchors, face_fix_context, portrait, h3_settings=None):
        guides, _, models, _ = VRGDGFaceFixH3Guides().prepare(
            anchors, face_fix_context, portrait, FULL, 0, h3_settings=h3_settings)
        return guides, models


class VRGDGFaceFixLongEmit:
    CATEGORY = CATEGORY
    FUNCTION = "emit"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames_to_write",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"window": ("VRGDG_FACE_FIX_WINDOW",), "repaired": ("IMAGE", {"lazy": True})}}

    def check_lazy_status(self, window, repaired=None):
        return ["repaired"] if window["active"] and repaired is None else []

    def emit(self, window, repaired=None):
        frames = repaired if window["active"] else window["source"]
        if frames is None or frames.shape != window["source"].shape:
            raise ValueError("The composite must match the full source window before trimming.")
        return (frames[window["begin"]:window["end"]],)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    VRGDGFaceFixLongWindow, VRGDGFaceFixLongGuides, VRGDGFaceFixLongEmit,
)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VRGDGFaceFixLongWindow": "Face Fix Long • Track Batch and Align Audio",
    "VRGDGFaceFixLongGuides": "Face Fix Long • H3 Portrait Guides",
    "VRGDGFaceFixLongEmit": "Face Fix Long • Trim Overlap",
}
