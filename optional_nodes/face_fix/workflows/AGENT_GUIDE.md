# Face Fix H3 workflows and API

> Making a new MiniMax H3 scene from pictures, a song and a prompt? Use [2 Pass + Face Fix HQ](VRGDG_H3_2Pass_FaceFix_HQ.json) or [LowVRAM](VRGDG_H3_2Pass_FaceFix_LowVRAM.json). Their notes explain everything. This page is about repairing videos you already have.

Use **Easy** for short clips and guide review. Use **Long** for automatic batching with one final video. Both use a single reference portrait, H3 Image guides and LTX 2.5. Only the LTX render is composited over the tracked face.

## Setup

Install VRGDG CustomNodePack with its requirements, ComfyUI-LTXVideo, ComfyUI-KJNodes and ComfyUI-VideoHelperSuite. Use ComfyUI with built-in MiniMax H3 Image and Load Video support. Check the **START HERE** note in either canvas for the model filenames, download links and face landmark model path. Restart ComfyUI after installation. Both graphs work independently of the Video Builder.

**Missing node #5359** (`VRGDGFaceFixOptionalLora`) means the running ComfyUI has not registered the standalone LoRA node. The workflow needs that node even when LoRA is off. Registry 1.0.0 predates H3. Use the workflows and node code from the same revision. If Manager only offers 1.0.0, use the [manual installation instructions](../../../README.md#manual-installation). Keep one installation of the pack. Restart ComfyUI and refresh the browser after updating. If the node is still missing, look for import errors for `optional_nodes/face_fix` in the startup log.

To check both workflows with ComfyUI running, run the following from this repository's root. The script uses standard Python modules and checks registration and Face Fix input names. It reads no video or portrait and queues no render. Use `--port 8190` if your local server uses port 8190.

```sh
python optional_nodes/face_fix/check_setup.py
```

For the UI, open the JSON without the `_API` suffix. For automation, load the matching `_API.json` as the prompt object. Replace the empty video and image fields as described below. Submit it to ComfyUI with `POST /prompt` and a body containing the `prompt` object. Keep the same client ID to follow requeues. Check execution errors as well as completed outputs. The API files use different video inputs because Easy accepts a VHS file path and Long uses the core Load Video node.

H3 Image generates guides at **2048 × 2048** by default. Set **size** on the H3 settings node (API field `5403.inputs.size`) to `4096` to use the previous resolution. Easy and Long keep their **512 × 512** LTX face crops.

## Which faces get repaired

With **Far faces** and a reliable track, the base repair strength is full up to 7% of frame width and decreases linearly to zero at 9%. The feather setting softens the outer edge independently. A blurry close-up may still be skipped.

### Faces at the frame edge

With `stabilize_tracking` enabled, Easy and Long measure clearance from the detected face to all four edges of the original video. A padded crop can touch the edge and still receive full repair. When the detected face itself gets too close, the workflow fades back to the original, skips unsafe guides and brings the repair back as the face returns. A frame with a partially visible face can therefore look softer. The guide schedule stays the same.

The tracker smooths changes in repair strength over up to five frames within a shot. It also checks for sudden changes in face size when the scene changes. It keeps the original frame on both sides of a detected cut and allows six frames for the repair to taper in either direction. Frames with no repair stay out of the guide list. If all scheduled guides are excluded, Easy reports that no anchors qualify and Long passes the batch through.

### Distance fades in both directions

Easy and Long set `5330.inputs.extra_fade_frames` to 14. At 24 fps, this extends the transition by about 0.58 seconds on the close-up side of the cutoff. As the face approaches, the repair fades out later. As it moves away, the repair starts fading in earlier. Only the current LTX frame is blended into the source. This applies to Face only and both Wide face modes.

The extension requires a continuous verified track and enough consecutive close-up frames within the current batch. A cut, skipped frame, tracking gap or brief crossing can prevent the extension. Blending different face shapes for longer can make a double edge more visible.

### LTX guidance in both directions

With LTX 2.5 and input audio, Easy and Long use the following settings on node `5404`. The source strength changes in eight-frame LTX blocks after the initial frame. H3 strength changes only at existing guide positions. Video-only mode and clips without input audio use the original sampler.

| Setting | Easy and Long | Effect |
| --- | --- | --- |
| `closeup_ramp_frames` | 32 | Maximum transition length on the far side of the nearest guide. |
| `closeup_hold_frames` | 14 | Hold the targets on the close-up side. Match `extra_fade_frames`. |
| `closeup_source_strength` | 0.60 | Raise source guidance from 0.30 to 0.60 as the face approaches. |
| `closeup_guide_strength` | 0.15 | Lower image guidance from 0.50 to 0.15 as the face approaches. |

When the face moves away, the first eligible guide starts at 0.15. Image guidance returns toward 0.50 as source guidance falls toward 0.30. Short tracks can shorten the ramp. For a rapid turnaround, the stronger close-up bias wins wherever the two ramps overlap.

For opacity only, set `closeup_ramp_frames` to 0. For the original distance timing too, set `extra_fade_frames` to 0. The standalone node defaults remain 0 for both settings.

## Keeping facial jewelry

If the performer wears facial jewelry, add it to the H3 prompt before queuing (`5403.inputs.prompt`). A blurred face may hide small details even when the portrait shows them. Name the pieces, their size, material and placement. Only describe jewelry visible in the reference. For example, “Match the tiny silver stud on her right nostril and the silver horseshoe septum ring with two ball tips in Picture 2. Keep their scale and placement when visible.”

Use **Preview all anchors** in Easy to check the result. For a single missed detail, copy the full prompt, add the specific correction, and put it in `frame_prompts` under the source frame number as a JSON string. This replaces the whole prompt for that frame. Keep the override for the render. The preview index counts eligible guides from zero and can differ from the frame number. In Long, frame numbers restart in each overlapping batch. Use the main prompt for jewelry throughout the video.

## H3 Long

For a long edit with one main performer, open [H3 Long](VRGDG_FaceFix_H3_Long.json) after restarting ComfyUI. Upload the video and portrait in group 01. Leave the cap at **0** for the entire video. Press **Queue once** and keep ComfyUI running. The VHS batch manager queues the next pass automatically. Group 03 shows the finished MP4 under `output/FaceFix/Long/`. Use Easy on a short clip for guide previews and comparisons.

- Group 02 defaults to **128 new frames per batch**. Use **64** or **32** to reduce peak memory, especially for high resolution footage. Keep the batch size a multiple of 16. A 3-minute video at 24 fps takes 34 passes at 128. This still requires H3 and LTX processing for eligible frames.
- **Far faces** leaves closer views alone. Change the distance setting for larger faces. Sections without an eligible guide pass through. The portrait stays the same across cuts. Split scenes with different performers before processing. Use constant frame rate footage for audio sync.
- Each pass reads the next batch with VHS and keeps the previous 32 source frames for context. It splits the overlap at the midpoint, emitting each frame once. LTX uses its own shorter windows, input audio aligned by frame number, and a trimmed lead-in. The H3 stills only guide LTX. Group 06 defaults to **Wide face + smoothing**. The overlap helps continuity but does not guarantee invisible joins.
- VHS writes one continuous video and adds the source soundtrack on the final pass. The audio track stays in system memory. Videos without audio use video-only sampling. The writer needs an uninterrupted run. If interrupted, queue again from the beginning. Matching H3 guides can be reused from the local cache.

For a quick check across a batch boundary, use a clip with at least 160 frames. Set the cap to **160** and keep the batch size at **128**. Reset the cap to **0** before processing the full video.

The [Long API graph](VRGDG_FaceFix_H3_Long_API.json) uses `5309.inputs.file` and `5408.inputs.image` for the video and portrait filenames in the ComfyUI input folder. Set `5312.inputs.frames_per_batch` and `5412.inputs.frame_load_cap` as needed. Submit once with `extra_data.extra_pnginfo.workflow.extra.VHS_KeepIntermediate` set to `false` to discard the intermediate silent copy. Each pass has a new prompt ID. An `unfinished_batch` response from 5331 is progress. Watch the requeued prompts until 5331 returns the final video in `gifs`. Keep the VHS batch manager and writer linked and leave requeue handling to VHS.

## H3 Easy

For one person and one portrait, open [H3 Easy](VRGDG_FaceFix_H3_Easy.json). Choose the video and the portrait in group 01. Leave **Repair video** selected and press **Queue**. Group 03 shows the final video. Group 04 shows both comparisons. Files go under `output/FaceFix/H3/`. The lower row contains optional settings. Switch the blend on 5330 from **Wide face + smoothing** to **Wide face** to disable temporal smoothing without changing the 36% fade.

The [Easy API graph](VRGDG_FaceFix_H3_Easy_API.json) uses `5309.inputs.video` for a video path and `5408.inputs.image` for the uploaded portrait filename. Set `5401.inputs.run_mode` to `Preview all anchors` for review or `Repair video` for a full run. Easy uses H3 Image and LTX 2.5 locally.

No fixed input duration is required. Leave `frame_load_cap` at 0 for the whole clip. The tracker pads to an LTX-compatible length, the lead-in adds eight frames, and the compositor removes both before export. Long clips and high resolutions use more system memory because the source and comparison frames are held in batches. Split long edits at shot boundaries and choose a reference for each performer. The default distance setting targets far faces. Use **All detected faces** on 5370 if the subject is closer. At least one eligible face must be detected.
