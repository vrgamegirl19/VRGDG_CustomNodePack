# Face Fix H3 workflows and API

Use **Easy** for short clips and guide review. Use **Long** for automatic batching with one final video. Both use a single reference portrait, H3 Image guides and LTX 2.5. Only the LTX render is composited over the tracked face.

## Setup

Install VRGDG CustomNodePack with its requirements, ComfyUI-LTXVideo, ComfyUI-KJNodes and ComfyUI-VideoHelperSuite. Use ComfyUI with built-in MiniMax H3 Image and Load Video support. Check the **START HERE** note in either canvas for the model filenames, download links and face landmark model path. Restart ComfyUI after installation. Both graphs work independently of the Video Builder.

For the UI, open the JSON without the `_API` suffix. For automation, load the matching `_API.json` as the prompt object. Replace the empty video and image fields as described below. Submit it to ComfyUI with `POST /prompt` and a body containing the `prompt` object. Keep the same client ID to follow requeues. Check execution errors as well as completed outputs. The API files use different video inputs because Easy accepts a VHS file path and Long uses the core Load Video node.

H3 Image generates guides at **2048 × 2048** by default. Set **size** on the H3 settings node (API field `5403.inputs.size`) to `4096` to use the previous resolution. Easy and Long keep their **512 × 512** LTX face crops.

## Which faces get repaired

With **Far faces** and a reliable track, the face receives the full repair up to 7% of the frame width. The repair fades linearly to zero at 9%. At 8%, the repair and the original contribute equally in the face center. Larger faces keep their original pixels. This applies to Face only, Wide face and Wide face + smoothing. The feather setting separately softens the outer edge of the mask. The distance setting follows face size, so a blurry close-up may still be skipped.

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
