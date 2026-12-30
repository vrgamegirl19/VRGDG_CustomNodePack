# Changelog

## Unreleased

- Add a [MAGI-2 + MiniMax H3 workflow](optional_nodes/magi2_speed/workflows/VRGDG_MAGI2_H3_Upscale.json) with links to every pack and model, and the two nodes it needs: Smooth Frames, Keep Cuts and Load H3 After MAGI-2.
- Add [MAGI-2 speed nodes](optional_nodes/magi2_speed/README.md) (`magi2_speed`): a text encode node that reads reference pictures in seconds and saves finished prompts, and a loader that reads from the SSD while the card is computing. They need MAGI-2-ComfyUI.
- Add [11 Claude skills](skills/README.md) for music videos, short films, start frames and band character sheets, with a browser setup guide.
- Add the VRGDG MiniMax node: a one-button studio for MiniMax H3 text, image and reference to video with two-pass batched refinement, size and VRAM window presets, advanced pass 1 / pass 2 settings and a setup check with download links.
- Add two 2 Pass + Face Fix workflows for videos with more than one person, [HQ](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_HQ_MultiPerson.json) and [LowVRAM](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_LowVRAM_MultiPerson.json). They find the person in your pictures and fix only that face. The one-person workflows are unchanged.
- Add the nodes behind them (`face_fix/VRGDG_H3FaceMatchNodes.py`): find this person, write the close-up prompt when several people speak or sing, and paste only this person. The first run downloads the SFace face recognition model (39 MB, Apache 2.0). No new Python packages.
- Add two MiniMax H3 2 Pass + Face Fix workflows, [HQ](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_HQ.json) and [LowVRAM](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_LowVRAM.json). One run saves the normal video and a second one with every face refined up close. They work without the Video Builder.
- Add a [Face Fix page](optional_nodes/face_fix/README.md) with side by side demo videos.
- Add the H3 Face Pass nodes (`face_fix/VRGDG_H3FacePassNodes.py`): find the face in every shot, write the close-up prompt, encode the face squares, paste the refined faces, and resize to the final size.
- Add `H3 Chunked Pass 2 - Standalone` and `H3 Unload Models Before Decode` (`ltx_minimax_tools/h3_standalone_pass2.py`). Pass 2 runs in overlapping windows without the Video Builder and picks the code for the selected upscaler file by itself.
- `VRGDG H3 Pass 2 Prompt (No Lyric Times)` also removes shot times written as `[Shot 2] 00:04.600.`.
- Add `PostProcessScripts` for finished videos, starting with [90s Vibe FX](optional_nodes/PostProcessScripts/README.md): Beyond Control and a 90s MTV film look in one GPU pass, with an agent skill and a drag-and-drop file for Windows.

- Protect faces leaving the video frame in Face Fix H3 Easy and Long. Skip clipped guides, smooth changes in repair strength and keep the original frames on either side of a detected cut.

- Add two-way close-up guidance and distance fades to Face Fix H3 Easy and Long. Preserve the original timings when the new controls are disabled.
- Add a [setup check](optional_nodes/face_fix/workflows/AGENT_GUIDE.md#setup) for missing nodes and outdated Face Fix inputs. Registry 1.0.0 lacks the H3 workflow nodes.

- Add Face Fix H3 Long with overlapping VHS batches, per-batch audio for LTX and one final video. Include Easy and Long API graphs and a [usage guide](optional_nodes/face_fix/workflows/AGENT_GUIDE.md).

- Add the Face Fix H3 Easy workflow and its nodes (`face_fix/VRGDG_FaceFixH3Nodes.py`): H3 Image portrait guides, LTX lead-in, input audio, sampler, optional LoRA, face composite and crop comparisons. It runs without the Video Builder.
- Shot-aware Face Fix Prepare: add `crop_size` (512 or 1024) and `stabilize_tracking`, and stop detector tiles from cutting off faces.
- Add the MiniMax H3 DMAD + Long Scenes (2 Pass) workflow to `ltx_minimax_tools/workflows/`, generated from the Video Builder's own graph by `ltx_minimax_tools/scripts/export_dmad_long_scene_workflow.py`.
- Add `ltx_minimax_tools/MiniMaxH3LongScene/`: VRGDG H3 Pass 2 Prompt (No Lyric Times) and the song / built-in audio switch (Audio Source, Lock Song, Video Soundtrack).
- Copy all eight optional node packs from `Beta2.0` commit `99c01f6`.
- Add a root ComfyUI entry point, combined requirements and frontend assets.
- Resolve LTXVideo through ComfyUI's configured custom-node directories.
- Include the two workflow templates used by the LoRA training pack.
- Document installation, dependencies and retained source licensing.
