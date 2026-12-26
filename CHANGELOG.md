# Changelog

## Unreleased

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
