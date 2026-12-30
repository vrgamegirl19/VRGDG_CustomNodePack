# Optional node packs

The main pack loads these groups automatically. Each folder can also run as a standalone ComfyUI node pack.

## Install

If you only need one group, copy or symlink its folder into `ComfyUI/custom_nodes/`, install its requirements and restart ComfyUI. Skip this step if the full pack is already installed.

```
cp -r optional_nodes/face_fix ComfyUI/custom_nodes/vrgdg_face_fix
python -m pip install -r ComfyUI/custom_nodes/vrgdg_face_fix/requirements.txt
```

Packs can be installed alongside the main pack and each other.

| Pack | Nodes | Contents |
| --- | --- | --- |
| [`face_fix`](face_fix/README.md) | 39 | Face repair, the MiniMax H3 face pass and its 2 Pass + Face Fix workflows, H3 portrait guides, automatic long-video batching, LTX face-crop round trips, video enhancement, image paste-back |
| `general_utilities` | 70 | Text/JSON/prompt tools, switches, group/mute toggles, grain, sharpening, color match, LUTs, image/video compare, audio split loaders |
| `llm_nodes` | 6 | Qwen 3.5/2.5, General VLM, General GGUF, Local LLM, llama.cpp doctor |
| `long_video` | 12 | Overlap meta-batch, long-video meta-batch loader, LongShot nodes (needs VideoHelperSuite) |
| `lora_training` | 14 | LTX 2.3, Krea 2 and Z-Image LoRA trainers, installers, XYZ plots, LoRA Dataset Creator |
| `ltx_minimax_tools` | 22 | LTX guiders, first/last guides, IC grid, looping sampler, sigma presets, MiniMax chunks/still/trim, upscaler panel, DMAD + Long Scenes pass 2 prompt and audio switch (`MiniMaxH3LongScene/`), standalone pass 2 in windows |
| [`magi2_speed`](magi2_speed/README.md) | 4 | Faster reference pictures, saved prompts and faster loading for MAGI-2-ComfyUI, plus a MAGI-2 to MiniMax H3 workflow (needs that pack) |
| `music_audio` | 19 | YuE2, SheetSage2, MiniMax Music 3 helpers, VoxCPM2, audio load/save |
| `ui_tools` | 10 | Video Editor, Prompt Creator V1/V2, Start Image Storyboard, Node Canvas |

## Post process scripts

[`PostProcessScripts`](PostProcessScripts/README.md) holds scripts you run on a finished video. It has no nodes and is not loaded by ComfyUI. It includes 90s Vibe FX, with a skill for AI agents.

## Workflows that need more than one pack

- LTX 2.3 V5.x workflows (in the main `Workflows/`): `general_utilities`, `ui_tools`, `llm_nodes`
- MiniMax upscaler workflows: `long_video`, `general_utilities`
- MiniMax H3 DMAD + Long Scenes workflow (`ltx_minimax_tools/workflows/`): `ltx_minimax_tools` and the main pack (VRGDG H3 Chunked Pass 2, latent upscaler loader). Regenerate it with `ltx_minimax_tools/scripts/export_dmad_long_scene_workflow.py`.
- MiniMax H3 + AnyFlow 2.0 Fast 2 Pass workflow (`ltx_minimax_tools/workflows/`): no nodes from this repo. Needs NVIDIA's AnyFlow 2.0 nodes ([NVlabs/AnyFlow, `anyflow2-comfyui` branch](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui)), the main pack, ComfyUI-KJNodes, comfyui-minimax-h3-audio-T8 and ComfyUI-VideoHelperSuite.
- MiniMax H3 2 Pass + Face Fix workflows (`face_fix/workflows/`): `face_fix` and `ltx_minimax_tools`, no Video Builder.
- Z-Image Upscale AnyImage / Wan 2.2 workflows: `general_utilities`
- YuE2 Cover/Starter workflows: main pack
- LoRA Dataset Creator workflows: `general_utilities` and the main pack
