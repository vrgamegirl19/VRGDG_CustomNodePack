# VRGDG Custom Node Pack

**200 ComfyUI nodes for image and video processing, face repair, audio, local LLMs, LoRA training, and creative workflow tools.**

[What's included](#whats-included) · [Installation](#installation) · [Workflows](#getting-started) · [Requirements](#models-and-additional-setup) · [Troubleshooting](#troubleshooting)

## Featured: Face Fix for MiniMax H3

<a href="optional_nodes/face_fix/README.md"><img src="optional_nodes/face_fix/demo/rink_booth.webp" width="100%" alt="Side by side: the normal pass 2 with a smeared face, and the same shot with the face fix"></a>

Faces in wide shots stay sharp and natural. Two ready-to-run workflows make a scene from your pictures, song and prompt, and save it **with and without** the face fix. There is one for HQ and one for low VRAM.

**[See all demos and get the workflows →](optional_nodes/face_fix/README.md)**

**[See how a full music video was made with it, from 3D to the final cut →](demos/i-missed-me-3d/README.md)**

**[New: a music video with four people in it, planned with a 3D video →](demos/happy-for-a-minute-3d/README.md)**

## What's included

| Node group | Nodes | Features |
| --- | ---: | --- |
| [Face Fix & Video Enhance](optional_nodes/face_fix/README.md) | 42 | Face detection and tracking, repair crops, the MiniMax H3 face pass, enhancement anchors, MiniMax H3 portrait-guided repair, video restoration, and image paste-back |
| General Utilities | 70 | Text and JSON tools, image switches, film grain, sharpening, color matching, LUTs, image/video comparison, and audio splitting |
| Local LLMs | 6 | Qwen prompt generation, VLM and GGUF tools, local LLM connections, and llama.cpp diagnostics |
| Long Video | 12 | Overlapping video batches, audio windows, long-video loading, and LongShot planning tools |
| LoRA Training | 14 | LTX, Krea, and Z-Image training tools, dataset creation, installers, and preview grids |
| LTX & MiniMax H3 | 23 | Guidance and sigma controls, first/last-frame guides, looping, ingredient grids, connected chunks, still images, continuation trimming, pass 2 in windows without the Video Builder, the DMAD + Long Scenes pass 2 prompt and song / built-in audio switch, and the VRGDG MiniMax studio |
| [MAGI-2 Speed](optional_nodes/magi2_speed/README.md) | 4 | Faster reference pictures, saved prompts and faster loading for MAGI-2-ComfyUI, plus a MAGI-2 to MiniMax H3 workflow |
| Music & Audio | 19 | YuE2, SheetSage2, MiniMax Music 3 helpers, VoxCPM2 speech, and audio loading/saving |
| Workflow UIs | 10 | Video Editor, Prompt Creator, Start Image Storyboard, and Node Canvas prototype |

## Installation

### ComfyUI Manager

1. Open **ComfyUI Manager** and search for **VRGDG Custom Node Pack** or `vrgdg-customnodepack`.
2. Install the pack and its dependencies.
3. Restart ComfyUI and refresh the browser with **Ctrl+F5**.

**For Face Fix H3 Easy and Long**, Registry 1.0.0 lacks the H3 nodes, including `VRGDGFaceFixOptionalLora` (#5359). Use matching workflow and pack versions. If Manager only offers 1.0.0, follow the manual installation below and keep a single copy of the pack. See the [Face Fix setup check](optional_nodes/face_fix/workflows/AGENT_GUIDE.md#setup) to verify your running ComfyUI before rendering.

### Manual installation

From your `ComfyUI/custom_nodes` directory, run:

```sh
git clone https://github.com/vrgamegirl19/VRGDG_CustomNodePack.git
python -m pip install -r VRGDG_CustomNodePack/requirements.txt
```

Use the Python environment that runs ComfyUI, then restart ComfyUI and refresh your browser.

### Windows portable

Run these commands from your `ComfyUI_windows_portable` directory:

```powershell
git -C .\ComfyUI\custom_nodes clone https://github.com/vrgamegirl19/VRGDG_CustomNodePack.git
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\VRGDG_CustomNodePack\requirements.txt
```

Restart ComfyUI and refresh your browser with **Ctrl+F5**.

## Getting started

Right-click the ComfyUI canvas and search for the node you want to use. Node categories include **VRGDG** and **VRGameDevGirl**.

For MiniMax H3, add the **VRGDG MiniMax** node and click its button: pick text, image or reference to video, write a prompt and generate one two-pass video. Its Setup check lists any missing custom nodes and models with download links.

Start with one of the included workflows:

- [Face Fix](optional_nodes/face_fix/workflows/VRGDG_FaceFix_Workflow.json)
- [Face Fix H3 Easy](optional_nodes/face_fix/workflows/VRGDG_FaceFix_H3_Easy.json) repairs short clips and shows guide previews and before/after comparisons.
- [Face Fix H3 Long](optional_nodes/face_fix/workflows/VRGDG_FaceFix_H3_Long.json) processes a longer video in overlapping batches and saves one MP4. The [Face Fix guide](optional_nodes/face_fix/workflows/AGENT_GUIDE.md) covers both API graphs and how to monitor batches.
- [MiniMax H3 2 Pass + Face Fix, HQ](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_HQ.json) and [LowVRAM](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_LowVRAM.json) make a scene from your character pictures, song and prompt, and save it with and without the face fix. For videos with more than one person, use the versions for several people: [HQ](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_HQ_MultiPerson.json) and [LowVRAM](optional_nodes/face_fix/workflows/VRGDG_H3_2Pass_FaceFix_LowVRAM_MultiPerson.json). See the [demos](optional_nodes/face_fix/README.md#demos).
- [Match Grain — Image](optional_nodes/general_utilities/workflows/match%20grain/Match_Grain_Image.json)
- [Match Grain — Video](optional_nodes/general_utilities/workflows/match%20grain/Match_Grain_Video.json)
- [MiniMax H3 DMAD + Long Scenes (2 Pass)](optional_nodes/ltx_minimax_tools/workflows/MiniMaxH3_DMAD_LongScene_2Pass.json)
- [MiniMax H3 + AnyFlow 2.0 Fast 2 Pass](optional_nodes/ltx_minimax_tools/workflows/MiniMax_H3_AnyFlow2_FastTwoPass.json)
- [MiniMax Music 3 Advanced Tuning](optional_nodes/music_audio/workflows/MiniMax_Music3_Advanced_Tuning_VRGDG.json)
- [VoxCPM2 Voice Clone / TTS](optional_nodes/music_audio/workflows/VoxCPM2/VRGDG_VoxCPM_TTS.json)
- [YuE2 Starter](optional_nodes/music_audio/workflows/Yue2/VRGDG_YuE2_Starter.json)
- [LoRA Training Workflows](optional_nodes/lora_training/workflows/Lora_Training/UpdatedWorkflows/)

Download a workflow JSON and drag it onto the ComfyUI canvas. Install any additional nodes named by that workflow and select your local model files before running it.

## Post process scripts

Scripts for finished videos that run outside the ComfyUI canvas. They are not nodes.

- [90s Vibe FX](optional_nodes/PostProcessScripts/README.md) gives any video a 90s music video film look. Drag a video onto it, run it from a terminal, or let an AI agent run it with the included skill.

## Claude skills for music videos

The [skills](skills/README.md) folder has 11 Claude skills for making music videos, short films, start frames and band character sheets. They are not nodes. Copy the skill folders you want, plus any companion skills they need, into your Claude skills directory. The [setup guide](skills/skills-guide.html) lists what each one does and the models and tools it needs. Download it and open it in a browser.

## Models and additional setup

Each tool has its own model and runtime requirements. Generation model weights are separate downloads; the pack includes the bundled face-detection assets.

- **Face Fix H3 Easy and Long** require [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo), [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) and a ComfyUI version with MiniMax H3 Image support. The Video Builder is not needed. Each canvas has a START HERE note with links to the model files.
- **MiniMax H3 2 Pass + Face Fix workflows** require ComfyUI-KJNodes, ComfyUI-VideoHelperSuite and one latent upscaler pack: [H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler) for HQ, [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) for LowVRAM. The Video Builder is not needed. The notes in each workflow list the model files. The first run downloads the person mask model `u2net_human_seg.onnx` (168 MB) to `models/face_fix`. The versions for several people also download the face recognition model `face_recognition_sface_2021dec.onnx` (39 MB).
- **LTX looping:** requires [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo).
- **MiniMax H3 DMAD + Long Scenes workflow:** also requires [VRGameDevGirl's AI Video Builder](https://github.com/vrgamegirl19/comfyui-vrgamedevgirl) (VRGDG H3 Chunked Pass 2 and the latent upscaler loader), [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler), ComfyUI-KJNodes and ComfyUI-VideoHelperSuite. The workflow's first note lists the model files.
- **VRGDG MiniMax studio:** requires [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) and [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) in a recent ComfyUI version; the Video Builder is not needed. The studio's Setup check links every model file.
- **MiniMax H3 + AnyFlow 2.0 Fast 2 Pass workflow:** uses NVIDIA's own AnyFlow 2.0 nodes (`AnyFlow2LoraLoader`, `AnyFlow2Sigmas`), which are not part of this pack. Install them from the `anyflow2-comfyui` branch of [NVlabs/AnyFlow](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui) (`git clone -b anyflow2-comfyui --single-branch https://github.com/NVlabs/AnyFlow AnyFlow2`), and put the `.pt` LoRAs from [dc-ai/AnyFlow2-LoRA-Collections](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) in `models/loras`. It also requires [VRGameDevGirl's AI Video Builder](https://github.com/vrgamegirl19/comfyui-vrgamedevgirl) (Image + Reference to Video, audio drive, latent upscale), ComfyUI-KJNodes, [comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8) and ComfyUI-VideoHelperSuite. The workflow's START HERE note lists the model files and settings.
- **MAGI-2 Speed:** requires [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and its models. See the [guide](optional_nodes/magi2_speed/README.md).
- **Long-video loading and VHS workflows:** require [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite).
- **Local LLMs:** configure a supported model or local server. GGUF tools require `llama-cpp-python`; installation may need a compatible wheel or local build tools.
- **LoRA training:** configure the external training tools, datasets, and model paths using the relevant installer and settings nodes.
- **YuE2 and SheetSage2:** follow the [setup guide](optional_nodes/music_audio/Yue2/README.md) for their generation and transcription runtimes.
- **Browser automation:** follow the [browser automation guide](optional_nodes/ui_tools/flow_automation/README.md).
- **LUTs:** place your `.cube` files in `optional_nodes/general_utilities/LUTS/`.
- **Builder integrations:** some UI actions and workflows also use nodes or routes from [VRGameDevGirl's AI Video Builder](https://github.com/vrgamegirl19/comfyui-vrgamedevgirl).

## Updating

From the installed `VRGDG_CustomNodePack` folder, run:

```sh
git pull
python -m pip install -r requirements.txt
```

Use ComfyUI's Python environment. For Windows portable, run these commands from `ComfyUI_windows_portable`:

```powershell
git -C .\ComfyUI\custom_nodes\VRGDG_CustomNodePack pull
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\VRGDG_CustomNodePack\requirements.txt
```

Restart ComfyUI and refresh the browser after updating.

## Troubleshooting

- **Nodes are missing:** check the ComfyUI startup log for the pack name and missing dependencies. Install requirements using the same Python that starts ComfyUI.
- **UI buttons or panels are missing:** restart ComfyUI, then refresh with **Ctrl+F5**.
- **A workflow reports missing nodes:** install the additional node packs required by that workflow.
- **Duplicate nodes or extensions:** keep one installed copy of each pack. Older versions of `comfyui-vrgamedevgirl` may already include these node identifiers.
- **Generation or training cannot start:** check the selected model files, external runtime paths, and the setup instructions for that tool.

For help or bug reports, [open an issue](https://github.com/vrgamegirl19/VRGDG_CustomNodePack/issues) with the affected node name, the error traceback, your ComfyUI and Python versions, and a minimal workflow when possible. Remove API keys and other secrets before sharing logs or workflows.

## License

The node code and associated documentation retain the [VRGameDevGirl Community and Commercial License](optional_nodes/LICENSE). Frontend assets retain the terms in [web/LICENSE](web/LICENSE). Repository scaffolding is covered by the root [Apache 2.0 license](LICENSE). Third-party components and model weights retain their respective licenses.
