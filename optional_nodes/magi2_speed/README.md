# MAGI-2 speed nodes

Two nodes that make [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) wait less, and two that pass its clip to MiniMax H3. They need that pack and its models installed. The model, its weights and your sampler settings stay the same.

## Workflow: MAGI-2 + MiniMax H3

[VRGDG_MAGI2_H3_Upscale.json](workflows/VRGDG_MAGI2_H3_Upscale.json) makes a small MAGI-2 clip with sound and speech, then MiniMax H3 redraws it at 1920x1088 and keeps the sound. Drag it into ComfyUI. The notes on the left link every custom node pack and model it needs.

A 12 second clip took 11 min 24 s on an RTX 5090 with 96 GB RAM (5 MAGI-2 steps at 512x288, 2 H3 steps).

## Nodes

### MAGI-2 · Text Encode (Saved)

Use it instead of **MAGI-2 · Text Encode**. It has the same inputs.

- **Reads reference pictures fast.** PyTorch 2.9.1 on Windows runs one picture step (a `Conv3d` in bfloat16) at about 20 ms per patch, which is minutes for a large picture. This node does the same math as a matrix product. The result differs only in rounding.
- **Remembers prompts.** The same prompt with the same pictures loads from disk, also after a restart. A new prompt with the same pictures skips reading the pictures again.
- `keep_ready` keeps the text encoder prepared for the next prompt and uses about 1.3 GB of RAM. Turn it off if RAM is tight.
- `encode_again` ignores the saves.

The saves are in `ComfyUI/user/vrgdg_magi2_saves`. You can delete that folder at any time.

It speeds up the W4A8 `.safetensors` text encoder. A connected `clip` or the full BF16 folder goes through MAGI-2's own node.

### MAGI-2 · Faster Loading

Put it between the model (or LoRA) loader and **MAGI-2 · Sampler**.

When the model does not fit in memory, part of it is read from the SSD in every step. MAGI-2 keeps the first layers in memory and reads the last ones, so the SSD and the graphics card take turns. This node spreads the kept layers between the others and reads ahead while the card is computing.

- `read_ahead_gb` is taken from the RAM MAGI-2 may use, not added to it.
- It helps most when part of the model comes from the SSD in every step. If everything fits in memory, expect little or no gain. The first step is still slow, because it fills the memory.
- If it does not know the model file's layout, it says so in the console and MAGI-2's own loading is used.

### Smooth Frames, Keep Cuts

Turns MAGI-2's 12.5 fps clip into the exact number of frames H3 needs at 24 fps. Connect the clip from **MAGI-2 · Decode** and the same clip after `FL_RIFE` from [ComfyUI_Fill-Nodes](https://github.com/filliptm/ComfyUI_Fill-Nodes). RIFE alone smears two shots together at a cut. This node finds hard cuts and uses a real frame there. It does not repair a mixed frame that MAGI-2 made itself.

### Load H3 After MAGI-2

Connect its outputs to the file names of the H3 loaders. H3 then loads only after the MAGI-2 clip is finished, and other models are unloaded first, so the two never share the memory.

## Measured

One PC: RTX 5090 (32 GB), 96 GB RAM, NVMe SSD, Windows, PyTorch 2.9.1. QTIP 2-bit, 6 steps, 640x352, one reference picture (the same one in both runs).

| | Without | With both speed nodes |
| --- | ---: | ---: |
| Clip length | 6 s | 8 s |
| Prompt step, first time | 367 s | 25 s |
| Step 1 | 127.5 s | 134 s |
| Steps 2 to 6, each | about 61 s | about 54 s |

This is one run each, with different prompts and clip lengths and a slightly different `ram_gb`, so read it as a guide and not as a benchmark.

## Tests

No model files and no graphics card are needed:

```sh
python optional_nodes/magi2_speed/tests/test_saved_text.py
python optional_nodes/magi2_speed/tests/test_fast_loading.py
python optional_nodes/magi2_speed/tests/test_smooth_frames.py
```

These nodes contain no MAGI-2 code or weights. MAGI-2 has its own license, which also covers what you make with it.
