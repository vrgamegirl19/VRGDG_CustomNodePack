---
name: 90s-vibe-fx
description: Put VRGameDevGirl's "90s Vibe FX" on any finished video - Beyond Control (softer contrast, sharpening, colored film grain), then a 90s MTV film look at 50 % (deep blacks, green shadows, warm glow, orange light leaks, dust, flicker, vignette) - in one fast pass on the graphics card, saved as a new file. Use when the user says "run the 90s Vibe FX", "90s FX", "MTV FX" or "Beyond Control FX", or wants a 90s music video or film look on a video.
---

# 90s Vibe FX

One script does everything: `scripts/vibe90s.py`, in the same folder as this file.

## Before you run it

1. **Which video?** Use the path the user gives, or the video being worked on in this chat. If it is not clear, ask. Do not run it on a file that already ends in `_90sVibeFX`.
2. **Which Python?** It needs one with PyTorch. The Python that runs ComfyUI has it. On Windows portable that is `ComfyUI_windows_portable/python_embeded/python.exe`; otherwise use ComfyUI's virtual environment.
3. **ffmpeg:** `ffmpeg` and `ffprobe` must be on the PATH. If they are missing, tell the user and ask before installing anything.
4. **Graphics card busy?** If ComfyUI is rendering, wait for it to finish.

## Run

```
<python> <this folder>/scripts/vibe90s.py "VIDEO.mp4"
```

- It saves `VIDEO_90sVibeFX.mp4` next to the original (then `_v2`, `_v3`). The original is never changed.
- The first line it prints says whether the effects run on `cuda` or `cpu`. On `cpu` it is slow: test with `--frames 48`, tell the user how long the whole video will take, and run it in the background.
- It ends with `DONE` and the path of the new file, or stops with an error. If it prints a `NOTE`, pass it on to the user.

Keep the default look unless the user asks for something else:

| Option | Default | What it does |
| --- | --- | --- |
| `--sharpen N` | 20 | Beyond Control sharpness |
| `--mtv N` | 0.5 | Strength of the 90s MTV look, 0 to 1. 0 leaves only Beyond Control |
| `--no-beyond` | off | 90s MTV look only |
| `--frames N` | all | Only the first N frames, for a quick test |

## After

Look at a few frames of the new file, then give the user its full path.
