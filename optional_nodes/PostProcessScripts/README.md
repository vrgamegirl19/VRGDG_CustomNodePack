# Post Process Scripts

Scripts you run on a finished video, outside ComfyUI's canvas. They are not nodes, so nothing here shows up in the node list.

| Script | What it does |
| --- | --- |
| [90s Vibe FX](90s-vibe-fx/) | Gives any video a 90s music video film look |

## 90s Vibe FX

Two looks in one go:

1. **Beyond Control:** softer contrast, sharpening and colored film grain.
2. **90s MTV film look at 50 %:** deep blacks, green shadows, warm glow, orange light leaks, dust, flicker and dark corners.

You get a new file next to your video, called `YourVideo_90sVibeFX.mp4`. Your original is never changed. A 3-minute 1080p video took about 90 seconds on an RTX card with 32 GB.

### What you need

- **Python with PyTorch.** If you have ComfyUI, you already have it.
- **ffmpeg.** Type `ffmpeg -version` in a terminal. If you get an error, get it from [ffmpeg.org](https://ffmpeg.org/download.html) and add it to your PATH.
- **An NVIDIA graphics card** for speed. It works without one, but much slower.

### The easy way (Windows portable ComfyUI)

1. Install this node pack in `ComfyUI/custom_nodes`.
2. Open `optional_nodes/PostProcessScripts/90s-vibe-fx`.
3. Drag your video onto **`Drop video here - 90s Vibe FX.bat`**.

You can drop several videos at once.

### From a terminal

**Windows portable**, from your `ComfyUI_windows_portable` folder:

```powershell
.\python_embeded\python.exe .\ComfyUI\custom_nodes\VRGDG_CustomNodePack\optional_nodes\PostProcessScripts\90s-vibe-fx\scripts\vibe90s.py "C:\Videos\my video.mp4"
```

**Everything else**, with the Python that runs ComfyUI, from this folder:

```sh
python 90s-vibe-fx/scripts/vibe90s.py "my video.mp4"
```

You don't need the whole pack. `vibe90s.py` also works by itself.

### Change the look

Add any of these to the end of the command:

| Option | Normal setting | What it does |
| --- | --- | --- |
| `--sharpen 10` | 20 | Less or more sharpness |
| `--mtv 0.3` | 0.5 | Less or more of the 90s look, from 0 to 1 |
| `--no-beyond` | off | Only the 90s MTV look |
| `--frames 120` | whole video | Only the first 120 frames, to try it out |

### Use it with an AI agent

The `90s-vibe-fx` folder is also a skill for Claude Code, Codex and other agents that read `SKILL.md` files. Copy the whole folder into your agent's skills folder:

- **Claude Code:** `~/.claude/skills/`
- **Codex:** `~/.codex/skills/`

Then say: **run the 90s Vibe FX on "my video.mp4"**. For any other agent, tell it to read `90s-vibe-fx/SKILL.md`.

### Good to know

- **The files are big:** about 2 GB for 3 minutes of 1080p. Film grain needs a lot of space.
- **HDR videos** are not supported. Export them as normal (SDR) video first.
- **Phone videos** with an uneven frame rate are saved with a steady one.
- **The sound** is copied as it is when it is AAC, MP3 or AC3. Other kinds are saved as AAC.
