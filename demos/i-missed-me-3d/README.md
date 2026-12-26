<div align="center">

# I Missed Me: the whole music video in 3D

**The full 3D version, and the whole process from the song to the finished video.**

[3D video](https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/i_missed_me_3d.mp4) · [3D to finished video](#from-3d-to-the-finished-video) · [Reference pictures](#2-reference-pictures) · [Look around in 360](https://vrgamegirl19.github.io/VRGDG_CustomNodePack/demos/i-missed-me-3d/360/) · [3D walkthrough](#3-the-3d-world) · [Full process](#the-full-process) · [Tips](#if-you-try-the-3d-thing) · [Make your own](#make-your-own)

<a href="https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/i_missed_me_3d.mp4"><img src="i_missed_me_3d.webp" width="100%" alt="The 3D version of the music video: a singer in a textured 3D roller rink"></a>

**[▶ Watch the full 3D video with the song (3:16)](https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/i_missed_me_3d.mp4)**

</div>

## From 3D to the finished video

<a href="https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/textured_grey_final.mp4"><img src="textured_grey_final.webp" width="100%" alt="Three versions of the same shots: textured 3D, grey reference, finished video"></a>

1. **Textured 3D.** The version in the full video above. It was used to check the shots, cuts and timing against the song.
2. **Grey reference for H3.** The textures were removed before the clips went to H3. With textures on, H3 started to copy the 3D look. Plain grey leaves it only the camera, the framing and the position of the singer.
3. **Finished video.** H3 took the look from reference pictures and the movement from the grey clip.

The three versions are lined up shot by shot here, because H3 sometimes cuts a little earlier or later than the reference.

## The full process

This is how I made *I Missed Me*. There are no start frames in it. Every scene is reference to video in ComfyUI with MiniMax H3.

The short version: I built a simple 3D copy of the rink, had my AI agent (Claude Code) turn my shot ideas into camera positions, and recorded the entire video in 3D with a grey stand-in. Each 3D scene then went into H3 as a reference video that only controls the camera, the cuts and where she is. Pictures control how everything looks.

It fixed my biggest problem, which was things showing up on the wrong side of the room. Words alone kept putting the arcade doorway behind her when it should have been behind the camera.

**Steps:** [1. Song and scenes](#1-song-and-scenes) · [2. Reference pictures](#2-reference-pictures) · [3. The 3D world](#3-the-3d-world) · [4. Telling the agent what I wanted](#4-telling-the-agent-what-i-wanted) · [5. The whole video in 3D](#5-the-whole-video-in-3d) · [6. Making the guide clips](#6-making-the-guide-clips) · [7. The prompt](#7-the-prompt) · [8. Rendering](#8-rendering) · [9. Fixing far away faces](#9-fixing-the-faces-that-were-far-away) · [10. Finish](#10-finish)

### 1. Song and scenes

- Timed every word with stable-ts forced alignment.
- Split the song into 14 scenes of 12 to 15 seconds, cut in the gaps between lines. That came to 77 shots.
- One place per scene. When a line repeats, she goes back to the same place, a little bigger each time.

### 2. Reference pictures

At most 6 per scene:

- a three-panel character sheet, with grey circles over the small faces so H3 doesn't copy a bad tiny face
- a close-up picture of her face from three angles
- a 360 photo of the rink, and another of the arcade
- one picture for each prop that matters in the scene (skates, pinball machine, mirror ball, popcorn machine)

These are the pictures I used. Click a grid to see it bigger.

**The singer**

<a href="references/singer.jpg"><img src="references/singer.jpg" width="100%" alt="Character sheet with boots, character sheet with skates, her face from three angles, and the boots"></a>

**The places**

<a href="references/places.jpg"><img src="references/places.jpg" width="100%" alt="Two 360 pictures of the roller rink, a 360 picture of the arcade, and a flat view cut from the arcade picture"></a>

The three 360 pictures, turning all the way around. Click one to look around in it yourself:

<p align="center">
  <a href="https://vrgamegirl19.github.io/VRGDG_CustomNodePack/demos/i-missed-me-3d/360/#rink"><img src="360/rink.webp" width="32%" alt="Turning around in the rink"></a>
  <a href="https://vrgamegirl19.github.io/VRGDG_CustomNodePack/demos/i-missed-me-3d/360/#doorway"><img src="360/doorway.webp" width="32%" alt="Turning around in the rink, starting at the arcade doorway"></a>
  <a href="https://vrgamegirl19.github.io/VRGDG_CustomNodePack/demos/i-missed-me-3d/360/#arcade"><img src="360/arcade.webp" width="32%" alt="Turning around in the arcade"></a>
</p>

**[▶ Open the 360 viewer](https://vrgamegirl19.github.io/VRGDG_CustomNodePack/demos/i-missed-me-3d/360/)**

**The props**

<a href="references/props.jpg"><img src="references/props.jpg" width="100%" alt="Skates, skate counter, mirror ball, diner booth, space game, arcade lineup, pinball machine and popcorn machine"></a>

### 3. The 3D world

I had Astra build the rink and arcade as a web page (Three.js) that opens in a browser. It has the walls, counter, DJ booth, arcade machines, a virtual camera and a stand-in figure for the singer. It loads a shot list from a JSON file, places the cameras by itself, and saves stills or records the moves.

I asked for a guide file next to it that explains the JSON format, the coordinates and the landmarks. That guide is what let the agent write shots for it.

Here I am moving through it with the free camera, from the arcade out to the rink:

<a href="https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@b365e0e/demos/i-missed-me-3d/walkthrough.mp4"><img src="walkthrough.webp" width="100%" alt="Moving through the 3D arcade and roller rink with the free camera"></a>

**[▶ Watch the walkthrough (0:40, no sound)](https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@b365e0e/demos/i-missed-me-3d/walkthrough.mp4)**. The preview above is sped up.

### 4. Telling the agent what I wanted

I talked to it in plain words, things like:

- "I want her playing in the arcade too. We need a detail shot of her hands playing."
- "Think of it as someone is filming her."
- "A few shots can be from places where nobody could stand."
- "What if the camera was inside the pinball machine and the ball comes at it?"

The agent combined that with the lyrics and the timing, suggested the rest of the angles, and wrote the JSON. One shot looks like this:

```json
{
  "shot": "01",
  "name": "Past the skates",
  "character": {"x": 5.6, "z": 1.2, "facing": 75, "pose": "stand", "footwear": "boots"},
  "endCharacter": {"x": 7.3, "z": 1.8, "facing": 75, "pose": "stand", "footwear": "boots"},
  "camera":    {"position": [10.42, 1.33, 2.72], "target": [7.0, 1.2, 2.35], "lens": 24},
  "endCamera": {"position": [10.42, 1.33, 2.62], "target": [7.2, 1.2, 2.25], "lens": 24},
  "duration": 3.917
}
```

It says where she stands, where she ends up, where the camera is, what it looks at, the lens and the length. Load the file and all the cameras are set up.

**I didn't move the camera by hand for anything.** I told my agent in text which shots I wanted, and it wrote the code to position the camera and the character and to do the camera moves. You can also move the camera and position things manually, but it was faster to just describe the shot and have the agent do it for me.

### 5. The whole video in 3D

This is the textured version you can watch at the top of this page.

- She only slides from one spot to another. She doesn't need any animation, because H3 makes the walking, skating, hands and singing.
- The camera moves from A to B, circles her or follows her.
- **Add handheld shake to the 3D camera.** H3 copies the motion it sees, so a perfectly smooth camera gives you a boring smooth shot. We added sway, footstep bounce, small tilts and a slight delay when following her. It had to move the picture by about 2 to 5 % before it looked like a person was holding it.
- We cut it together with the song and watched the full video in 3D before the final renders. Changing a shot at this point takes seconds.

### 6. Making the guide clips

One guide clip per scene, the exact length of the scene, 24 fps, in **plain grey clay with a grey mannequin**. With a textured 3D room, H3 starts copying the 3D look. Plain grey gives it nothing to copy but the camera. The clips were shrunk to 640x352, which keeps the motion and costs far less memory and time.

### 7. The prompt

The prompt has to tell H3 what the video is for:

- `<Video 1>` provides only the camera movement, angles, shot sizes, cut times and her place in the picture.
- The grey stand-in is replaced by the woman from the character sheet, and the grey room by the real rink from the 360 photo.
- Every shot says `as in <Video 1>` for the camera, and names what is behind her.
- Side shots say which edge of the picture she faces.
- **Every shot says what her body, arms and hands are doing.** The 3D figure can't act. If you leave this out, H3 copies the stiff arms.
- Every sung line has its own start and end time.

### 8. Rendering

1. **Drafts:** Singularity ref2va Pruned v1.3 with a 2-step LoRA at 1280x704, about 3-5 minutes per scene on a 5090. Nearly all the scenes worked on the first or second draft.
2. **Pass 1:** Same model, 20 steps, with the 3D reference video. This is a completely new render from scratch. Originally, I was using Self-Refine, which was taking about an hour per 15-second scene on my 5090. I ended up turning off Self-Refine and adding CodecOPSD and its LoRA, which speeds up reference video generation by removing redundant information from the references. That brought render times down to about 22 minutes. I then added Spark Attention (20% keep), which brought it down even further to just 16 minutes for a 15-second scene, still at the full 20 steps!
3. **Pass 2:** 1.5x upscale using the new H3 Causal Upsampler, 4 steps at 0.30 denoise with the 8-step 768p Turbo LoRA, processed in 8-second windows with 1.6 seconds of overlap because the scenes are long. The guide video is not used here.

### 9. Fixing the faces that were far away

H3 gets blurry when a face is small in the picture. In a roller rink, that's a lot of shots. So I made a [face fix](../../optional_nodes/face_fix/README.md):

1. It detects and tracks her face throughout pass 1, creating a smooth, moving crop around her head.
2. That crop is refined separately at 1024x1024, using the character sheet and the face close-up. Her face is now big enough for H3 to have plenty of pixels to work with.
3. It uses **U²-Net Human Segmentation** (u2net_human_seg) to isolate her face, hair and any other visible parts of her within the crop.
4. The mask is smoothed across frames, the edges are feathered and the colors are matched before blending the refined result back into the normal pass 2, preserving the surrounding background.

It isn't magic. Upside-down faces, sideways faces and extreme close-ups can still come out wrong. So I brought both the normal pass 2 video and the pass 2 video with the face fix into my video editor and lined them up on separate tracks. I then scrubbed through the video, found the areas where the face fix had issues and simply switched back to the normal pass 2 for those parts. That way I got the best of both versions without having to re-render anything.

### 10. Finish

I added a 90s film look with [90s Vibe FX](../../optional_nodes/PostProcessScripts/README.md). I also added a retro filter in CapCut.

I didn't have to do any actual clip editing besides swapping out a few parts of the face-fixed video with the normal pass 2 version. Both videos were already fully stitched together, with all the shots, cuts and timing in place.

## If you try the 3D thing

- Keep the guide grey and simple.
- Give the 3D camera real handheld movement.
- Describe her body in every shot.
- Use the guide for where things are, and pictures for what they look like.
- Fix the shots in 3D, before you spend any time rendering.

## Make your own

- **[2 Pass + Face Fix workflows](../../optional_nodes/face_fix/README.md):** HQ and low VRAM. They make one scene at a time from your pictures, a song and a prompt, and don't need a 3D guide.
- **[90s Vibe FX](../../optional_nodes/PostProcessScripts/README.md):** the film look, for any finished video.
- **[Video Builder](https://github.com/vrgamegirl19/comfyui-vrgamedevgirl):** for full-length music videos, with automated scene generation, timing and stitching.

The 3D scenes were made with an early version of my 3D Director Studio. It's still a work in progress and isn't part of this pack yet.
