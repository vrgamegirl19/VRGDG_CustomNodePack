<div align="center">

# I Missed Me: the whole music video in 3D

**The full video was blocked out in 3D before MiniMax H3 rendered anything.**

<a href="https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/i_missed_me_3d.mp4"><img src="i_missed_me_3d.webp" width="100%" alt="The 3D version of the music video: a singer in a textured 3D roller rink"></a>

**[▶ Watch the full 3D video with the song (3:16)](https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/i_missed_me_3d.mp4)**

</div>

## From 3D to the finished video

<a href="https://cdn.jsdelivr.net/gh/vrgamegirl19/VRGDG_CustomNodePack@278dd30/demos/i-missed-me-3d/textured_grey_final.mp4"><img src="textured_grey_final.webp" width="100%" alt="Three versions of the same shots: textured 3D, grey reference, finished video"></a>

1. **Textured 3D.** The version in the full video above. It was used to check the shots, cuts and timing against the song.
2. **Grey reference for H3.** The textures were removed before the clips went to H3. With textures on, H3 started to copy the 3D look. Plain grey leaves it only the camera, the framing and the position of the singer.
3. **Finished video.** H3 took the look from reference pictures and the movement from the grey clip.

The three versions are lined up shot by shot here, because H3 sometimes cuts a little earlier or later than the reference.

## No camera was moved by hand

Every shot was described to an AI agent in plain text. The agent wrote the code that placed the camera and the character, and that made the camera moves. You can also move the camera and place everything by hand, but describing the shot and letting the agent do it was faster.

The 3D scene was made with an early version of 3D Director Studio, which is still in progress and is not part of this pack yet.

## More

- [Face Fix demos and workflows](../../optional_nodes/face_fix/README.md), used on the finished video
- [90s Vibe FX](../../optional_nodes/PostProcessScripts/README.md), the film look on the finished video
