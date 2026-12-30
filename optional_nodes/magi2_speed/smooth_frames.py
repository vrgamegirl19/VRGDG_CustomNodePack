"""Turns a low-fps clip plus its RIFE-smoothed copy into an exact frame count, without blending across cuts."""

from __future__ import annotations

import torch

_THUMB = (36, 64)


def frame_changes(frames: torch.Tensor) -> torch.Tensor:
    """Average picture change between each frame and the next, 0 to 1. ``frames`` is [N, H, W, 3]."""
    thumbs = torch.cat([
        torch.nn.functional.interpolate(part.float().movedim(-1, 1), size=_THUMB, mode="area")
        for part in frames.split(16)
    ])
    return (thumbs[1:] - thumbs[:-1]).abs().mean(dim=(1, 2, 3))


def find_cuts(frames: torch.Tensor, sensitivity: float = 1.8, minimum: float = 0.06) -> list[int]:
    """Indexes ``i`` where a new shot starts at frame ``i + 1``.

    A cut is one single jump: clearly larger than the changes just before and after it. Fast motion lasts
    several frames, so it raises its neighbours too and is not taken for a cut.
    """
    if frames.shape[0] < 3:
        return []
    change = frame_changes(frames)
    cuts = []
    for i, value in enumerate(change.tolist()):
        near = torch.cat([change[max(0, i - 3):i], change[i + 1:i + 4]])
        if value >= minimum and value > sensitivity * float(near.max()):
            cuts.append(i)
    return cuts


def pick_frames(original: torch.Tensor, smooth: torch.Tensor, fps: float, out_fps: float, count: int,
                cuts: list[int]) -> torch.Tensor:
    """``count`` frames at ``out_fps``. After the clip's end its last frame is held."""
    n = original.shape[0]
    if n < 2 or (smooth.shape[0] - 1) % (n - 1):
        raise ValueError(f"Connect the clip and its own RIFE output (got {n} and {smooth.shape[0]} frames).")
    step = (smooth.shape[0] - 1) // (n - 1)
    split = set(cuts)
    picks = []
    for i in range(count):
        place = min(i / out_fps * fps, n - 1)
        before = min(int(place + 1e-6), n - 2)
        # Between two shots RIFE makes a smear, so take the nearest real frame there.
        picks.append(round(place) * step if before in split else round(place * step))
    return smooth[picks]
