# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Evens out the step still pixels take at each 17-frame mark of a decoded yuv420 clip (`policy.ANCHOR_FADE_ENV`)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from .chroma_ramp import _chroma
from .packing import MINIMAX_H3_FRAMES_PER_CHUNK

_BLOCK = 16  # luma px along a block's edge; stillness is judged a block at a time, with the blocks around it
# A block is still when its luma changes by at most this a frame (mean abs, grey levels) on both sides of the mark.
# Still lines and lettering sit at 0.03 to 1.05; blocks above it step by 5 to 30 across the mark: that is motion.
_STILL = 1.0
_STEP = 16  # a pixel that steps by more across the mark, or whose mark frame is further off, stays as decoded


def _fade(frames: Sequence[np.ndarray], height: int) -> None:
    """Rewrites the still pixels of the three middle frames of `frames`, the two frames before a mark, the mark and
    the two after it (planar yuv420, `height` luma rows, writable). The mark's frame becomes the mean of its
    neighbours and each neighbour moves a quarter of the way to the other, so the texture changes over four frame
    changes, as it does inside a group, and no longer twice at the mark."""
    luma = [frame[:height].astype(np.int16) for frame in frames]
    rows, cols = height // _BLOCK, luma[0].shape[1] // _BLOCK
    change = np.abs(luma[1] - luma[0]) + np.abs(luma[4] - luma[3])
    moving = np.pad(change.reshape(rows, _BLOCK, cols, _BLOCK).mean(axis=(1, 3)) > 2 * _STILL, 1)
    still = ~np.any([moving[row : row + rows, col : col + cols] for row in range(3) for col in range(3)], axis=0)
    planes = [[frame[:height] for frame in frames[1:4]], *zip(*(_chroma(frame, height) for frame in frames[1:4]))]
    for (before, mark, after), block in zip(planes, (_BLOCK, _BLOCK // 2, _BLOCK // 2)):
        step = after.astype(np.int16) - before
        middle = (step + 1 >> 1) + before
        take = still.repeat(block, 0).repeat(block, 1) & (np.abs(step) <= _STEP) & (np.abs(mark - middle) <= _STEP)
        quarter = step + 2 >> 2
        for plane, value in ((before, before + quarter), (after, after - quarter), (mark, middle)):
            np.copyto(plane, value, where=take, casting="unsafe")


class AnchorFade:
    """An `on_frames` of the video decode, ahead of the request's own. Every 5th latent frame is a one-frame anchor
    that decodes to a texture of its own, so what stands still changes twice in two frames at pixel frames 17, 34, ...;
    `_fade` evens that out in place, in the decode's own buffer. A frame reaches `on_frames` once it is final: from the
    frame before a mark on, frames wait for the second frame after it. A clip is 17n + 5 frames, so every mark has
    those two frames and nothing waits at the end."""

    def __init__(self, height: int, on_frames: Callable[[np.ndarray], None] | None) -> None:
        self._height, self._on_frames = height, on_frames
        self._recent: deque[np.ndarray] = deque(maxlen=5)
        self._held: list[np.ndarray] = []
        self._seen = self._handed = 0

    def __call__(self, frames: np.ndarray) -> None:
        own = frames.view()
        own.flags.writeable = True  # the decode hands out read-only views of its own buffer
        for frame in own:
            self._recent.append(frame)
            self._seen += 1
            mark = self._seen - 3
            if mark > 0 and mark % MINIMAX_H3_FRAMES_PER_CHUNK == 0:
                _fade(list(self._recent), self._height)
        if self._on_frames is None:
            return
        self._held.append(frames)
        chunk = MINIMAX_H3_FRAMES_PER_CHUNK
        final = min(self._seen, max(self._seen - 3, 0) // chunk * chunk + chunk - 1)
        while self._handed < final:
            first = self._held.pop(0)
            count = min(len(first), final - self._handed)
            self._on_frames(first[:count])
            self._handed += count
            if count < len(first):
                self._held.insert(0, first[count:])
