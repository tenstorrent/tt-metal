# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Holds a decoded yuv420 clip at the colour of its own first frame (`policy.CHROMA_RAMP_TRIM`)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .policy import CHROMA_RAMP_TRIM_GAINS

_RAMP = 8  # the ramp is measured over frames 1 to this one; later frames take this one's gain
_BORDER = 8  # chroma px left out of the measure at each edge


def _chroma(frame: np.ndarray, height: int) -> list[np.ndarray]:
    """The U and V planes of one planar yuv420 frame of `height` luma rows, as views."""
    quarter = height // 4
    return [frame[at : at + quarter].reshape(height // 2, -1) for at in (height, height + quarter)]


def _magnitude(frame: np.ndarray, height: int) -> float:
    u, v = (plane[_BORDER:-_BORDER, _BORDER:-_BORDER].astype(np.float32) - 128 for plane in _chroma(frame, height))
    return float(np.hypot(u, v).mean())


class ChromaRampTrim:
    """An `on_frames` of the video decode, ahead of the request's own. It scales the chroma of frames 1 on about 128
    by one gain a frame: over frames 1-8 one over the running maximum of the frame's chroma magnitude against frame
    0's (smoothed 1-2-1), after them frame 8's. Frame 0 and every luma plane stay. A clip whose gain at frame 8 is
    outside `CHROMA_RAMP_TRIM_GAINS` stays as decoded, with one log line.

    The frames are views of the clip the decode returns and are final once handed out, so they are scaled in place:
    the request's `on_frames` and the returned clip get the same bytes, with no copy of the clip."""

    def __init__(self, height: int, on_frames: Callable[[np.ndarray], None] | None, log: Callable[[str], None]):
        self._height, self._on_frames, self._log = height, on_frames, log
        self._seen = 0
        self._tables: list[np.ndarray] | None = None  # per frame 1-8; empty for a clip that stays as decoded

    def __call__(self, frames: np.ndarray) -> None:
        if self._tables is None:
            self._tables = self._measure(frames)
        if self._tables:
            own = frames.view()
            own.flags.writeable = True  # the decode hands out read-only views of its own buffer
            for at, frame in enumerate(own, self._seen):
                if at:
                    table = self._tables[min(at, _RAMP) - 1]
                    for plane in _chroma(frame, self._height):
                        plane = plane.reshape(-1)
                        np.take(table, self._dither + plane, out=plane, mode="clip")
        self._seen += len(frames)
        if self._on_frames is not None:
            self._on_frames(frames)

    def _measure(self, frames: np.ndarray) -> list[np.ndarray]:
        """The lookup table of each of frames 1-8 from the clip's first hand-out, none for a clip that stays as
        decoded. A table maps (dither level, chroma value) to the scaled value: the scaling leaves fractions, and
        a 4x4 ordered dither rounds them without banding the flat areas."""
        magnitudes = [_magnitude(frame, self._height) for frame in frames[: _RAMP + 1]]
        if len(magnitudes) <= _RAMP or not all(magnitudes):
            self._log(f"chroma ramp trim: no ramp to measure in the first {len(frames)} frames; as decoded")
            return []
        rise = [magnitude / magnitudes[0] for magnitude in magnitudes[1:]]
        padded = [rise[0], *rise, rise[-1]]
        smooth = [(padded[i - 1] + 2 * padded[i] + padded[i + 1]) / 4 for i in range(1, _RAMP + 1)]
        gains = [1 / peak for peak in np.maximum.accumulate(smooth).tolist()]
        low, high = CHROMA_RAMP_TRIM_GAINS
        if not low <= gains[-1] < high:
            self._log(f"chroma ramp trim: gain {gains[-1]:.4f} at frame {_RAMP} is outside {low} to {high}; as decoded")
            return []
        bayer = np.array([[0, 2], [3, 1]])
        bayer = (np.block([[4 * bayer, 4 * bayer + 2], [4 * bayer + 3, 4 * bayer + 1]]) + 0.5) / 16
        levels = np.sort(bayer.reshape(-1)).astype(np.float32)
        rows, columns = self._height // 2, frames.shape[-1] // 2
        tiled = np.tile(np.argsort(np.argsort(bayer.reshape(-1))).reshape(4, 4), (rows // 4 + 1, columns // 4 + 1))
        self._dither = (tiled[:rows, :columns].astype(np.intp) << 8).reshape(-1)
        values = np.arange(256, dtype=np.float32) - 128
        return [
            np.clip(np.floor(128 + np.float32(gain) * values[None, :] + levels[:, None]), 0, 255)
            .astype(np.uint8)
            .reshape(-1)
            for gain in gains
        ]
