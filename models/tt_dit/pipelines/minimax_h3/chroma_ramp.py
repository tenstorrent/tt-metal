# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Holds a decoded yuv420 clip at the colour of its start picture (`policy.CHROMA_RAMP_TRIM`)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .policy import CHROMA_PICTURE_MATCH_GAINS, CHROMA_PICTURE_REF_GAINS, CHROMA_RAMP_TRIM_GAINS

_RAMP = 8  # the ramp is measured over frames 1 to this one; later frames take this one's gain
_BORDER = 8  # chroma px left out of the measure at each edge


def _chroma(frame: np.ndarray, height: int) -> list[np.ndarray]:
    """The U and V planes of one planar yuv420 frame of `height` luma rows, as views."""
    quarter = height // 4
    return [frame[at : at + quarter].reshape(height // 2, -1) for at in (height, height + quarter)]


def _magnitude(frame: np.ndarray, height: int) -> float:
    u, v = (plane[_BORDER:-_BORDER, _BORDER:-_BORDER].astype(np.float32) - 128 for plane in _chroma(frame, height))
    return float(np.hypot(u, v).mean())


def _picture_magnitude(picture: np.ndarray) -> float:
    """What `_magnitude` reads, of an RGB picture: its chroma as the decode writes it (BT.601 limited range, uint8),
    each 2x2 block's mean for 4:2:0."""
    rows, columns = picture.shape[0] // 2, picture.shape[1] // 2
    blocks = picture[: 2 * rows, : 2 * columns].reshape(rows, 2, columns, 2, 3).mean(axis=(1, 3), dtype=np.float32)
    blocks = blocks[_BORDER:-_BORDER, _BORDER:-_BORDER]
    u, v = (np.rint(blocks @ np.float32(row) / 255) for row in ((-37.797, -74.203, 112.0), (112.0, -93.786, -18.214)))
    return float(np.hypot(u, v).mean())


class ChromaRampTrim:
    """An `on_frames` of the video decode, ahead of the request's own. It scales the chroma of frames 1 on about 128
    by one gain a frame: over frames 1-8 one over the running maximum of the frame's chroma magnitude against frame
    0's (smoothed 1-2-1), after them frame 8's. Every luma plane stays. A clip whose gain at frame 8 is outside
    `CHROMA_RAMP_TRIM_GAINS` keeps its ramp, with one log line.

    With `picture`, the start picture at clip size (RGB, uint8), every frame's gain, frame 0's too, is times the
    picture's chroma magnitude over decoded frame 0's, which holds the clip at the picture's colour rather than at
    its own frame 0's. A clip whose picture gain is outside `CHROMA_PICTURE_REF_GAINS` goes without it, with one log
    line. Without `picture` frame 0 stays as decoded. A clip whose picture gain is within `CHROMA_PICTURE_MATCH_GAINS`
    stays as decoded, with one log line: its frame 0 is the picture's colour already. From a picture gain of 0.90 up
    each of frames 1-8 takes at least the gain that leaves it at the picture's chroma magnitude, or as decoded if it
    has less: a rise that falls back before frame 8 never takes frame 8 and the frames after it below the picture.

    The frames are views of the clip the decode returns and are final once handed out, so they are scaled in place:
    the request's `on_frames` and the returned clip get the same bytes, with no copy of the clip."""

    def __init__(
        self,
        height: int,
        on_frames: Callable[[np.ndarray], None] | None,
        log: Callable[[str], None],
        picture: np.ndarray | None = None,
    ):
        self._height, self._on_frames, self._log, self._picture = height, on_frames, log, picture
        self._seen = 0
        # Per frame 0-8, None for a frame that stays as decoded; empty for a clip that does.
        self._tables: list[np.ndarray | None] | None = None

    def __call__(self, frames: np.ndarray) -> None:
        if self._tables is None:
            self._tables = self._measure(frames)
        if self._tables:
            own = frames.view()
            own.flags.writeable = True  # the decode hands out read-only views of its own buffer
            for at, frame in enumerate(own, self._seen):
                table = self._tables[min(at, _RAMP)]
                if table is not None:
                    for plane in _chroma(frame, self._height):
                        plane = plane.reshape(-1)
                        np.take(table, self._dither + plane, out=plane, mode="clip")
        self._seen += len(frames)
        if self._on_frames is not None:
            self._on_frames(frames)

    def _measure(self, frames: np.ndarray) -> list[np.ndarray | None]:
        """The lookup table of each of frames 0-8 from the clip's first hand-out, none for a clip that stays as
        decoded. A table maps (dither level, chroma value) to the scaled value: the scaling leaves fractions, and
        a 4x4 ordered dither rounds them without banding the flat areas. Every second pixel of its order, from
        each of the four starts, holds levels that average what all sixteen do, and so does every 2x2 block: a
        reader that samples the chroma at stride 2, as the server's export colour hold does, reads the mean of the
        whole plane."""
        magnitudes = [_magnitude(frame, self._height) for frame in frames[: _RAMP + 1]]
        if len(magnitudes) <= _RAMP or not all(magnitudes):
            self._log(f"chroma ramp trim: no ramp to measure in the first {len(frames)} frames; as decoded")
            return []
        rise = [magnitude / magnitudes[0] for magnitude in magnitudes[1:]]
        padded = [rise[0], *rise, rise[-1]]
        smooth = [(padded[i - 1] + 2 * padded[i] + padded[i + 1]) / 4 for i in range(1, _RAMP + 1)]
        gains = [1.0, *(1 / peak for peak in np.maximum.accumulate(smooth).tolist())]
        low, high = CHROMA_RAMP_TRIM_GAINS
        if not low <= gains[-1] < high:
            self._log(f"chroma ramp trim: gain {gains[-1]:.4f} at frame {_RAMP} is outside {low} to {high}; ramp kept")
            gains = [1.0] * len(gains)
        if self._picture is not None:
            picture = _picture_magnitude(self._picture)
            picture_gain = picture / magnitudes[0]
            low, high = CHROMA_PICTURE_MATCH_GAINS
            if low <= picture_gain <= high:
                self._log(f"chroma ramp trim: picture gain {picture_gain:.4f} is within {low} to {high}; as decoded")
                return []
            low, high = CHROMA_PICTURE_REF_GAINS
            if low <= picture_gain < high:
                gains = [picture_gain * gain for gain in gains]
            else:
                self._log(f"chroma ramp trim: picture gain {picture_gain:.4f} is outside {low} to {high}; left out")
            if picture_gain >= low:
                floors = [min(1.0, picture / magnitude) for magnitude in magnitudes[1:]]
                gains = [gains[0], *(max(gain, floor) for gain, floor in zip(gains[1:], floors))]
        if all(gain == 1 for gain in gains):
            return []
        order = np.array([[0, 13, 10, 7], [11, 6, 1, 12], [5, 8, 15, 2], [14, 3, 4, 9]])
        levels = (np.arange(16, dtype=np.float32) + 0.5) / 16
        rows, columns = self._height // 2, frames.shape[-1] // 2
        tiled = np.tile(order, (rows // 4 + 1, columns // 4 + 1))
        self._dither = (tiled[:rows, :columns].astype(np.intp) << 8).reshape(-1)
        values = np.arange(256, dtype=np.float32) - 128
        return [
            None
            if gain == 1
            else np.clip(np.floor(128 + np.float32(gain) * values[None, :] + levels[:, None]), 0, 255)
            .astype(np.uint8)
            .reshape(-1)
            for gain in gains
        ]
