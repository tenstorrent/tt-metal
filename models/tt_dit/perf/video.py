# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Video encode and decode in this process, through PyAV: no ffmpeg subprocess.

`write_exact` stores frames losslessly (FFV1 in Matroska), for metrics that compare two outputs and need
the model's exact frames. `write_video` encodes an MP4 (libx264, yuv420p) for viewing and for the quality
metrics, which score MP4s as the gate tests do. `read_video` decodes either.

The MP4 settings mirror `models.tt_dit.utils.video.export_to_video`, which the Wan2.2 tests use for their
VBench clips, so the harness scores clips encoded the same way.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

# export_to_video's defaults: what the Wan2.2 VBench gate clips are encoded with.
GATE_CRF = 25
GATE_PRESET = "ultrafast"


def write_video(clip: np.ndarray, path: Path, fps: int, *, crf: int = GATE_CRF, preset: str = GATE_PRESET) -> None:
    """Encode uint8 (or float [0, 1]) frames of shape (T, H, W, 3) to an H.264 MP4."""
    import av

    frames = np.asarray(clip)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected frames of shape (T, H, W, 3), got {frames.shape}")
    if frames.dtype != np.uint8:
        frames = (frames * 255).clip(0, 255).astype(np.uint8)
    _, height, width, _ = frames.shape
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps))
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": str(crf), "preset": preset}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_exact(clip: np.ndarray, path: Path, fps: int) -> None:
    """Store uint8 frames of shape (T, H, W, 3) losslessly: `read_video` gives back the same bytes."""
    import av

    frames = np.asarray(clip)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected uint8 frames of shape (T, H, W, 3), got {frames.dtype} {frames.shape}")
    _, height, width, _ = frames.shape
    with av.open(str(path), mode="w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=Fraction(fps))
        stream.width, stream.height, stream.pix_fmt = width, height, "bgr0"  # RGB without chroma subsampling
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def read_video(path: Path) -> np.ndarray:
    """Decode an MP4 to uint8 frames of shape (T, H, W, 3)."""
    import av

    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])
