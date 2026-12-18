# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What the encoder service tells a model's media module about a video before any frame is decoded."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class VideoInfo:
    """A video stream as the service measured it, which a model's `plan_video` samples and groups into segments.
    The service counts the frames itself, since not every container's header states them, and the module sees no
    container."""

    frame_count: int
    """Frames in the video stream, in presentation order from 0."""
    average_rate: Fraction
    """Frames per second."""
    width: int
    """Displayed width in pixels, after the rotation tag; the frames given to `prepare_video_segment` have it."""
    height: int
    """Displayed height in pixels, after the rotation tag."""
