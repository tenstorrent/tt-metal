# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The one type a model's media module shares with the encoder service for video."""

from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class VideoSegment(Protocol):
    """The smallest set of a video's frames a model's vision tower encodes together, as the model's `plan_video`
    returns it. The service reads only `frame_indices`, decodes those frames and hands them back with the segment to
    the model's `prepare_video_segment`; every other field is the model's own."""

    frame_indices: Sequence[int]
    """The source frames to decode for this segment, counted from 0 in presentation order, ascending."""
