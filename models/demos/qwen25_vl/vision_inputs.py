# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


def reject_video_inputs(video_inputs):
    """Raise if the processor was given videos: only image inputs reach the TT vision tower."""
    if video_inputs:
        raise ValueError(
            "video inputs are not supported by the TT Qwen2.5-VL demo: only image inputs reach the vision tower, "
            "so video placeholder tokens would be treated as text. Use image or text prompts."
        )
