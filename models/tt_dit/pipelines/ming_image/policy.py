# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What Ming-Image-0.2-Design serves on each mesh: image sizes, step count, prompt limit, and the request checks.

Sizes are (width, height). This module imports no device code, so a server process can import it to validate a
request before any worker opens a device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# The model card's recommended run: 2048x2048, 12 steps, guidance 1.0 (one transformer forward per step).
MING_IMAGE_SERVING_SIZES = ((2048, 2048),)
MING_IMAGE_NUM_INFERENCE_STEPS = 12
MING_IMAGE_GUIDANCE_SCALE = 1.0

# Longest prompt in tokens, chat template included. The reference sets no limit; this one bounds the prompt-length
# shapes warmup compiles (MLLM: one program set per 32 tokens; DiT: one per 128 caption rows), so no request
# compiles after warmup. A longer prompt is rejected, not truncated.
MING_IMAGE_MAX_TEXT_TOKENS = 256

_SERVED_RESOLUTIONS: dict[tuple[int, ...], tuple[tuple[int, int], ...]] = {
    (4, 8): MING_IMAGE_SERVING_SIZES,
}


def served_resolutions(mesh_shape: Sequence[int]) -> tuple[tuple[int, int], ...]:
    return _SERVED_RESOLUTIONS.get(tuple(mesh_shape), ())


def validate_size(*, mesh_shape: Sequence[int], width: int, height: int) -> None:
    served = served_resolutions(mesh_shape)
    if (width, height) not in served:
        msg = f"unsupported size {width}x{height}; this deployment serves {list(served)}"
        raise ValueError(msg)


def validate_prompt(prompt: str, count_text_tokens: Callable[[str], int]) -> None:
    if not prompt:
        msg = "prompt is empty"
        raise ValueError(msg)
    tokens = count_text_tokens(prompt)
    if tokens > MING_IMAGE_MAX_TEXT_TOKENS:
        msg = f"prompt is {tokens} tokens with the chat template, over the {MING_IMAGE_MAX_TEXT_TOKENS}-token limit"
        raise ValueError(msg)
