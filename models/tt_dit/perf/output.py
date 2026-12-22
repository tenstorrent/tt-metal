# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What a runner returns: the output itself and the stage times measured while producing it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Output:
    kind: str  # "video", "image" or "tensor", matching output_spec["kind"]

    # video: one uint8 (T, H, W, 3) array per seed; image: one uint8 (H, W, 3) array per seed.
    clips: list[Any] = field(default_factory=list)
    # tensor: the component's output, on the host, in the dtype it came out in (bf16 from a tt block), so
    # a saved output.pt is exact and no bigger than it has to be. Comparisons upcast it themselves.
    tensor: Any = None

    # Section name -> seconds, the mean over timed runs and seeds. "run" is the whole call.
    timings: dict[str, float] = field(default_factory=dict)

    fps: int = 16
    # The prompt and seeds the clips were made from, for prompt-aware metrics such as CLIP.
    prompt: str | None = None
    seeds: list[int] = field(default_factory=list)
    # Runner-specific values a metric may use, e.g. "expected_shape" or "seed_image".
    extra: dict[str, Any] = field(default_factory=dict)
