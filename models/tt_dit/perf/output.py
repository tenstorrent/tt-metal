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
    # tensor: the component's output, on the host.
    tensor: Any = None

    # Section name -> seconds, the mean over timed runs and seeds. "run" is the whole call.
    timings: dict[str, float] = field(default_factory=dict)

    fps: int = 16
    # The prompt and seeds the clips were made from, for prompt-aware metrics such as CLIP.
    prompt: str | None = None
    seeds: list[int] = field(default_factory=list)
    # A multi-prompt run: each clip's prompt, and its VBench prompt-suite entry (prompt_en, dimension,
    # auxiliary_info) or None. Empty when every clip comes from `prompt`.
    prompts: list[str] = field(default_factory=list)
    vbench_info: list[dict[str, Any] | None] = field(default_factory=list)
    # Each clip's `text_targets`, the words its prompt asks to see written (see `text_fidelity`), or None.
    text_targets: list[list[str] | None] = field(default_factory=list)
    # Runner-specific values a metric may use, e.g. "expected_shape" or "seed_image".
    extra: dict[str, Any] = field(default_factory=dict)

    def clip_prompts(self) -> list[str | None]:
        """Each clip's prompt."""
        return list(self.prompts) if self.prompts else [self.prompt] * len(self.clips)

    def clip_vbench_info(self) -> list[dict[str, Any] | None]:
        """Each clip's VBench prompt-suite entry, or None."""
        return list(self.vbench_info) if self.vbench_info else [None] * len(self.clips)

    def clip_text_targets(self) -> list[list[str] | None]:
        """Each clip's text targets, or None."""
        return list(self.text_targets) if self.text_targets else [None] * len(self.clips)
