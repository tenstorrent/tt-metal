# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where the GLM-5.4 caches keep a token on a mesh: every chip holds 1/D of the tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch

TILE = 32


@dataclass(frozen=True)
class CacheLayout:
    """Which chip holds which token. A prefill chunk has ``chips * block`` tokens and gives ``block`` of them to each chip."""

    chips: int
    max_seq: int
    block: int = TILE

    def __post_init__(self) -> None:
        if self.block % TILE or self.max_seq % self.chunk:
            raise ValueError(
                f"block: a multiple of {TILE}; max_seq {self.max_seq}: a multiple of the chunk {self.chunk}"
            )

    @property
    def chunk(self) -> int:
        return self.chips * self.block

    @property
    def rows(self) -> int:
        """Cache rows per chip"""
        return self.max_seq // self.chips

    def place(self, position: int) -> tuple[int, int]:
        """(chip, row) of a token"""
        turn, rest = divmod(position, self.chunk)
        return rest // self.block, turn * self.block + rest % self.block

    def order(self) -> torch.Tensor:
        """[max_seq]: the token in each row, chip after chip"""
        return torch.arange(self.max_seq).reshape(-1, self.chips, self.block).transpose(0, 1).reshape(-1)

    def ring(self) -> "CacheLayout":
        """The layout of a cache that keeps only the current and the previous chunk"""
        return CacheLayout(self.chips, 2 * self.chunk, self.block)

    def ring_order(self, start: int) -> torch.Tensor:
        """As ``order``, for the ring when the step at ``start`` has written its tokens. Negative: no token yet."""
        end = (start // self.chunk + 1) * self.chunk
        token = (end - 1) // (2 * self.chunk) * 2 * self.chunk + self.ring().order()
        return torch.where(token < end, token, token - 2 * self.chunk)
