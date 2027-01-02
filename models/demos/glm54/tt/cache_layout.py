# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where the GLM-5.4 caches keep a token on a mesh: every chip holds 1/D of the tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch

TILE = 32
NO_TOKEN = 0xFFFFFFFF  # ends the list of a row with fewer tokens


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

    def used(self, start: int) -> int:
        """Tokens of the cache that the chunk at ``start`` reads: the next power of two of chunks, so few shapes exist"""
        chunks = start // self.chunk + 1
        return min(self.max_seq, self.chunk * 2 ** (chunks - 1).bit_length())


def prefill_picks(layout: CacheLayout, start: int, window: int, topk: int) -> tuple:
    """The tokens that the rows of the chunk at ``start`` attend, as far as the host knows them. A token is a place in
    [``used(start)`` tokens of the cache | the ring], each in the order of its tokens; ``NO_TOKEN`` fills the end of a row.

    (the window of cycle 1 [chunk, window], early). ``early``: for the rows below ``topk``, which attend all tokens before
    them, the lists of cycle 0 and of cycle 1; the other rows are empty. None if the chunk has no such row."""
    if window > layout.chunk:
        raise ValueError(f"the ring of two chunks of {layout.chunk} tokens does not hold a window of {window}")
    row = torch.arange(start, start + layout.chunk)[:, None]
    token = row - torch.arange(window)[None]
    ring = torch.where(token >= 0, layout.used(start) + token % (2 * layout.chunk), NO_TOKEN)
    if start >= topk:
        return ring, None
    every = torch.arange(topk)[None].expand(layout.chunk, -1)
    every = torch.where(every <= row, every, NO_TOKEN)
    early = every, torch.cat([every, ring], dim=1).sort(dim=1).values
    return ring, tuple(torch.where(row < topk, lists, NO_TOKEN) for lists in early)
