# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which tokens of a prefill call run together in one chunk. A chunk of 512 tokens takes 60 ms, one of 128 takes 24 (PREFILL.md), so the ends of
several prompts share chunks. Host only: tt/generator.py and tt/standin.py run the same plan."""

from __future__ import annotations

from typing import NamedTuple


class Part(NamedTuple):
    row: int  # of the call
    start: int  # a multiple of `align`
    end: int


def chunks(rows, max_tokens: int, align: int) -> list[list[Part]]:
    """rows: (start, end, blocks: the physical block of every `align` positions), the writers of a shared prefix before its readers.
    -> chunks of at most max_tokens, every part rounded up to `align`. A chunk reads the stored K, V of all its parts before it writes any, so a
    part never shares a chunk with one that writes a block it reads."""
    out, tails, used, written = [], [], 0, set()

    def close():
        nonlocal tails, used
        if tails:
            out.append(tails)
        tails, used = [], 0
        written.clear()

    for i, (start, end, blocks) in enumerate(rows):
        for p in range(start, end, max_tokens):
            q = min(end, p + max_tokens)
            need = -(-(q - p) // align) * align
            if not written.isdisjoint(int(b) for b in blocks[: p // align]):
                close()
            if need == max_tokens:
                out.append([Part(i, p, q)])
                continue
            if used + need > max_tokens:
                close()
            tails.append(Part(i, p, q))
            used += need
            written.update(int(b) for b in blocks[p // align : -(-q // align)])
    close()
    return out
