# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host arithmetic for the question "does a replay of a captured trace write over DRAM that was allocated after its
capture?" (goal50/short/NOTES.md, rung R0). Nothing here touches a device or imports ttnn.

A trace's temporaries are freed when its capture ends and their addresses are handed out again, while every replay
still writes through them (fused/model/reserve.py). Rung R0 puts tensors with a known pattern where a capture's
temporaries were, replays the trace and reads them back:

    blocks = free_blocks(taken_before_the_capture, bank_bytes)       the DRAM that was free at the capture
    inside(new_buffers, blocks)                                      what of the later allocations lies there
    footprint(blocks, peak_per_bank)                                 where a bottom-up allocator puts that much
    pattern(k, words)                                                the words of dummy tensor k
    changed(reference, read_back, PAGE_WORDS)                        which pages differ
    bank_ranges(address, pages, banks, PAGE_BYTES)                   those pages as address ranges inside each bank

Addresses are the allocator's: inside one DRAM bank. An interleaved DRAM buffer of ``banks`` banks holds its page p
in bank ``p % banks`` at ``address + (p // banks) * page bytes``.
"""

from __future__ import annotations

import torch

PAGE_BYTES = 4096
PAGE_WORDS = PAGE_BYTES // 4


def free_blocks(taken, bank_bytes: int) -> list:
    """[(lo, hi)] of the free DRAM of a bank: the gaps between the buffers ``taken`` ([(address, bytes per bank)]) and
    what lies above the last one, up to ``bank_bytes``."""
    gaps, at = [], 0
    for a, size in sorted(taken):
        if a > at:
            gaps.append((at, a))
        at = max(at, a + size)
    if at < bank_bytes:
        gaps.append((at, bank_bytes))
    return gaps


def inside(buffers, blocks) -> list:
    """Of ``buffers`` ([(address, bytes per bank)]) those that intersect one of ``blocks``: [(address, bytes, bytes of
    it inside the blocks)], by address."""
    out = []
    for a, size in sorted(buffers):
        got = sum(max(0, min(a + size, hi) - max(a, lo)) for lo, hi in blocks)
        if got:
            out.append((a, size, got))
    return out


def footprint(blocks, peak_per_bank: int) -> list:
    """Where an allocator that takes the lowest free address first puts ``peak_per_bank`` bytes into ``blocks``:
    [(lo, hi)]. A lower bound of where a capture's temporaries were when ``peak_per_bank`` is its sampled peak (blocks
    too small for a tensor are skipped by the real allocator, and the peak is sampled between ops)."""
    out, left = [], int(peak_per_bank)
    for lo, hi in sorted(blocks):
        if left <= 0:
            break
        take = min(hi - lo, left)
        out.append((lo, lo + take))
        left -= take
    return out


def pattern(k: int, words: int) -> torch.Tensor:
    """The ``words`` 32-bit words of dummy tensor ``k`` (int32): no word is 0 or all ones, neighbours differ, and
    the same offset of two tensors differs, so a foreign write of any plausible content shows."""
    i = torch.arange(words, dtype=torch.int64)
    v = (i * 2654435761 + (k + 1) * 0x9E3779B1) & 0x7FFFFFFF
    v = v | 0x40000000  # (never 0, never 0xffffffff, positive as int32)
    return v.to(torch.int32)


def changed(reference: torch.Tensor, got: torch.Tensor, page_words: int = PAGE_WORDS) -> dict:
    """reference, got: the same words (any integer dtype of 4 bytes, any shape). {"words": changed words, "pages":
    the indices of the pages with a changed word (tensor), "total_pages": pages in all}."""
    a = reference.contiguous().view(torch.int32).flatten()
    b = got.contiguous().view(torch.int32).flatten()
    assert a.numel() == b.numel() and a.numel() % page_words == 0, (a.numel(), b.numel(), page_words)
    diff = (a != b).view(-1, page_words)
    per_page = diff.sum(dim=1)
    return {"words": int(per_page.sum()), "pages": per_page.nonzero().flatten(), "total_pages": int(diff.shape[0])}


def runs(indices) -> list:
    """Sorted integers as [(first, last)] runs of consecutive values."""
    out = []
    for v in sorted(int(x) for x in indices):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return [(a, b) for a, b in out]


def bank_ranges(address: int, pages, banks: int, page_bytes: int = PAGE_BYTES) -> dict:
    """The pages ``pages`` (indices into an interleaved DRAM buffer at ``address``) as {bank: [(lo, hi)]} address
    ranges inside each bank."""
    per_bank = {}
    for p in (int(x) for x in pages):
        per_bank.setdefault(p % banks, []).append(p // banks)
    return {
        bank: [(address + a * page_bytes, address + (b + 1) * page_bytes) for a, b in runs(rows)]
        for bank, rows in sorted(per_bank.items())
    }


def merge(ranges) -> list:
    """[(lo, hi)] merged where they touch or overlap."""
    out = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def overlap(ranges, blocks) -> int:
    """Bytes of ``ranges`` that lie inside ``blocks`` (both [(lo, hi)], each merged)."""
    return sum(max(0, min(b, hi) - max(a, lo)) for a, b in ranges for lo, hi in blocks)


def mb(n: int) -> str:
    return f"{n / (1 << 20):.1f}"


def later_in(blocks, peak_per_bank: int, later) -> dict:
    """A capture's books against what was allocated after it. ``blocks``: the DRAM of a bank that was free before
    the capture; ``peak_per_bank``: the most the capture held beyond its start (its temporaries; sampled, a lower
    bound); ``later``: [(address, bytes per bank)] of the buffers allocated after the capture that are alive now.
    {"free": those of ``later`` in DRAM that was free before the capture (an upper bound of what a replay of it can
    write over: every later buffer is there unless it took the place of one freed since), "used": those in the
    lowest-first footprint of the capture's peak (where its temporaries were, as far as the books say)}."""
    return {"free": inside(later, blocks), "used": inside(later, footprint(blocks, peak_per_bank))}


def brief(found, banks: int, first: int = 8) -> dict:
    """[(address, bytes per bank, bytes of it inside)] as a /stats field: the count, the MiB a chip inside, and the
    first buffers as [address inside a bank, bytes a chip]."""
    return {
        "buffers": len(found),
        "mb": round(sum(g for _, _, g in found) * banks / (1 << 20), 3),
        "first": [[int(a), int(size) * banks] for a, size, _ in found[:first]],
    }
