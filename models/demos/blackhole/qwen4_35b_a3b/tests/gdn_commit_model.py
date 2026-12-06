# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host model of ``ttnn/fused/gdn_commit/kernels/commit.cpp`` (b2-gdn): the kernel's page / face-row / unit arithmetic on byte arrays, run on the cores
and units in ANY order (the kernel has no cross-core or cross-RISC synchronisation, so every order must give the ``where`` chain's result).

Tensors are held as the device holds them: a ring tensor ``[1, 1, rows, 2048]`` bf16 tile layout is ``PAGES`` tile pages of 2048 B (faces 16 x 16 in the
order rows 0-15 left / right, rows 16-31 left / right, padding rows zero); the head-major state is ``HEADS * rows * 16`` fp32 tile pages of 4096 B.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit as gc

TILE_ROWS = 32


def to_pages(x: torch.Tensor) -> np.ndarray:
    """``[rows <= 32, 2048]`` bf16 -> ``[PAGES, 2048]`` uint8 tile pages (zero padding rows)."""
    rows = x.shape[0]
    padded = torch.zeros(TILE_ROWS, gc.QKV_WIDTH, dtype=torch.bfloat16)
    padded[:rows] = x
    bits = padded.view(torch.int16).numpy()
    pages = np.zeros((gc.PAGES, 1024), dtype=np.int16)
    for p in range(gc.PAGES):
        tile = bits[:, p * 32 : (p + 1) * 32]
        for face in range(4):
            r0, c0 = (face // 2) * 16, (face % 2) * 16
            pages[p, face * 256 : (face + 1) * 256] = tile[r0 : r0 + 16, c0 : c0 + 16].reshape(-1)
    return pages.view(np.uint8).reshape(gc.PAGES, gc.BF16_TILE).copy()


def from_pages(pages: np.ndarray, rows: int) -> torch.Tensor:
    """The inverse of ``to_pages``: the first ``rows`` rows (``rows = 32`` also exposes the padding rows)."""
    words = pages.reshape(gc.PAGES, gc.BF16_TILE).copy().view(np.int16)
    bits = np.zeros((TILE_ROWS, gc.QKV_WIDTH), dtype=np.int16)
    for p in range(gc.PAGES):
        for face in range(4):
            r0, c0 = (face // 2) * 16, (face % 2) * 16
            bits[r0 : r0 + 16, p * 32 + c0 : p * 32 + c0 + 16] = words[p, face * 256 : (face + 1) * 256].reshape(16, 16)
    return torch.from_numpy(bits[:rows].copy()).view(torch.bfloat16)


def copy_lane(dst: np.ndarray, src: np.ndarray, lane: int) -> None:
    """The kernel's ``copy_lane``: both 32 B face rows of ``lane``, dst page <- src page."""
    for half in range(2):
        o = gc.row_offset(lane, half)
        dst[o : o + gc.HALF_ROW_BYTES] = src[o : o + gc.HALF_ROW_BYTES]


def run_ring_unit(roles: dict, layer: int, page: int, advanced: list[int]) -> None:
    """One ring unit of the kernel: read the pages of b, c, w1, w2 (copies = the L1 scratch), patch in the kernel's order, write a, b, c."""
    pb, pc, pw1, pw2 = (roles[n][layer][page].copy() for n in ("b", "c", "w1", "w2"))
    for lane in advanced:
        copy_lane(pb, pc, lane)  # a' = b <- c
        copy_lane(pc, pw1, lane)  # b' = c <- w1
        copy_lane(pw1, pw2, lane)  # c' = w1 <- w2
    roles["a"][layer][page] = pb
    roles["b"][layer][page] = pc
    roles["c"][layer][page] = pw1


def simulate_ring(roles: dict, flags, rows: int, layers: int, cores: int, seed: int = 0) -> None:
    """All cores' ring units, interleaved in a random order (``roles``: name -> ``[layers, PAGES, 2048]`` uint8, updated in place)."""
    advanced = [lane for lane in range(rows) if int(flags[lane]) != 0]
    units = [(layer, page) for core in range(cores) for layer, page in gc.ring_units(layers, cores, core)]
    random.Random(seed).shuffle(units)
    for layer, page in units:
        run_ring_unit(roles, layer, page, advanced)


def simulate_state(
    state: np.ndarray, snap: np.ndarray, flags, rows: int, layers: int, cores: int, chunk: int, seed: int = 0
) -> None:
    """All cores' state units chunk by chunk (``state`` / ``snap``: ``[layers, HEADS * rows * 16, 4096]`` uint8 tile pages), random order of chunks."""
    per_chunk = chunk // gc.FP32_TILE
    chunks_per_item = gc.ITEM_BYTES // chunk
    work = []
    for core in range(cores):
        for layer, lane, head in gc.state_units(flags, rows, layers, cores, core):
            for c in range(chunks_per_item):
                work.append((layer, gc.item_page(head, lane, rows) + c * per_chunk))
    random.Random(seed).shuffle(work)
    for layer, page in work:
        state[layer, page : page + per_chunk] = snap[layer, page : page + per_chunk]


def where_chain(layer_tensors: dict, flags, rows: int):
    """The V2 ``GdnShard.commit`` where-chain per layer on logical tensors, mask zero-padded over the tile rows: (a, b, c) at 32 tile rows."""
    mask = torch.zeros(TILE_ROWS, 1, dtype=torch.bool)
    mask[:rows, 0] = torch.as_tensor(np.asarray(flags)[:rows] != 0)
    pad = lambda x: torch.cat([x, torch.zeros(TILE_ROWS - rows, x.shape[1], dtype=x.dtype)])  # noqa: E731
    b, c, w1, w2 = (pad(layer_tensors[n]) for n in ("b", "c", "w1", "w2"))
    return torch.where(mask, c, b), torch.where(mask, w1, c), torch.where(mask, w2, w1)
