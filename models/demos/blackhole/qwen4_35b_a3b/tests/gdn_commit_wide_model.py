# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host model of ``ttnn/fused/gdn_commit/kernels/commit_wide.cpp`` (K-B1): the kernel's page / face-row / unit arithmetic on byte arrays, run on the cores and units in ANY order (no cross-core or cross-RISC
synchronisation exists, so every order must give ``wide.reference_advance``).  ``mutant`` switches ONE deliberate bug into the model (the tests show each is detected).

Tensors as the device holds them: the stacked ring of a layer is ``[W + 3 roles, PAGES, 2048]`` uint8 tile pages (``tests/gdn_commit_model.to_pages``); the dense snapshot slab ``[rows (W - 1) HEADS 16, 4096]`` and the
head-major state ``[HEADS rows 16, 4096]`` are fp32 tile pages (opaque bytes here: the kernel copies whole pages).
"""

from __future__ import annotations

import random

from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_commit_model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import wide as gw

MUTANTS = (
    "src_b_from_n",  # B' <- P[n] instead of P[n + 1]
    "patch_reversed",  # patch order P3, P2, P1 (a source is overwritten before it is read)
    "no_clamp",  # the raw word is used (a garbage word indexes out of the roles)
    "snap_off_by_one",  # state <- S_(n + 1)
    "full_accept_copies",  # adv == W copies a (non-existent) snapshot
    "idle_as_one",  # a word-0 lane is treated as adv 1 (state copied from S_1)
    "snap_lane_stride_w",  # unit index (lane W + n - 1) instead of (lane (W - 1) + n - 1)
    "adv_one_patched",  # n == 1 lanes are patched like n >= 2 (harmless: must still pass)
)
EQUIVALENT = {"adv_one_patched"}


def _n(word: int, W: int, mutant) -> int:
    return int(word) if mutant == "no_clamp" else C.kernel_adv(word, W)


def run_ring_unit(stack, layer: int, page: int, words, rows: int, W: int, mutant=None) -> None:
    """One ring unit: read the pages of the roles seq[1 .. W + 2] (copies = the L1 scratch), patch per lane in the kernel's order, write P1, P2, P3 to the roles A, B, C of the page."""
    P = {s: stack[layer, s, page].copy() for s in range(1, gw.ring_set_pages(W) + 1)}
    for lane in range(rows):
        n = _n(words[lane], W, mutant)
        if n >= 2 or (mutant == "adv_one_patched" and n >= 1):
            order = gw.patch_order(n)
            if mutant == "src_b_from_n":
                order = [(1, n), (2, n), (3, n + 2)]
            if mutant == "patch_reversed":
                order = order[::-1]
            for dst, src in order:
                M.copy_lane(P[dst], P[src], lane)
    for d in range(3):
        stack[layer, d, page] = P[d + 1]


def simulate_ring(stack, words, rows: int, W: int, layers: int, cores: int, seed: int = 0, mutant=None) -> None:
    """All cores' ring units, in a random order (``stack``: ``[layers, W + 3, PAGES, 2048]`` uint8, updated in place)."""
    units = [(layer, page) for core in range(cores) for layer, page in gw.ring_units(layers, cores, core)]
    random.Random(seed).shuffle(units)
    for layer, page in units:
        run_ring_unit(stack, layer, page, words, rows, W, mutant)


def simulate_state(
    state, snaps, words, rows: int, W: int, layers: int, cores: int, chunk: int, seed: int = 0, mutant=None
) -> None:
    """All cores' state units chunk by chunk, random order (``state``: ``[layers, HEADS rows 16, 4096]``, ``snaps``: ``[layers, rows (W - 1) HEADS 16, 4096]`` uint8)."""
    per_chunk = chunk // gw.FP32_TILE
    chunks_per_item = gw.ITEM_BYTES // chunk
    work = []
    w_eff = [C.kernel_adv(words[lane], W) for lane in range(rows)]
    if mutant in ("full_accept_copies", "idle_as_one"):
        words = [(1 if int(w) == 0 else int(w)) if mutant == "idle_as_one" else int(w) for w in words]
    units = []
    for core in range(cores):
        units += [(core, *u) for u in gw.state_units(words, rows, W, layers, cores, core)]
    if mutant == "full_accept_copies":  # every lane with n >= 1 copies, adv == W included
        units = [
            (0, layer, lane, head)
            for layer in range(layers)
            for lane in range(rows)
            if w_eff[lane] >= 1
            for head in range(gw.HEADS)
        ]
    for _, layer, lane, head in units:
        n = C.kernel_adv(words[lane], W)
        if mutant == "snap_off_by_one":
            n += 1
        for c in range(chunks_per_item):
            lane_stride = W if mutant == "snap_lane_stride_w" else W - 1
            sp = ((lane * lane_stride + n - 1) * gw.HEADS + head) * gw.ITEM_TILES + c * per_chunk
            work.append((layer, gw.state_page(head, lane, rows) + c * per_chunk, sp))
    random.Random(seed).shuffle(work)
    for layer, dst, src in work:
        if src + per_chunk > snaps.shape[1]:
            raise IndexError(f"snapshot page {src} outside the slab ({snaps.shape[1]} pages)")
        state[layer, dst : dst + per_chunk] = snaps[layer, src : src + per_chunk]
