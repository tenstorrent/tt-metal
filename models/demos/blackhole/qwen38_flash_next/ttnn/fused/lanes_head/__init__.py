# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lanes_head``: the LM head and each row's largest logit inside the final mixer's program (``gr_span``), on the cores that
program leaves idle.

The vocabulary weight is by far the longest read of a head, and the mixer needs DRAM only in its first microseconds: from
then on the head's cores stream, and what has arrived when the mixer's rows land in the stage is multiplied at once. No
logits are written: every core keeps the maxima of its columns, and the result is ``vocab_argmax.local_argmax``'s (the same
page per row, ties to the lowest id). The weight is ``lm_head``'s bank-blocked one, the tiles of the chunk weights."""

from __future__ import annotations

from dataclasses import dataclass

import ttnn

from .. import gr_span, halfprog, lm_head
from .. import program as fp

NAME = "lanes_head"
BF8, BF16, U32 = ttnn.bfloat8_b, ttnn.bfloat16, ttnn.uint32
ENTRY_WORDS, PAIR_BYTES = 16, 16
IN_FLIGHT = 2  # reads of 32 tiles a core
CB_LAND, CB_X, CB_W, CB_LOGITS, CB_PAGE = range(5)  # kernels/lanes_head.h


def serves(span, weight, rows: int) -> bool:
    """Whether ``rows`` rows of ``span`` (``gr_span``'s resources) take their head here: the blocked weight is there."""

    return weight is not None and weight.dtype == BF8 and 1 <= rows <= span.rows


@dataclass(frozen=True)
class Run:
    """What a core multiplies: ``groups`` column groups of ``bank``, from group ``first`` on every ``step``-th, read over NoC
    ``noc``."""

    noc: int
    bank: int
    first: int
    groups: int
    step: int

    @property
    def column(self) -> int:
        return (self.bank * lm_head.GROUPS_PER_BANK + self.first) * lm_head.NC


def _runs(cores: list, mesh) -> dict:
    """Every core's :class:`Run`: each bank's cores are the nearest ones to its reader core of either NoC in turn. (On one NoC
    the banks' streams block each other: 480 us for the head instead of 380.)"""

    noc = ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default
    near = [mesh.get_optimal_dram_bank_to_logical_worker_assignment(n, ttnn.MeshCoordinate(0, 0)) for n in noc]
    left, taken = list(cores), [[] for _ in range(lm_head.BANKS)]
    for i in range(len(cores)):
        way, bank = i // lm_head.BANKS % 2, i % lm_head.BANKS
        x, y = int(near[way][bank].x), int(near[way][bank].y)
        core = min(left, key=lambda c: (abs(c[0] - x) + abs(c[1] - y), c))
        left.remove(core)
        taken[bank].append((core, way))
    runs = {}
    for bank, own in enumerate(taken):
        groups = min(lm_head.GROUPS_PER_BANK, lm_head.GROUPS - bank * lm_head.GROUPS_PER_BANK)
        for first, (core, way) in enumerate(own):
            runs[core] = Run(way, bank, first, len(range(first, groups, len(own))), len(own))
    return runs


def consumer(span, weight, rows: int):
    """``(consumer, best)``: the head as the ``gr_span.Consumer`` of the final mixer's read, and the ``[1, 1, rows, 16]``
    uint32 ROW_MAJOR pages it fills: per row the largest logit's fp32 bits and its position among the device's columns.
    """

    mesh, cores = span.mesh, span.beside
    out = fp.allocate((1, 1, rows, ENTRY_WORDS), U32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    runs, grid = _runs(cores, mesh), halfprog.core_set(cores)
    short, tile = span.rows * 64, fp.TILE_BYTES[BF8]

    def build(hub_noc, started_count):
        first = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in cores[:rows]]
        source = lambda name: fp.kernel_source(NAME, f"{name}.cpp")  # noqa: E731
        compute = fp.compute_kernel(
            source("head_compute"),
            grid,
            [],
            [(ttnn.CoreCoord(*c), [runs[c].groups]) for c in cores],
            fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest=True,
        )
        kernels = [compute]
        for way in (0, 1):
            own = [(i, ttnn.CoreCoord(*c), runs[c]) for i, c in enumerate(cores) if runs[c].noc == way]
            own_set = halfprog.core_set([c for c in cores if runs[c].noc == way])
            stream_rt = [(c, [run.bank, run.first, run.groups, run.step]) for _, c, run in own]
            stream = fp.data_kernel(source("stream"), own_set, [IN_FLIGHT], stream_rt, processor=1, noc=way)
            stream.common_runtime_args = [weight.buffer_address(), hub_noc.x, hub_noc.y, started_count]
            pick_rt = [(c, [i, run.column, run.groups, run.step * lm_head.NC]) for i, c, run in own]
            pick_ct = [rows, span.rows, len(cores), *fp.accessor_args(out)]
            pick = fp.data_kernel(source("pick"), own_set, pick_ct, pick_rt, processor=0, noc=1 - way)
            pick.common_runtime_args = [out.buffer_address(), *(v for p in first for v in (p.x, p.y))]
            kernels += [stream, pick]
        cbs = [
            fp.cb_descriptor(CB_LAND, U32, PAIR_BYTES * len(cores), 1, grid),  # first: one address on every core
            fp.cb_on_tensor(CB_X, span.stage.tensor, BF16, short, lm_head.K_TILES, grid, tile=(span.rows, fp.TILE)),
            fp.cb_descriptor(CB_W, BF8, tile, lm_head.K_TILES * lm_head.NC, grid),
            fp.cb_descriptor(CB_LOGITS, BF16, short, 2 * lm_head.NC, grid, tile=(span.rows, fp.TILE)),
            fp.cb_descriptor(CB_PAGE, U32, max(64, PAIR_BYTES * rows), 1, grid),
        ]
        return kernels, cbs

    return gr_span.Consumer(cores, build, (weight, span.stage.tensor, out), ((out, None),)), out
