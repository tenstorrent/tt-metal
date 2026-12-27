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
from typing import Any

import torch

import ttnn

from .. import gr_span, halfprog, lm_head
from .. import program as fp

NAME = "lanes_head"
BF8, BF16, U32 = ttnn.bfloat8_b, ttnn.bfloat16, ttnn.uint32
ENTRY_WORDS, PAIR_BYTES = 16, 16
TOP_MAX = 32
IN_FLIGHT = 2  # reads of 32 tiles a core
CB_LAND, CB_X, CB_W, CB_LOGITS, CB_PAGE = range(5)  # kernels/lanes_head.h
CB_HELD = 5, 6
DEPTH = lm_head.K_TILES // lm_head.KB  # blocks of a core's stream buffer: a column group
BLOCK_BYTES = lm_head.KB * lm_head.NC * fp.TILE_BYTES[ttnn.bfloat8_b]


def entries(words):
    """``(fp32 logits, column ids)`` of the ``top`` form's page words (an integer torch tensor)."""

    words = words.long() & 0xFFFFFFFF
    rank = words >> 16
    bits = torch.where(rank >= 0x8000, rank ^ 0x8000, 0xFFFF - rank)
    signed = torch.where(bits >= 0x8000, bits - 0x10000, bits) << 16
    values = signed.to(torch.int32).view(torch.float32)
    return values, 0xFFFF - (words & 0xFFFF)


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


@dataclass(frozen=True)
class Held:
    """The first blocks (:data:`BLOCK_BYTES`, in the order they are multiplied) of each of ``cores`` in L1 over several
    heads: a part of the weight that the later ones do not read again. ``regions``: up to two (tensor, blocks), the second's
    behind the first's."""

    regions: tuple
    cores: frozenset

    @staticmethod
    def allocate(span, blocks: int, held: "Held | None" = None) -> "Held":
        """``blocks`` on the head's cores, those of ``held`` among them."""

        regions = () if held is None else held.regions
        more = blocks - sum(own for _, own in regions)
        if more <= 0 or len(regions) == 2:
            raise ValueError(f"{NAME}: {blocks} blocks do not extend the {regions} held")
        cores, size = span.beside, more * BLOCK_BYTES
        shard = ttnn.ShardSpec(halfprog.core_set(cores), [1, size // 4], ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        shape = (1, 1, len(cores), size // 4)
        region = fp.allocate(shape, U32, ttnn.ROW_MAJOR_LAYOUT, span.mesh, config)
        return Held((*regions, (region, more)), frozenset(cores))

    def release(self) -> None:
        for region, _ in self.regions:
            ttnn.deallocate(region)


def consumer(
    span, weight, rows: int, held: Held | None = None, *, fill: bool = False, depth: int = DEPTH, top: int | None = None
):
    """``(consumer, best)``: the head as the ``gr_span.Consumer`` of the final mixer's read, and the ``[1, 1, rows, 16]``
    uint32 ROW_MAJOR pages it fills: per row the largest logit's fp32 bits and its position among the device's columns.
    ``held``: these blocks come from L1; with ``fill`` this call puts the last region's there. ``depth``: blocks of the stream buffer.
    ``top``: pages ``[1, 1, rows, top]`` instead, per row the ``top`` largest logits as words that sort like them (:func:`entries`).
    """

    mesh, cores = span.mesh, span.beside
    if top is not None and (top % 16 or not 16 <= top <= TOP_MAX):
        raise ValueError(f"{NAME} keeps 16 .. {TOP_MAX} logits a row in sixteens, not {top}")
    out = fp.allocate((1, 1, rows, ENTRY_WORDS if top is None else top), U32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    pair_bytes = PAIR_BYTES if top is None else top * 4
    runs, grid = _runs(cores, mesh), halfprog.core_set(cores)
    short, tile = span.rows * 64, fp.TILE_BYTES[BF8]
    regions = () if held is None else held.regions
    kept = [blocks for _, blocks in regions] + [0] * (2 - len(regions))
    if sum(kept) > DEPTH * min(run.groups for run in runs.values()):
        raise ValueError(f"{NAME}: a core has fewer than the {sum(kept)} blocks it is to hold")
    if held is not None and held.cores != frozenset(cores):
        raise ValueError(f"{NAME}: the held blocks are other cores'")
    defines = [("LANES_HEAD_DEPTH", str(depth))]

    def build(hub_noc, started_count):
        first = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in cores[:rows]]
        source = lambda name: fp.kernel_source(NAME, f"{name}.cpp")  # noqa: E731
        compute = fp.compute_kernel(
            source("head_compute"),
            grid,
            [],
            [(ttnn.CoreCoord(*c), [runs[c].groups, *kept]) for c in cores],
            fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest=True,
            defines=defines,
        )
        kernels = [compute]
        for way in (0, 1):
            own = [(i, ttnn.CoreCoord(*c), runs[c]) for i, c in enumerate(cores) if runs[c].noc == way]
            own_set = halfprog.core_set([c for c in cores if runs[c].noc == way])
            stream_rt = [(c, [run.bank, run.first, run.groups, run.step, *kept]) for _, c, run in own]
            stream = fp.data_kernel(
                source("stream"),
                own_set,
                [IN_FLIGHT, len(regions) - 1 if fill else len(CB_HELD)],
                stream_rt,
                processor=1,
                noc=way,
                defines=defines,
            )
            stream.common_runtime_args = [weight.buffer_address(), hub_noc.x, hub_noc.y, started_count]
            pick_rt = [(c, [i, run.column, run.groups, run.step * lm_head.NC]) for i, c, run in own]
            pick_ct = [rows, span.rows, len(cores), *([] if top is None else [top]), *fp.accessor_args(out)]
            pick = fp.data_kernel(
                source("pick" if top is None else "pick_top"),
                own_set,
                pick_ct,
                pick_rt,
                processor=0,
                noc=1 - way,
                defines=defines,
            )
            pick.common_runtime_args = [out.buffer_address(), *(v for p in first for v in (p.x, p.y))]
            kernels += [stream, pick]
        cbs = [
            fp.cb_descriptor(CB_LAND, U32, pair_bytes * len(cores), 1, grid),  # first: one address on every core
            fp.cb_on_tensor(CB_X, span.stage.tensor, BF16, short, lm_head.K_TILES, grid, tile=(span.rows, fp.TILE)),
            fp.cb_descriptor(CB_W, BF8, tile, depth * lm_head.KB * lm_head.NC, grid),
            fp.cb_descriptor(CB_LOGITS, BF16, short, 2 * lm_head.NC, grid, tile=(span.rows, fp.TILE)),
            fp.cb_descriptor(CB_PAGE, U32, max(64, pair_bytes * rows), 1, grid),
        ]
        for cb, (region, blocks) in zip(CB_HELD, regions):
            cbs.append(fp.cb_on_tensor(cb, region, BF8, tile, blocks * lm_head.KB * lm_head.NC, grid))
        return kernels, cbs

    io = (weight, span.stage.tensor, *(region for region, _ in regions), out)
    return gr_span.Consumer(cores, build, io, ((out, None),)), out
