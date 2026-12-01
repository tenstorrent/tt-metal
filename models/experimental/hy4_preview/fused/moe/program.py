# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip's routed experts for 8 token rows as one program, the picked experts streamed from DRAM (BFP4).

Core roles (kernels/):

    hub (1 core)        x ([8, 6144] as [8, 32] BF16 row tiles) and the routing result ([U, ids | w]) to every core
                        by multicast, then one multicast semaphore increment releases them. Holds the output buffer.
    gate|up (G / bank)  stream their bank's K range ("piece") of a picked expert's pair of gate / up tile columns,
                        custom_mm against x (LoFi, FP32 accumulation), send the two FP32 partial tiles to the unit's
                        finisher. A bank's cores take the bank's pieces of the union round-robin.
    finisher (NF)       sum a unit's S partials (FP32), silu(min(gate, 10)) * clamp(up, +-10) * w[row] -> one BF16
                        [8, 32] activation tile; a slot's P tiles are multicast together to every core; slot i goes
                        to finisher i % NF.
    down (D / bank)     own 24 / D output tile columns; per union slot (in order) stream their columns of the expert's
                        down weights and accumulate act . W into DST, which holds the columns for the whole union;
                        the tiles go to the hub's output buffer at the end.

Every reader core streams only from its own DRAM bank and every bank holds the same bytes of every expert
(layout.py), so the banks are loaded equally for any union. DRAM reads use NOC0, everything else NOC1.

For whoever composes this program (fused/layer_mlp): build it with ``mode="rect", down_per_bank=4`` (place_rect:
every role a few rectangles, launch floor 12.4 us against 53.8 us with the default placement, log mk5_board_10; the
defaults are kept for the older tests and the expert-parallel share). With it a chip has 48 gate|up and 32 down
cores, and the output buffer is complete when hand-over word SEM_OUT of the hub equals ``len(op.all_d)`` (32), not
48. x comes in already normalised. The descriptor is for one chip: a 32-chip program needs one RoutedExperts
placement per chip (the banks' endpoint rows can differ between chips).

Measured on one chip (traced, 20 replays, one synchronize, rectangular placement, share of 1/32): with the routing
given by the host 44.0 / 59.7 / 83.8 / 136.9 us for unions of 8 / 16 / 32 / 64 experts (log mk5_board_10); with
the router on the chip (router=True, router_candidates=True) and the shared expert as a two-term plain slot 98.0 /
116.6 / 148.4 / 202.4 us (log mk5_latency_3), of which the hub releases the expert cores 63 to 68 us after it
starts (scores back after 38 to 43 us, then the top 8 of 8 rows in software; log mk5_latency_4).

Interface to the cross-chip reduce. The chip's partial output is [8, 6144] BF16 in the output buffer, one core's
L1 (here the hub's; the down cores take its core and address as arguments): 192 row tiles of [8, 32], tile n = hidden
columns [32 n, 32 n + 32) as 8 rows x 16 values of columns 0..15, then 8 x 16 of columns 16..31; 512 B a tile,
98304 B in all (8 fabric packets at the mesh's 12352 B payload). Each down core writes its 4 (or 8) adjacent tiles once,
at the end, then increments hand-over word 4 (SEM_OUT) of that core's sync buffer: the output is complete when it
equals the number of down cores (48, or 24, 32). The sum over the chips of a split (tensor parallel: all 32; expert
parallel: all 32, zeros from the chips without a picked expert) is the MoE's routed output, plus the shared expert
when it runs as a plain slot.

What is known about the arithmetic (for fused/fidelity, which owns what custom_mm does to its operands). Every
expert matmul here is custom_mm, LoFi, FP32 accumulation, DefaultSplitAcc (the down matmul DenseSplitAcc with 6 or 8
columns a core), x and the activation as [8, 32] BF16 tiles (in0, SrcB), BFP4 weights (in1, SrcA).
tests/test_routed.py test_stage_accuracy reads single stages out through identity down weights (logs mk5_board_6 and
mk5_board_7, dumps of x / weights / output in generated/hy4_preview/logs/mk5_dump/stage_*.pt):
* the gate and the up sums are 3.1 to 3.3 % rms off exact arithmetic on the same BFP4 weights (gain 0.990), uniformly
  over rows and columns; silu adds nothing, the activation is 4.8 % off, the whole program 5.7 % (PCC 0.9985 against
  exact arithmetic on the BFP4 weights, gain 0.982; 0.981 to 0.982 against the exact weights, random weights);
* it does not come from x's bits: the same 3.0 % with x rounded to 4 significant bits;
* it goes away with weights of one significant bit (+-2^-7): 0.8 %, and 0.6 % with x of 4 bits as well;
* it is there with one product per MVMUL row (x non-zero in every 16th column: 3.4 %) and with a single K tile
  (3.3 %), so it is not the accumulation over K nor the 16-term sum;
* a regression of the error on the weights' mantissa bits or 3-bit codes times x explains none of it, and no K tile
  is missing or doubled.
With the checkpoint's weights the picture is different (tests/test_real.py, layers 1 to 5, the 32 shares of 1/32
run one after the other on one chip and summed, logs mk5_real_3 and mk5_real_4): against exact arithmetic on the
stored weights the sum has PCC 0.99998 (0.6 % rms) and a uniform gain of 0.9862 to 0.9867, for the routed experts
(BFP4), the shared expert (two BFP4 terms) and the whole chip program alike. Against the reference the routed
experts have PCC 0.9887 / 0.9877 / 0.9850 / 0.9825 / 0.9821, which is what the BFP4 format alone gives, and gain
0.973 to 0.976 (the format's 0.986 to 0.990 times the device's 0.9865). So the 3 % above is a property of the
random-weight probes (iid normal weights of std 0.006, one share on its own) that the checkpoint's weights do not
show: errors of 5.7 % a share, independent between the shares, would leave the sum of 32 between 5.7 % (outputs
that add like noise) and 1.0 % (outputs that add coherently) off, not 0.6 %. What in the random weights makes the
difference is not known, and a single share with checkpoint weights has not been compared on its own: test_real.py
dumps the first share's outputs (first_routed, first_shared, first_chip) next to the sums for that.
The FP32 partial sums are unpacked as Tf32 (e8m10) by the finisher, not as BF16 (jit_build/genfiles.cpp:1074).
bias_correction / TRUNCATION_CORRECTION exist for the truncations of a LoFi path but were written before these
probes and are off; nothing here has been measured with them on.

What fused/fidelity found (its GUIDE.md; 2026-11-19): LoFi cuts the row operand to 7 significant bits (BFP4 weights
pass whole), and custom_mm's merge of the split accumulators cuts the second one to BF16; the packer rounds FP32 to
BF16 (it does not cut), and the 3 % of the random-weight probes above is the reference, not the matmul:
layout.to_device_stream creates a sharded tensor, which ttnn rounds to BF16 before BFP4, so the device held other
weights than bfp4_round (host_round=True avoids it; the prepared checkpoint streams are packed on the host and were
never affected). With ``fidelity="p02"`` the expert matmuls run through hifi_mm at the multiplier's phases 0 and 2
with an FP32 merge: against exact arithmetic on the stored weights the summed shares go from 1.5 % rms and gain
0.9864 to 0.25 to 0.29 % and gain 0.9992 (layers 1 to 5: routed, shared and chip program alike), against the
reference the routed gain from 0.973-0.976 to 0.985-0.989 with the PCC and the picks unchanged, at the same traced
latency (99.4 / 115.8 / 154.9 / 205.5 us for unions of 8 / 16 / 32 / 64 against 100.2 / 116.6 / 151.2 / 207.9 in
the same session; logs mk9_moe_real2, mk9_host_real_exact_new, mk9_moe_latency2, mk9_moe_latency_custom). The default
stays custom_mm.

Buffers at the same L1 address on every core (CBs declared on the whole grid, allocated first): x, the meta page,
the activation buffer (by finisher, then its slots in order, P tiles each), the finishers' partial buffer. Cross-core
hand-overs are counters in the meta page, zeroed by the hub's multicast and incremented by NOC atomics, and a few
host-zeroed words per core for the releases (no program semaphores: they cost launch time); every wait on another
core is bounded
(kernels/moe_common.hpp HY4_SPIN_LIMIT) and reported in the status words, so a broken hand-over ends the program with
a wrong output instead of hanging the chip.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import torch

import ttnn

from .layout import (
    BANKS,
    BFP4_TILE_BYTES,
    COLS_PER_BANK,
    K_TILES,
    MAX_SLOTS,
    MAX_UNITS,
    META_IN_WORDS,
    ROWS,
    TILE,
    Share,
)

KERNEL_DIR = Path(__file__).parent / "kernels"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))  # the mock Galaxy compiles and checks, runs nothing
# State on 2026-11-19: the program runs on the board, one chip at a time (tensor-parallel shares of 1/32 and 1/8,
# whole experts, with and without the router; checkpoint layers 1 to 5, logs mk5_real_3 and mk5_real_4). Its first
# three runs (log mk5_board_1) hung chip 0 until the 120 s operation timeout: the hub's NOC1 multicast gave the
# rectangle's corners in ascending order, which stalls the sender on Blackhole (kernels/moe_dm.hpp grid_mcast_addr has
# the rule and its sources). Every NOC wait of the data-movement kernels is bounded since. A variant that has not run
# on the board (another placement, new defines, more than one chip) is new kernel code there, so running on the
# device stays an explicit decision:
BOARD_GATE = (
    "fused/moe runs on the device only with HY4_MOE_BOARD=1 (see program.py: a hand-over that never arrives used to "
    "hang the chip, log mk5_board_1). Run a variant that is new on the board alone, smallest case first "
    "(tests/test_routed.py -k 'tp32 and U1'), with a short TT_METAL_OPERATION_TIMEOUT_SECONDS, and check the status "
    "words."
)
ROW_TILE = 2 * TILE * ROWS  # bytes of a [8, 32] BF16 tile
ROW_TILE_F32 = 2 * ROW_TILE
META_PAGE = 2 * META_IN_WORDS + 4 * MAX_SLOTS + 4 * MAX_UNITS + 64  # kernels/moe_common.hpp META_PAGE_BYTES
MAX_PACKET = 16384
GATE_UP_KB = 48  # K tiles per gate | up block: 96 tiles = 55296 B = 4 packets of 13824 B
IDLE = 0xFFFF  # CFG_INDEX of a core that runs a role's kernels with no work (kernels/moe_common.hpp)
ROWBUF_WORDS = (2 * ROWS * 112 + 64) // 4  # kernels/router_pick.hpp ROWBUF_BYTES
ROWS16 = 2 * ROWS  # RoutedExperts(rows=16): [16, 32] row tiles, one pass of the weights for 16 token rows
ROUTER_COLS = 8  # router cores (tile columns of the router's weight); 16 rows: core c finishes rows c and c + 8


def rowbuf_words(rows):
    """kernels/router_pick.hpp ROWBUF_BYTES / 4: 8 receive and 8 send slots, the row results' staging."""
    return ROWBUF_WORDS if rows == ROWS else (2 * ROUTER_COLS * 112 + 128) // 4


def meta_page(rows):
    """kernels/moe_common.hpp META_PAGE_BYTES for ROWS = rows."""
    return 2 * (128 + rows * MAX_SLOTS) + 4 * MAX_SLOTS + 4 * MAX_UNITS + 64
SCAN_BYTES = 8 * ROW_TILE_F32 + 1024  # kernels/router_pick.hpp SCAN_BYTES
EVENT_WORDS = 96  # probe "events": words per core (0..63 a core's own events, 64..79 counter_dump.cpp, 80.. down cores)
ROW_IDLE = 0xFFFF  # row_mask: what the picks buffer holds as the ids of a row that does not decode (weights 0)

CB_X, CB_META, CB_ACT, CB_PART, CB_CTL, CB_W, CB_SC, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 16
CB_SCAN = 7  # router cores, router_scan: the columns' score tiles and the bias (kernels/router_pick.hpp)
# RoutedExperts(fidelity=...): "custom_mm" is the tree's LoFi matmul as the kernels were written; the others run the
# expert matmuls through hifi_mm (fused/fidelity/kernels/hifi_mm.h, GUIDE.md) with (passes, phase step) and add the
# split accumulators in FP32. "p02" (the multiplier's phases 0 and 2) takes a BFP4 weight and a BF16 row operand
# whole: it is the setting for this program, and it costs about as much as LoFi (the second pass hides under the
# unpack of the weights).
FIDELITY = {"lofi": (1, 1), "hifi2": (2, 1), "hifi3": (3, 1), "hifi4": (4, 1), "p02": (2, 2)}

# A float with uniformly distributed lower bits loses on average 2^-n * 0.7213 (= E[1 / mantissa]) of its value when it
# is cut to n significant bits. The LoFi path cuts three times toward zero: x's 8th bit in the gate | up matmul
# (2^-8), the FP32 partial sums when they are unpacked as BF16 (2^-8), and the activation when it is packed as BF16
# and its 8th bit is dropped by the down matmul (2 * 2^-8). The corrections are the reciprocals of the mean loss.
_CUT = 2.0**-8 * 0.7213
TRUNCATION_CORRECTION = (1.0 / (1.0 - 2 * _CUT), 1.0 / (1.0 - 2 * _CUT))


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def packets(block_bytes):
    """Fewest equal NOC packets (multiples of 64 B, at most 16 KB) a block splits into."""
    for n in range(-(-block_bytes // MAX_PACKET), block_bytes + 1):
        if block_bytes % n == 0 and (block_bytes // n) % 64 == 0:
            return n
    raise ValueError(block_bytes)


def bank_anchors(device):
    """The logical worker core next to each DRAM bank's NOC0 endpoint."""
    try:
        a = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    except TypeError:
        a = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, 0))
    return [a[b] for b in sorted(a)] if isinstance(a, dict) else list(a)


@dataclass
class Placement:
    """Logical cores of a chip by role. readers[bank] = that bank's streaming cores, nearest its anchor first."""

    grid: tuple
    readers: dict
    spare: list
    noc: dict = field(default_factory=dict)
    # mode "rect": idle cores that only make a role's core set a rectangle (they run the role's kernels with no
    # work), and where the hub, the finishers and the router cores go so that each is one rectangle too
    idle_gate_up: list = field(default_factory=list)
    idle_down: list = field(default_factory=list)
    hub: object = None
    finisher_cells: list = field(default_factory=list)
    router_cells: list = field(default_factory=list)

    def describe(self):
        return {b: [(c.x, c.y) for c in cs] for b, cs in self.readers.items()}


def place(device, per_bank, banks=None, mode="side", split=None):
    """per_bank reader cores for each DRAM bank in ``banks`` (default all).

    NOC0 routes a DRAM read's data east along the row of the bank's endpoint, then south down the reader's column.
    mode "side": a bank takes cores on its own side of the chip (the columns from its anchor to the next DRAM
    column), rows at and below its anchor row first (the short way round for NOC0), nearest first. mode "row": the
    anchor's row first across the whole chip, then the rows below. mode "any": nearest by wrap-around NOC0 distance.
    mode "block" (measurement only): cores in grid order regardless of the banks, the first `split` of every bank
    in one block of rows and the rest in the next.
    Banks pick in turn, one core each, so no bank is left with only far cores.
    """
    grid = device.compute_with_storage_grid_size()
    anchors = bank_anchors(device)
    banks = list(range(len(anchors))) if banks is None else list(banks)
    noc = {
        (x, y): device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(grid.x) for y in range(grid.y)
    }
    # The multicast rectangle is the NOC box of the logical grid: it must hold no Tensix core outside the grid
    # (columns 8 and 9 of Blackhole are the router-only and the DRAM column).
    xs = [noc[(x, 0)].x for x in range(grid.x)]
    ys = [noc[(0, y)].y for y in range(grid.y)]
    assert xs == [x for x in range(xs[0], xs[-1] + 1) if x not in (8, 9)], f"worker columns are not a NOC box: {xs}"
    assert ys == list(range(ys[0], ys[0] + grid.y)), f"worker rows are not a NOC box: {ys}"
    assert all(noc[(x, y)].x == xs[x] and noc[(x, y)].y == ys[y] for x in range(grid.x) for y in range(grid.y))
    anchor_cols = sorted({anchors[b].x for b in range(len(anchors))})

    def segment(b):
        ax = anchors[b].x
        later = [c for c in anchor_cols if c > ax]
        return range(ax, later[0] if later else grid.x)

    def cost(b, x, y):
        ax, ay = anchors[b].x, anchors[b].y
        dy = (y - ay) % grid.y  # rows below the anchor, wrapping
        dx = (x - ax) % grid.x
        if mode == "side":
            return (0 if x in segment(b) else 1, dy, dx)
        if mode == "row":
            return (dy, dx)
        return (dx + dy, dy)

    order = {
        b: sorted(((x, y) for x in range(grid.x) for y in range(grid.y)), key=lambda c: cost(b, *c)) for b in banks
    }
    used, readers = set(), {b: [] for b in banks}
    if mode == "block":
        # measurement only: the cores in grid order, whatever their bank's endpoint: each role is whole rows
        cells = [(x, y) for y in range(grid.y) for x in range(grid.x)]
        first = split if split is not None else per_bank // 2
        n1, n2 = first * len(banks), (per_bank - first) * len(banks)
        for i, b in enumerate(banks):
            mine = (
                cells[i * first : (i + 1) * first]
                + cells[n1 + i * (per_bank - first) : n1 + (i + 1) * (per_bank - first)]
            )
            readers[b] = [ttnn.CoreCoord(*c) for c in mine]
            used.update(mine)
    for _ in range(per_bank if mode != "block" else 0):
        for b in banks:
            c = next(c for c in order[b] if c not in used)
            used.add(c)
            readers[b].append(ttnn.CoreCoord(*c))
    spare = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in used]
    return Placement((grid.x, grid.y), readers, spare, noc)


def place_rect(device, gate_up_cols=3, down_cols=2, rows_per_bank=2):
    """Bank-local AND rectangular: launching a program costs time per core range of every kernel group (53.8 us for
    this program with the readers nearest their banks in about 29 ranges, 9.8 us with every role as whole rows: log
    mk5_board_9), so every role is a few rectangles here.

    A side of the chip is the columns from a DRAM column's first worker column to the next DRAM column. On each
    side the gate|up cores are the first gate_up_cols columns and the down cores the next down_cols columns, over ALL
    rows: two rectangles per role. A bank owns rows_per_bank rows of its side: its endpoint's row and the next free
    rows below it (NOC0 carries a read east along the endpoint's row, then south; the last bank of a side wraps to
    the first free rows). Rows of a side that no bank owns hold idle cores: they run their role's kernels with an
    empty work list, which costs nothing but keeps the role one rectangle. The hub, the finishers and the router
    cores are columns of the first side's unused columns."""
    grid = device.compute_with_storage_grid_size()
    anchors = bank_anchors(device)
    noc = {
        (x, y): device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(grid.x) for y in range(grid.y)
    }
    xs = [noc[(x, 0)].x for x in range(grid.x)]
    ys = [noc[(0, y)].y for y in range(grid.y)]
    assert xs == [x for x in range(xs[0], xs[-1] + 1) if x not in (8, 9)], f"worker columns are not a NOC box: {xs}"
    assert ys == list(range(ys[0], ys[0] + grid.y)), f"worker rows are not a NOC box: {ys}"
    side_cols = sorted({a.x for a in anchors})
    readers, idle_g, idle_d, free_cols = {}, [], [], {}
    for i, x0 in enumerate(side_cols):
        x1 = side_cols[i + 1] if i + 1 < len(side_cols) else grid.x
        assert x1 - x0 >= gate_up_cols + down_cols, f"side at column {x0} has {x1 - x0} columns"
        g_cols = list(range(x0, x0 + gate_up_cols))
        d_cols = list(range(x0 + gate_up_cols, x0 + gate_up_cols + down_cols))
        free_cols[x0] = list(range(x0 + gate_up_cols + down_cols, x1))
        mine = sorted((b for b in range(len(anchors)) if anchors[b].x == x0), key=lambda b: anchors[b].y)
        assert len(mine) * rows_per_bank <= grid.y
        taken = {anchors[b].y for b in mine}
        rows = {b: [anchors[b].y] for b in mine}
        for b in mine:  # the next free rows below the endpoint's row, wrapping
            y = anchors[b].y
            while len(rows[b]) < rows_per_bank:
                y = (y + 1) % grid.y
                if y not in taken:
                    taken.add(y)
                    rows[b].append(y)
        for b in mine:
            g = [ttnn.CoreCoord(x, y) for y in rows[b] for x in g_cols]
            d = [ttnn.CoreCoord(x, y) for y in rows[b] for x in d_cols]
            readers[b] = g + d
        idle_rows = [y for y in range(grid.y) if y not in taken]
        idle_g += [ttnn.CoreCoord(x, y) for y in idle_rows for x in g_cols]
        idle_d += [ttnn.CoreCoord(x, y) for y in idle_rows for x in d_cols]
    free = free_cols[side_cols[0]]
    assert len(free) >= 2, "the hub, the finishers and the router cores need two free columns on the first side"
    hub = ttnn.CoreCoord(free[0], grid.y - 1)
    finisher_cells = [ttnn.CoreCoord(free[0], y) for y in range(grid.y - 1)]
    router_cells = [ttnn.CoreCoord(free[1], y) for y in range(grid.y)]
    used = {(c.x, c.y) for cs in readers.values() for c in cs} | {(c.x, c.y) for c in idle_g + idle_d}
    spare = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in used]
    return Placement((grid.x, grid.y), readers, spare, noc, idle_g, idle_d, hub, finisher_cells, router_cells)


def _crs(cores):
    out = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[0])])
    for c in cores[1:]:
        out = out.merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]))
    return out


def hub_tensor(device, hub, data, dtype):
    """A row-major tensor in the hub core's L1 (one shard)."""
    shard = ttnn.ShardSpec(_crs([hub]), list(data.shape), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.from_torch(
        data,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard),
    )


class RoutedExperts:
    """The program of one chip. ``share``: what the chip holds of an expert (layout.Share); ``max_slots``: the
    largest union it is built for (buffer sizes)."""

    BIAS_ARG = 6  # bias_rt: the hub's runtime arguments 6 .. 6 + E - 1 are the bias

    def __init__(
        self,
        device,
        share: Share,
        max_slots=None,
        gate_up_per_bank=6,
        down_per_bank=6,
        finishers=6,
        banks=None,
        mode="side",
        gate_up_ring=(3, 1),
        down_ring=None,
        spin_limit=None,
        defines=(),
        router=False,
        num_experts=256,
        expert_base=0,
        expert_count=None,
        n_plain=0,
        plain_id0=None,
        plain_terms=1,
        bias_correction=(1.0, 1.0),
        router_candidates=False,
        dummy_semaphores=0,
        fidelity="custom_mm",
        stream_rt=False,
        bias_rt=False,
        hub_tensors=None,
        row_mask=False,
        probes=(),
        fin_count="atomic",
        router_mm="matmul",
        router_prefetch=0,
        router_prefetch_delay=0,
        fin_scale_early=False,
        hub_go="atomic",
        router_scan=False,
        plain_early=False,
        pre_slots=0,
        early_delay=0,
        router_rows=False,
        router_cut2=False,
        rows=ROWS,
        role_buffers=None,
        relocate=None,
        tensors_from=None,
        out_split=False,
    ):
        """router: the hub runs the router on the chip (8 router cores, one per 32 experts; set_router gives it the
        weights) instead of taking the routing result from the host. expert_base / expert_count: the chip's own
        experts among the router's num_experts (expert parallel; default all), numbered from expert_base in the
        weight streams. n_plain / plain_id0: always-on plain slots the router appends to the union (the shared
        expert: stream entry plain_id0). plain_terms = 2: a plain slot's weights are stored as two consecutive
        stream entries, two BFP4 terms whose sum the matmuls accumulate (layout.two_terms): the accuracy of BFP8 at
        LoFi, for the shared expert and the dense FFN. bias_correction = (k_in, k_act): factors the finisher applies
        to the gate / up sums and to the activation against the truncations of the LoFi path (TRUNCATION_CORRECTION;
        1.0 = off).
        fidelity: "custom_mm" (default: the kernels as they were, bit for bit) or a key of FIDELITY: the gate|up and
        down matmuls through hifi_mm at that pass schedule with the FP32 merge of the split accumulators
        (kernels/gate_up_compute_hifi.cpp, down_compute_hifi.cpp); "p02" is the one to use. Nothing else changes:
        the same cores, buffers, streams, hand-overs, finishers and output layout."""
        assert fidelity == "custom_mm" or fidelity in FIDELITY, fidelity
        self.fidelity = fidelity
        # rows: token rows of a pass, 8 (default: every kernel and buffer as it was) or 16: the row tile is [16, 32]
        # (x, the partial sums, the activations, the output: twice the bytes each) and the three matmuls run through
        # hifi_mm16 (fused/fidelity/kernels/hifi_mm.h: 8 MVMULs per K tile, output tile and pass on the same weight
        # tile, a whole 32-row DEST slot per output tile, nothing to merge), so the weights are streamed ONCE for the
        # 16 rows. The union is one list over the 16 rows; the row mask has 16 bits; router core c finishes rows c
        # and c + 8 (router_scan). Needs role_buffers (the three large buffers do not fit as whole-grid buffers).
        assert rows in (ROWS, ROWS16), rows
        self.n_rows = rows  # (self.rows is the row mask's word, below)
        self.row_tile, self.row_tile_f32 = 2 * TILE * rows, 4 * TILE * rows
        # role_buffers: x, the activation buffer and the finishers' partial buffer each on the cores that read it
        # instead of on the whole grid (default: on at 16 rows, off at 8: the buffers as they were). The three are
        # declared right behind the two small whole-grid buffers on disjoint core sets that cover the grid, so the
        # program's allocator gives all three the SAME address (tt_metal/impl/program/program_allocation_support.cpp
        # allocate_dfb: a buffer starts at the highest end among its own core ranges):
        #     the activation buffer   the down cores' rectangles (act_rects: the down columns of each side, working
        #                             or not) and the hub (the relay's source)
        #     the partial buffer      the finishers
        #     x                       every other core (gate|up and router cores read it)
        # A kernel that writes into another role's buffer takes that address from its OWN buffer's (gate|up writer:
        # its x for the finishers' partial buffer; finisher: its partial buffer for the hub's activation buffer; hub:
        # its activation buffer for x on the grid). The hub's multicast of x still covers the whole grid: on a down
        # core or a finisher it lands in the first bytes of that core's own large buffer, before the release, when
        # nothing of this launch is in it. Only the relay's multicasts of activation tiles and of their counters are
        # confined, to the down rectangles (kernels/fin_relay.hpp FIN_RELAY_RECTS): needs fin_count="relay".
        self.role_buffers = (rows != ROWS) if role_buffers is None else bool(role_buffers)
        assert rows == ROWS or self.role_buffers, "16 rows: the large buffers per role"
        assert not self.role_buffers or (fin_count == "relay" and mode == "rect"), "role_buffers: relay, mode rect"
        assert rows == ROWS or (fidelity != "custom_mm" and router and router_scan), "16 rows: hifi_mm16, router_scan"
        # out_split (16 rows): the output buffer holds two 8-row payloads (rows 0..7, then rows 8..15, each as
        # [8, 32] row tiles) instead of 192 [16, 32] tiles: a down core writes each tile's four half faces to their
        # places (kernels/down_writer.cpp HY4_OUT_SPLIT). The same bytes in another order, for a consumer that takes
        # the two row blocks apart (the layer program's two sites).
        assert not out_split or rows == ROWS16, "out_split: 16 rows"
        self.out_split = bool(out_split)
        # out_rows (set by the caller around ``descriptor``; None: the rows of the pass): the token rows of the
        # OUTPUT the down cores leave in the hub's output buffer. 4 (the half-height program set, fused/layer_mlp
        # MlpLayer.rows4: a pass whose rows in use are token rows 0..3): the down cores' output buffer holds [4, 32]
        # row tiles, so their packer takes rows 0..3 of the tiles the 8-row arithmetic left in DEST and the output
        # buffer is 192 tiles of 256 B (kernels/down_writer.cpp HY4_OUT_ROWS). Nothing else of the program differs:
        # x, the router, the activation and every sum are the 8-row program's, rows 0..3 of the output its bits.
        self.out_rows = None
        # One program for many layers (fused/model). stream_rt: every stream reader takes its stream's address as a
        # common runtime argument of the launch (the gate|up, down and router streams given to descriptor() / held
        # in w_router) instead of from its sync words. bias_rt: the hub takes the router's bias as runtime arguments
        # (bias_values, set by set_router or by the caller) and writes its bias buffer itself.
        # hub_tensors: {"x", "out", "meta", "status", "scores", "bias", "picks", "cand": tensor or an object with
        # buffer_address()} the caller owns (another instance's, or ranges of its own L1); the rest are made here.
        self.stream_rt, self.bias_rt = stream_rt, bias_rt
        self.bias_values = None
        self._given = dict(hub_tensors or {})
        # row_mask (with router): the rows that decode in a pass are the set bits of a host-written word in the hub's
        # L1 (self.rows, hub_tensors key "rows"; set_rows; all rows at construction). A row whose bit is clear picks
        # nothing: no top-8, nothing in the union, weight 0 on every slot (the plain slots too), so its output row is
        # zero and its picks read ROW_IDLE. Without it every row picks 8 experts whatever it holds.
        assert not row_mask or router, "row_mask is the router's"
        self.row_mask = row_mask
        # plain_early (goal50/mlp2; off by default): on a chip that has plain slots (n_plain > 0 when its descriptor
        # is built) they are the union's FIRST slots instead of its last, so the cores that take them are known
        # without the router: the streamers read the plain item from the launch on (a gate|up core's first two
        # blocks, a down core's whole item), the gate|up cores compute its partial sums as soon as x is on the chip,
        # and at the release only its hand-over to the finisher and its down product are left. On the shared
        # expert's group that takes the shared expert's weight bytes (two slots) out of the time after the release.
        # A chip without plain slots builds the kernels as they were.
        # pre_slots = N (implies plain_early; at most the gate|up cores of a bank): the union's first N slots of
        # EVERY chip are fixed before the router runs: its plain slots, then N - n_plain guessed routed experts
        # (``pre_ids``: local ids of the chip's experts, set before a chip's descriptor is built; they travel as
        # common runtime arguments of the hub and of the gate|up streamer, so one program serves every layer's
        # guesses). Gate|up core j of each bank computes early slot j before the release. A guess that no row
        # picked stays a slot of weight 0 (the finisher makes zero tiles of it, the down cores skip it); a guess
        # that was picked has only its hand-over and its down product left after the release. The output is the
        # same sum with the slots in another order.
        self.pre_slots = min(int(pre_slots), gate_up_per_bank)
        self.pre_ids = None  # None: the chip's first experts
        # early_delay: wall-clock cycles an expert streamer waits after the launch before the first read of its
        # early item (the layer program's root, whose site cores fetch from DRAM at the launch)
        self.early_delay = int(early_delay)
        self.plain_early = bool(plain_early) or self.pre_slots > 0
        if self.pre_slots and tuple(gate_up_ring) == (3, 1):
            # a guessed expert's item is 4 blocks at a share of 1/8: with a ring of 4 the whole item has left DRAM
            # before x is on the chip, so no early read shares the banks with the router's last weight tiles (with
            # 3 the router phase was 2 to 5 us longer, log g50n_b_lat_st). + 55,296 B on a gate|up core, which
            # stays under the router core's buffer set.
            gate_up_ring = (4, 1)
        if self.plain_early:
            assert router and plain_terms == 2 and rows == ROWS and fidelity != "custom_mm", "plain_early: the routed MoE at 8 rows, two-term plain slots, the hifi kernels"
        # fin_count: how a finisher tells the chip that a slot's activation tiles are in place. "atomic" (as it was): a
        # multicast atomic increment of its counter; "write": a multicast write of the counter's new value (the
        # finisher is the counter's only writer). With six finishers a multicast atomic waits 5 to 65 us in its command
        # buffer behind the other finishers' multicasts, a write does not; kernels/finish_writer.cpp FIN_COUNT_WRITE.
        # "write_flush" / "atomic_flush": the counter's multicast only once every core has acknowledged the tiles'
        # (a bounded wait for the acknowledgements between the two).
        # "relay": the finishers do not multicast at all. Each sends its slots and its running total to the hub by
        # unicast writes and the hub, one core, multicasts them (kernels/fin_relay.hpp): several cores' multicasts in
        # flight at once are what holds a slot back for 5 to 63 us; a lone multicaster's take 0.6 us.
        assert fin_count in ("atomic", "write", "write_flush", "atomic_flush", "relay"), fin_count
        self.fin_count = fin_count
        # router_mm: the router cores' matmul. "matmul": the standard matmul at HiFi4 (as it was; 31 us for the 192 K
        # tiles with the weights resident: its own instruction stream is the bound, log mlpt_rt_noread). "hifi4":
        # the experts' row matmul at all four fidelity phases with split accumulators and the FP32 merge
        # (kernels/router_compute_hifi.cpp); "hifi4_plain": the same with one accumulator (every K tile added in
        # order). The products are the same whole BF16 x BF16 products; the order of the FP32 additions differs.
        assert router_mm in ("matmul", "hifi4", "hifi4_plain"), router_mm
        self.router_mm = router_mm
        # router_prefetch: K tiles of the router's weights (a multiple of 48 or of 32, at most 192; 0 = off) a
        # router core's reader buffers from the kernel's START instead of streaming after x has arrived: the weights do
        # not depend on x and a chip waits 24 to 138 us for it. The reader then streams whatever happens and the
        # compute kernel always takes every block (ROUTER_DRAIN), also when the start word never came.
        assert (router_prefetch % 48 == 0 or router_prefetch % 32 == 0) and 0 <= router_prefetch <= K_TILES, router_prefetch
        self.router_prefetch = router_prefetch
        # router_prefetch_delay: wall-clock cycles (1350 per us) the prefetching reader waits after its kernel's start
        # before its first read. For a chip whose other cores read DRAM at the launch: on the layer program's root the
        # prefetch of the 8 router cores slowed the iHC site's fetch of its fn pages by 10 us (site 33.3 -> 43.1 us,
        # log g50m_lat_full), which is 10 us on every chip's x.
        assert router_prefetch_delay == 0 or router_prefetch, "router_prefetch_delay is a form of router_prefetch"
        self.router_prefetch_delay = int(router_prefetch_delay)
        # fin_scale_early: a finisher builds the scale tile of its next slot as soon as its buffer has room (the
        # weights are in the meta page since the release) instead of when the slot's first partial sum arrives: the
        # 256 word stores are 3.4 us in front of the chip's last slot (kernels/finish_writer.cpp FIN_SCALE_EARLY).
        self.fin_scale_early = bool(fin_scale_early)
        # hub_go (with router): "atomic" (as it was): the hub waits for the acknowledgements of x (of the meta page)
        # on all cores and then issues the router cores' start word (the release) as a multicast atomic increment,
        # whose acknowledgements it waits for too. "write": each word is a 4-byte multicast write of 1 issued right
        # behind the data through the same command buffer (kernels/moe_dm.hpp grid_mcast_word; the pattern of the
        # relay's counters): the cores read the data only after they have seen the word, and the word cannot overtake
        # the data. The words' readers compare (>= 1) and clear, so a value is as good as a count.
        assert hub_go in ("atomic", "write") and (hub_go == "atomic" or router), hub_go
        self.hub_go = hub_go
        # router_rows (with router_candidates): the top 8 of row r is finished on router core r, the 8 rows at once,
        # instead of one after the other on the hub (kernels/router_writer.cpp ROUTER_ROWS, router_pick.hpp). The
        # merge and the weight arithmetic are the hub's, statement for statement: the same picks, order and weights.
        assert not router_rows or (router and router_candidates and num_experts // TILE == ROUTER_COLS), "router_rows: 8 router cores"
        self.router_rows = router_rows
        # router_cut2 (with router_rows): a router core's NCRISC, idle once the weights are in, cuts the upper half
        # of the rows while its BRISC cuts and sends the lower half (the cut of 256 candidates is 19 us on one RISC).
        assert not router_cut2 or router_rows, "router_cut2 is a form of router_rows"
        # (The stall once pinned on row_mask together with router_cut2 was neither's: router_prefetch's reader took
        # a count from a control word nobody writes in that form: kernels/stream_reader.cpp, STREAM_FIXED. The two
        # run together.)
        self.router_cut2 = router_cut2
        # router_scan (with router_cut2): router core r finishes row r from all 256 scores. Every core sends its
        # score tile to the other seven and each of its two data-movement RISCs takes the 8 best of the row over
        # four columns (kernels/router_writer.cpp ROUTER_SCAN, stream_reader.cpp STREAM_THEN_SCAN, router_pick.hpp
        # scan_column): the same keys in the same order, so the same picks and weights, with about 30 insertions a
        # RISC in place of about 76 and no merge of 64 candidates.
        assert not router_scan or router_cut2, "router_scan is a form of router_cut2"
        self.router_scan = bool(router_scan)
        # probes: measurement only. "fin_prof" (with the HY4_TIMING define): every finisher leaves where its time
        # went in its own sync words (read_fin_prof). "router_noread": the router cores' stream reader hands compute
        # whatever its ring holds without reading (the scores are then meaningless: what the scores cost without
        # the stream).
        # "events" (with HY4_TIMING): every finisher's multicasts and every gate|up core's hand-overs with their wall
        # clock, in a probe buffer of 64 words a core (read_events).
        # "router_stamps" (with HY4_TIMING): every router core's cycles from x to its score tile and to its end.
        # Test only: "no_start" the hub does not send the router cores' start word (their bounded wait runs out);
        # "end_marks" the router cores' reader and compute leave a word when they end (read_end_marks).
        # "stream_stamps" (with router_stamps, not router_cut2): the router cores' reader leaves its clock when its
        # last block is pushed and when compute has taken every block (read_stream_steps).
        # "late_x" (test only): the hub sends x 60 us after its start, as in the layer program.
        # "ctl_zero" (test only): a router core's prefetching reader zeroes its control words first, the worst an
        # earlier program can have left there; "plain_ctl" (test only, with ctl_zero: it does not end): the reader
        # takes the plain-slot count from that word, as it did before 2026-11-26.
        # "trail": every data-movement RISC leaves where it is in 16 words of its core (self.trail, read_trail; HY4_MARK
        # in the kernels): for a dump of L1 after a launch that did not end.
        assert set(probes) <= {"fin_prof", "router_noread", "events", "router_stamps", "no_start", "end_marks", "stream_stamps", "late_x", "trail", "ctl_zero", "plain_ctl"}, probes
        assert "stream_stamps" not in probes or ("router_stamps" in probes and not router_cut2)
        self.probes = tuple(probes)
        self.bias_correction = bias_correction
        # the router cores cut their 32 experts to each row's 8 best; the hub merges 8 lists instead of scanning 256
        self.router_candidates = router_candidates
        self.dummy_semaphores = dummy_semaphores  # measurement only: program semaphores nobody uses
        self.device, self.share = device, share
        self.router = router
        self.num_experts = num_experts
        self.expert_base = expert_base
        self.expert_count = num_experts if expert_count is None else expert_count
        self.n_plain = n_plain
        self.plain_id0 = self.expert_count if plain_id0 is None else plain_id0
        self.router_cols = num_experts // TILE
        P, S = share.P, share.S
        if max_slots is None:  # 8 rows x 8 picks and the plain slots, as far as the buffers go
            max_slots = min(64 + n_plain, MAX_UNITS // P)
        self.max_slots = max_slots
        self.max_units = max_slots * P
        assert max_slots <= MAX_SLOTS and self.max_units <= MAX_UNITS, (max_slots, P)
        assert COLS_PER_BANK % down_per_bank == 0
        self.cols = COLS_PER_BANK // down_per_bank
        assert self.cols <= 8
        self.G, self.D, self.NF = gate_up_per_bank, down_per_bank, finishers
        self.banks = list(range(BANKS)) if banks is None else list(banks)
        n_router = self.router_cols if router else 0
        if mode == "rect":
            assert banks is None and self.G % 2 == 0 and self.D % 2 == 0, "mode rect: all banks, two rows a bank"
            self.placement = pl = place_rect(device, self.G // 2, self.D // 2)
            assert finishers <= len(pl.finisher_cells) and n_router <= len(pl.router_cells)
            self.hub = pl.hub
            self.fin = pl.finisher_cells[:finishers]
            self.r_cores = pl.router_cells[:n_router]
        else:
            self.placement = pl = place(device, self.G + self.D, self.banks, mode, split=self.G)
            assert len(pl.spare) >= 1 + finishers + n_router, f"{len(pl.spare)} spare cores: hub, finishers, router"
            self.hub = pl.spare[0]
            self.fin = pl.spare[1 : 1 + finishers]
            self.r_cores = pl.spare[1 + finishers : 1 + finishers + n_router]
        # relocate: {(x, y): (x2, y2) or None} over the rectangular placement (for a chip whose other kernels need
        # cores of it: the layer program's root at 16 rows). A working core moves to an IDLE core of its role (which
        # leaves the idle list); a core mapped to None, or an idle one named as a key, leaves the placement.
        if relocate:
            assert mode == "rect"
            move = {tuple(k): (None if v is None else tuple(v)) for k, v in relocate.items()}
            xy = lambda c: (c.x, c.y)
            targets = {v for v in move.values() if v is not None}
            idle = {xy(c) for c in pl.idle_gate_up + pl.idle_down}
            assert targets <= idle and not (targets & set(move)), "relocate: onto idle cores of the role"
            for b in pl.readers:
                for i, c in enumerate(pl.readers[b]):
                    if xy(c) in move:
                        to = move[xy(c)]
                        assert to is not None, f"relocate: working core {xy(c)} needs a target"
                        kind = pl.idle_gate_up if i < self.G else pl.idle_down
                        assert to in {xy(k) for k in kind}, f"relocate: {to} is not an idle core of {xy(c)}'s role"
                        pl.readers[b][i] = ttnn.CoreCoord(*to)
            gone = targets | set(move)
            pl.idle_gate_up = [c for c in pl.idle_gate_up if xy(c) not in gone]
            pl.idle_down = [c for c in pl.idle_down if xy(c) not in gone]
        self.g_cores = {b: pl.readers[b][: self.G] for b in self.banks}
        self.d_cores = {b: pl.readers[b][self.G :] for b in self.banks}
        self.all_g = [c for b in self.banks for c in self.g_cores[b]]
        self.all_d = [c for b in self.banks for c in self.d_cores[b]]
        # the cores that run a role's kernels: the working ones and the idle ones that complete the rectangles
        self.g_kernel_cores = self.all_g + list(pl.idle_gate_up)
        self.d_kernel_cores = self.all_d + list(pl.idle_down)
        # role_buffers: the rectangles of the down cores (logical corners; each a NoC box) the relay multicasts to
        self.act_rects = []
        if self.role_buffers:
            for r in _crs(self.d_kernel_cores).ranges():
                a, b = (r.start.x, r.start.y), (r.end.x, r.end.y)
                na, nb = pl.noc[a], pl.noc[b]
                assert (nb.x - na.x, nb.y - na.y) == (b[0] - a[0], b[1] - a[1]), f"down rectangle {a}..{b}: no NoC box"
                self.act_rects.append((a, b))
            self.act_cores = [ttnn.CoreCoord(x, y) for (x0, y0), (x1, y1) in self.act_rects
                              for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]  # fmt: skip
            assert {(c.x, c.y) for c in self.act_cores} == {(c.x, c.y) for c in self.d_kernel_cores}
            assert len(self.act_rects) <= 4, self.act_rects
        self.grid_crs = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(pl.grid[0] - 1, pl.grid[1] - 1))]
        )
        self.gate_up_ring = gate_up_ring
        # down: one block per expert (cols * P tiles); small blocks need a deep ring to keep DRAM requests in flight
        self.down_block = self.cols * P * BFP4_TILE_BYTES
        if down_ring is None:
            n = max(3, min(12, -(-65536 // self.down_block)))
            down_ring = (n, n - 2)
        self.down_ring = down_ring
        self.defines = [("ROWS", str(rows))] + ([("HY4_SPIN_LIMIT", f"{spin_limit}u")] if spin_limit else [])
        self.defines += list(defines)
        if self.cols > 4:
            self.defines.append(("DOWN_DENSE", "1"))
        assert plain_terms in (1, 2)
        self.plain_terms = plain_terms
        if plain_terms > 1:
            self.defines.append(("PLAIN_TERMS", str(plain_terms)))

        # tensors_from: another RoutedExperts with the SAME placement (the other row count's program set of the same
        # chips) whose hand-over words (with the cores' constants) and row buffers this one uses instead of making
        # its own: both sets leave every word at rest, and a program of one runs only when no program of the other
        # does. The row buffers must be the larger set's (16 rows).
        self._shared_from = tensors_from
        if tensors_from is not None:
            o = tensors_from
            same = lambda a, b: [(c.x, c.y) for c in a] == [(c.x, c.y) for c in b]
            assert same(self.all_g, o.all_g) and same(self.all_d, o.all_d) and same(self.fin, o.fin), "tensors_from: placement"
            assert same(self.r_cores, o.r_cores) and (self.hub.x, self.hub.y) == (o.hub.x, o.hub.y)
            assert not self.router_rows or (o.router_rows and o.n_rows >= rows), "tensors_from: the row buffers"
        # the hand-over words: 16 uint32 on every core of the grid, host-zeroed, the same L1 address everywhere
        n_cores = pl.grid[0] * pl.grid[1]
        self.sync = tensors_from.sync if tensors_from is not None else ttnn.from_torch(
            torch.zeros(n_cores, 16, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(self.grid_crs, [1, 16], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )
        self.defines.append(("HY4_SYNC", f"{self.sync.buffer_address()}u"))
        if self.router_rows and tensors_from is not None:
            self.rowbuf = tensors_from.rowbuf
        elif self.router_rows:  # the router cores' row buffers (kernels/router_pick.hpp), the same address on every core
            self.rowbuf = ttnn.from_torch(
                torch.zeros(n_cores, rowbuf_words(rows), dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(self.grid_crs, [1, rowbuf_words(rows)], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )
            assert self.rowbuf.buffer_address() % 16 == 0
        if "events" in self.probes:
            self.events = ttnn.from_torch(
                torch.zeros(n_cores, EVENT_WORDS, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(self.grid_crs, [1, EVENT_WORDS], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )
        if "trail" in self.probes:
            self.trail = ttnn.from_torch(
                torch.zeros(n_cores, 16, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(self.grid_crs, [1, 16], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )
            self.defines.append(("HY4_TRAIL", f"{self.trail.buffer_address()}u"))
        self._core_words_key = None
        self.w_router = None

        # the hub's buffers
        def own(name, data, dtype):
            return self._given[name] if name in self._given else hub_tensor(device, self.hub, data, dtype)

        self.x = own("x", torch.zeros(K_TILES, 2 * 16 * rows), ttnn.bfloat16)
        self.out = own("out", torch.zeros(K_TILES, 2 * 16 * rows), ttnn.bfloat16)
        self.meta = own("meta", torch.zeros(1, META_IN_WORDS, dtype=torch.int32), ttnn.uint16)
        self.status = own("status", torch.zeros(1, 16 + 2 * 160, dtype=torch.int32), ttnn.uint32)
        if router:
            self.scores = own("scores", torch.zeros(self.router_cols, 32 * rows), ttnn.float32)
            self.bias = own("bias", torch.zeros(1, num_experts, dtype=torch.int32), ttnn.int32)
            self.picks = own("picks", torch.zeros(rows, 16, dtype=torch.int32), ttnn.uint16)
            self.cand = own("cand", torch.zeros(self.router_cols, ROWS * 8 * 3, dtype=torch.int32), ttnn.int32)
            if row_mask:
                self.rows = own("rows", torch.full((1, 16), (1 << rows) - 1, dtype=torch.int32), ttnn.uint32)

    # ------------------------------------------------------------------------------------------------------------
    def _noc(self, c):
        return self.placement.noc[(c.x, c.y)]

    def _vcs(self, cores_with_bank):
        """A NOC0 virtual channel per reader, distinct from earlier readers on the same row where possible."""
        vcs = []
        for i, (core, bank, r) in enumerate(cores_with_bank):
            vc = (bank + r) & 0x3
            for j in range(i):
                if cores_with_bank[j][0].y == core.y and vcs[j] == vc:
                    vc = (vc + 1) & 0x3
            vcs.append(vc)
        return vcs

    def _cb(self, index, cores, dtype, page, pages, row_tile=False, rows=None):
        kwargs = dict(buffer_index=index, data_format=dtype, page_size=page)
        if row_tile:
            kwargs["tile"] = ttnn.TileDescriptor(ttnn.Tile([self.n_rows if rows is None else rows, TILE]))
        return ttnn.CBDescriptor(
            total_size=page * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(**kwargs)]
        )

    def descriptor(self, w_gate_up, w_down):
        """The ProgramDescriptor and its io tensors (the output buffer last)."""
        share, P, S, NF = self.share, self.share.P, self.share.S, self.NF
        pl = self.placement
        hub_noc = self._noc(self.hub)
        lo, hi = pl.noc[(0, 0)], pl.noc[(pl.grid[0] - 1, pl.grid[1] - 1)]
        mc = [lo.x, lo.y, hi.x, hi.y, pl.grid[0] * pl.grid[1] - 1]
        g_crs, d_crs = _crs(self.g_kernel_cores), _crs(self.d_kernel_cores)
        f_crs, h_crs = _crs(self.fin), _crs([self.hub])
        SL = -(-self.max_slots // NF)  # slots a finisher can own
        part_pages = SL * P * S * 2  # a finisher's slots x P units x S partials x 2 tiles
        ring_slots = min(8, SL)
        gr, gx = self.gate_up_ring
        dr, dx = self.down_ring
        g_block_tiles = GATE_UP_KB * 2
        g_block = g_block_tiles * BFP4_TILE_BYTES
        d_block_tiles = self.cols * P

        ROW_TILE, ROW_TILE_F32, META_PAGE = self.row_tile, self.row_tile_f32, meta_page(self.n_rows)
        out_rows = self.out_rows
        assert out_rows is None or (out_rows < self.n_rows and not self.out_split), (out_rows, self.n_rows)
        if self.role_buffers:
            # the two small whole-grid buffers, then the three large ones on disjoint core sets that cover the grid:
            # the same address for all three (__init__, role_buffers). Order: the activation buffer first, x last (a
            # region of the allocator that meets both the down rectangles and other cores then carries the larger
            # end: nothing later can be placed inside an activation buffer).
            taken = {(c.x, c.y) for c in self.act_cores + [self.hub] + list(self.fin)}
            x_cores = [ttnn.CoreCoord(x, y) for y in range(pl.grid[1]) for x in range(pl.grid[0]) if (x, y) not in taken]
            cbs = [
                self._cb(CB_META, self.grid_crs, ttnn.uint32, META_PAGE, 1),
                self._cb(CB_CTL, self.grid_crs, ttnn.uint32, 1024, 1),
                self._cb(CB_ACT, _crs(self.act_cores + [self.hub]), ttnn.bfloat16, ROW_TILE, NF * SL * P, row_tile=True),
                self._cb(CB_PART, f_crs, ttnn.float32, ROW_TILE_F32, part_pages, row_tile=True),
                self._cb(CB_X, _crs(x_cores), ttnn.bfloat16, ROW_TILE, K_TILES, row_tile=True),
            ]
        else:
            cbs = [  # the whole-grid buffers first: the same address on every core
                self._cb(CB_X, self.grid_crs, ttnn.bfloat16, ROW_TILE, K_TILES, row_tile=True),
                self._cb(CB_META, self.grid_crs, ttnn.uint32, META_PAGE, 1),
                self._cb(CB_ACT, self.grid_crs, ttnn.bfloat16, ROW_TILE, NF * SL * P, row_tile=True),
                self._cb(CB_PART, self.grid_crs, ttnn.float32, ROW_TILE_F32, part_pages, row_tile=True),
                self._cb(CB_CTL, self.grid_crs, ttnn.uint32, 1024, 1),  # control words; a router core's scratch
            ]
        cbs += [
            self._cb(CB_W, g_crs, ttnn.bfloat4_b, BFP4_TILE_BYTES, gr * g_block_tiles),
            self._cb(CB_OUT, g_crs, ttnn.float32, ROW_TILE_F32, 4, row_tile=True),
            self._cb(CB_W, d_crs, ttnn.bfloat4_b, BFP4_TILE_BYTES, dr * d_block_tiles),
            (
                self._cb(CB_OUT, d_crs, ttnn.bfloat16, ROW_TILE, self.cols, row_tile=True)
                if out_rows is None
                else self._cb(CB_OUT, d_crs, ttnn.bfloat16, 2 * TILE * out_rows, self.cols, row_tile=True, rows=out_rows)
            ),
            self._cb(CB_SC, f_crs, ttnn.float32, ROW_TILE_F32, 2, row_tile=True),
            self._cb(CB_OUT, f_crs, ttnn.bfloat16, ROW_TILE, ring_slots * P, row_tile=True),
        ]
        # (role_buffers) the buffer index a kernel names for ANOTHER role's buffer: its own buffer at that address
        cb_x_hub = CB_ACT if self.role_buffers else CB_X  # the hub: x on the grid
        cb_part_gu = CB_X if self.role_buffers else CB_PART  # a gate|up writer: the finishers' partial buffer
        cb_act_fin = CB_PART if self.role_buffers else CB_ACT  # a finisher: the hub's activation buffer
        # no program semaphores (the hand-overs are words of self.sync); dummy ones only to measure what they cost
        sems = [
            ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, self.grid_crs, 0) for i in range(self.dummy_semaphores)
        ]

        status_addr, out_addr = self.status.buffer_address(), self.out.buffer_address()
        dm = ttnn.DataMovementConfigDescriptor
        reader_cfg = dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        writer_cfg = dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        compute_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
        )

        early = self._early_defines()
        guesses = self._guesses() if early else []

        def kernel(name, cores, ct, rt, config, defines=(), stream=None, pre=False):
            extra = {}
            if stream is not None and self.stream_rt:  # a stream reader: its stream's address with the launch
                defines = list(defines) + [("HY4_STREAM_RT", "1")]
                extra["common_runtime_args"] = [stream.buffer_address()]
            if pre and guesses:  # (pre_slots) the guessed experts' ids behind the kernel's other common arguments
                common = list(extra.get("common_runtime_args", []))
                defines = list(defines) + [("HY4_PRE_ARG", str(len(common)))]
                extra["common_runtime_args"] = common + guesses
            return ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / name),
                core_ranges=cores,
                compile_time_args=ct,
                runtime_args=rt,
                config=config,
                defines=self.defines + list(defines),
                **extra,
            )

        # hub
        hub_rt = ttnn.RuntimeArgs()
        io = [w_gate_up, w_down, self.x, self.meta, self.status, self.sync]
        io = [t for t in io if isinstance(t, ttnn.Tensor)]  # (hub buffers given as bare addresses are not tensors)
        if "events" in self.probes:
            io.append(self.events)
        if "trail" in self.probes:
            io.append(self.trail)
        if self.router_rows:
            io.append(self.rowbuf)
        if not self.router:
            hub_rt[self.hub.x][self.hub.y] = [self.x.buffer_address(), self.meta.buffer_address(), status_addr]
            given_def = self._relay_defines() + (self._probe_defines() if self.fin_count == "relay" else [])
            assert not self.role_buffers, "role_buffers: the hub with the router"
            kernels = [kernel("hub.cpp", h_crs, [CB_X, CB_META, K_TILES * ROW_TILE] + mc, hub_rt, writer_cfg, given_def)]
        else:
            kernels = self._router_kernels(kernel, cbs, mc, hub_noc, h_crs, reader_cfg, writer_cfg, status_addr)
            io += [t for t in (self.w_router, self.scores, self.bias, self.picks, self.cand) if isinstance(t, ttnn.Tensor)]
            if self.row_mask and isinstance(self.rows, ttnn.Tensor):
                io.append(self.rows)

        # the expert matmuls: the original kernels, or the hifi_mm ones at the chosen pass schedule
        if self.fidelity == "custom_mm":
            gate_up_compute, down_compute, fid_defines = "gate_up_compute.cpp", "down_compute.cpp", []
        else:
            passes, step = FIDELITY[self.fidelity]
            gate_up_compute, down_compute = "gate_up_compute_hifi.cpp", "down_compute_hifi.cpp"
            fid_defines = [("HY4_FID_PASSES", str(passes)), ("HY4_FID_STEP", str(step))]

        # gate | up
        # per-core constants go into the cores' sync words (self._write_core_words), not into runtime arguments
        self._write_core_words(w_gate_up, w_down)
        item_blocks = share.piece_k // GATE_UP_KB
        reader_ct = [CB_W, CB_CTL, CB_META, share.pb, share.piece_bytes, item_blocks, g_block_tiles, g_block]
        reader_ct += [packets(g_block), gr, gx, share.gate_up_stride, self.G, 1, 0]
        writer_ct = [CB_X, CB_META, CB_CTL, cb_part_gu, CB_OUT, K_TILES, share.pb, BANKS, S, P, NF]
        writer_ct += [hub_noc.x, hub_noc.y, status_addr, self.G]
        for c in self.fin:
            n = self._noc(c)
            writer_ct += [n.x, n.y]
        kernels += [
            kernel("stream_reader.cpp", g_crs, reader_ct, [], reader_cfg, early, stream=w_gate_up, pre=True),
            kernel("gate_up_writer.cpp", g_crs, writer_ct, [], writer_cfg, self._probe_defines() + early),
            kernel(
                gate_up_compute,
                g_crs,
                [CB_X, CB_W, CB_OUT, K_TILES, GATE_UP_KB, item_blocks, share.pb, S, share.piece_k, self.G],
                [],
                compute_cfg,
                fid_defines + early,
            ),
        ]

        # finishers
        fin_ct = [CB_META, CB_PART, CB_SC, CB_OUT, cb_act_fin, S, P, NF] + mc + [hub_noc.x, hub_noc.y, status_addr]
        fin_ct += [SL, ring_slots]
        fin_cc = [CB_PART, CB_SC, CB_OUT, S, f32_bits(10.0), f32_bits(-10.0), f32_bits(-3.0e38), P, NF]
        fin_cc += [f32_bits(self.bias_correction[0]), f32_bits(self.bias_correction[1])]
        kernels += [
            kernel(
                "finish_writer.cpp", f_crs, fin_ct, [], writer_cfg,
                ([("HY4_FIN_PROF", "1")] if "fin_prof" in self.probes else []) + self._probe_defines()
                + ([("FIN_COUNT_WRITE", "1")] if self.fin_count.startswith("write") else [])
                + ([("FIN_COUNT_FLUSH", "1")] if self.fin_count.endswith("_flush") else [])
                + ([("FIN_RELAY", "1")] if self.fin_count == "relay" else [])
                + ([("FIN_SCALE_EARLY", "1")] if self.fin_scale_early else []) + early,
            ),  # fmt: skip
            kernel("finish_compute.cpp", f_crs, fin_cc, [], compute_cfg, early),
        ]

        # down
        reader_ct = [CB_W, CB_CTL, CB_META, 1, self.down_block, 1, d_block_tiles, self.down_block]
        reader_ct += [packets(self.down_block), dr, dx, share.down_stride, 1, 0, self.down_block]
        writer_ct = [CB_META, CB_CTL, CB_ACT, CB_OUT, P, self.cols, hub_noc.x, hub_noc.y, NF]
        writer_ct += [out_addr, status_addr, COLS_PER_BANK]
        kernels += [
            kernel("stream_reader.cpp", d_crs, reader_ct, [], reader_cfg, early, stream=w_down),
            kernel(
                "down_writer.cpp", d_crs, writer_ct, [], writer_cfg,
                self._probe_defines() + ([("HY4_OUT_SPLIT", "1")] if self.out_split else []) + early
                + ([] if out_rows is None else [("HY4_OUT_ROWS", str(out_rows))]),
            ),  # fmt: skip
            kernel(down_compute, d_crs, [CB_ACT, CB_W, CB_OUT, P, self.cols, NF, SL], [], compute_cfg, fid_defines + early),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        return program, io + ([self.out] if isinstance(self.out, ttnn.Tensor) else [])

    def _router_ring(self):
        """The router cores' weight ring: (K tiles a block, K tiles a matmul call, blocks, blocks in flight)."""
        kb = 8
        rb = 16 if self.router_prefetch else kb
        # (a call's tiles must not straddle the ring's end, and the 192 K tiles are whole calls: 48 a call when the
        # ring is a multiple of 48, else 32)
        kc = (48 if self.router_prefetch % 48 == 0 else 32) if self.router_prefetch else kb
        ring = self.router_prefetch // rb if self.router_prefetch else 4
        flight = 3 if self.router_prefetch else 2
        assert flight + 2 <= ring <= 15, f"router_prefetch {self.router_prefetch}: a ring of {ring} blocks"
        return rb, kc, ring, flight

    def _router_kernels(self, kernel, cbs, mc, hub_noc, h_crs, reader_cfg, writer_cfg, status_addr):
        """The hub with the router and the router cores: core c streams column c of the router weights (BF16 tiles,
        bank c, blocks of 8 K tiles = one 16 KB packet) and computes the 32 experts' scores for the 8 rows."""
        assert self.w_router is not None, "set_router first"
        r_crs = _crs(self.r_cores)
        kb, bf16_tile = 8, 2048
        # the weight ring: 4 blocks of 8 K tiles (16 KB, one packet), 3 in flight; with router_prefetch that many K
        # tiles in blocks of 16 (two packets), 4 in flight
        # (compute takes kc K tiles a call: 8 as it was; 48 with the prefetch, whose ring holds whole such blocks:
        # a call costs about 0.3 us beside its tiles, and 24 calls were 13 us for the 192 tiles, logs mlpt_rt_rpre*)
        rb, kc, ring, flight = self._router_ring()
        cbs.append(self._cb(CB_W, r_crs, ttnn.bfloat16, bf16_tile, ring * rb))
        ROW_TILE, ROW_TILE_F32 = self.row_tile, self.row_tile_f32
        cbs.append(self._cb(CB_OUT, r_crs, ttnn.float32, ROW_TILE_F32, 1, row_tile=True))
        if self.router_scan:
            cbs.append(self._cb(CB_SCAN, r_crs, ttnn.uint32, 8 * ROW_TILE_F32 + 1024, 1))  # router_pick.hpp SCAN_BYTES
        rdef = [("ROUTER_CANDIDATES", "1")] if self.router_candidates else []
        if self.router_rows:
            rdef.append(("ROUTER_ROWS", "1"))
        hub_args = [
            self.x.buffer_address(),
            status_addr,
            self.scores.buffer_address(),
            self.bias.buffer_address(),
            self.picks.buffer_address(),
            self.cand.buffer_address(),
        ]
        if self.bias_rt:
            hub_args += self.bias_args()
            rdef = rdef + [("HY4_BIAS_ARG", str(self.BIAS_ARG))]
        hub_rt = ttnn.RuntimeArgs()
        hub_rt[self.hub.x][self.hub.y] = hub_args
        hub_def = list(rdef) + self._relay_defines()  # (the hub's own defines; rdef also goes to the router cores)
        hub_def += self._early_defines()
        hub_def += self._probe_defines() if self.fin_count == "relay" else []
        if "no_start" in self.probes:
            hub_def.append(("HY4_PROBE_NO_START", "1"))
        if "late_x" in self.probes:
            hub_def.append(("HY4_PROBE_LATE_X", "81000u"))  # cycles: 60 us at 1350 MHz
        if "end_marks" in self.probes:
            r_end = [("HY4_END_MARKS", "1")]
            c_def_end = r_end
        else:
            r_end = c_def_end = []
        if self.row_mask:
            hub_def.append(("HY4_ROW_MASK", f"{self.rows.buffer_address()}u"))
        if self.hub_go == "write":
            hub_def.append(("HUB_GO_WRITE", "1"))
        hub_ct = [(CB_ACT if self.role_buffers else CB_X), CB_META, K_TILES * ROW_TILE] + mc
        hub_ct += [len(self.r_cores), self.num_experts, 8, round(2.827 * 65536)]
        hub_ct += [self.expert_base, self.expert_count, self.n_plain, self.plain_id0]
        if self.role_buffers:  # the relay's rectangles: NoC x0, y0, x1, y1 and the cores of each
            hub_def += [("FIN_RELAY_RECTS", str(len(self.act_rects))), ("FIN_RELAY_RECT_ARG", str(len(hub_ct)))]
            for a, b in self.act_rects:
                na, nb = self.placement.noc[a], self.placement.noc[b]
                hub_ct += [na.x, na.y, nb.x, nb.y, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)]
        item = K_TILES * bf16_tile
        reader_ct = [CB_W, CB_CTL, CB_META, 1, item, K_TILES // rb, rb, rb * bf16_tile, rb // kb, ring, flight, 0, 1, 0, 0]
        router_ct = [CB_X, CB_CTL, CB_OUT, K_TILES, hub_noc.x, hub_noc.y]
        router_ct += [self.scores.buffer_address(), self.bias.buffer_address(), self.cand.buffer_address()]
        w_def = [d for d in rdef if d[0] != "HY4_BIAS_ARG"]  # the router cores' BRISC
        c_def = []  # their compute
        if self.router_rows or self.router_prefetch or "router_stamps" in self.probes:
            router_ct += [self.picks.buffer_address(), round(2.827 * 65536), status_addr]
            for c in self.r_cores:
                n = self._noc(c)
                router_ct += [n.x, n.y]
        if self.router_rows:
            w_def.append(("HY4_ROWBUF", f"{self.rowbuf.buffer_address()}u"))
        if self.router_cut2:
            w_def.append(("ROUTER_CUT2", "1"))
            r_cut = [("STREAM_THEN_CUT", "1"), ("HY4_ROWBUF", f"{self.rowbuf.buffer_address()}u")]
            if self.router_scan:  # (the NCRISC's half of the scan in place of its half of the cut)
                scan_def = ("HY4_SCAN_CB", str(CB_SCAN))
                w_def += [("ROUTER_SCAN", "1"), scan_def]
                r_cut = [("STREAM_THEN_SCAN", "1"), scan_def, ("HY4_ROWBUF", f"{self.rowbuf.buffer_address()}u")]
                for c in self.r_cores:  # the reader's compile-time args from 15: the router cores' NoC x, y
                    n = self._noc(c)
                    reader_ct += [n.x, n.y]
        else:
            r_cut = []
        if "router_stamps" in self.probes:
            w_def.append(("ROUTER_STAMPS", "1"))
        if self.router_prefetch:
            w_def.append(("ROUTER_EARLY", "1"))
            c_def.append(("ROUTER_DRAIN", "1"))
        hifi4 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        r_reader_def = [("STREAM_FIXED", "1")] + ([("HY4_NO_READ", "1")] if "router_noread" in self.probes else [])
        if self.router_prefetch:
            r_reader_def.append(("STREAM_EARLY", "1"))
        if self.router_prefetch_delay:
            r_reader_def.append(("STREAM_EARLY_DELAY", f"{self.router_prefetch_delay}u"))
        r_reader_def += r_end + r_cut
        if "ctl_zero" in self.probes:
            r_reader_def.append(("HY4_PROBE_CTL_ZERO", "1"))
        if "plain_ctl" in self.probes:
            r_reader_def.append(("HY4_PROBE_PLAIN_CTL", "1"))
        if "stream_stamps" in self.probes:
            r_reader_def.append(("STREAM_STAMPS", "1"))
            w_def.append(("STREAM_STAMPS", "1"))
        c_def = c_def + c_def_end
        if self.router_mm == "matmul":
            r_compute = kernel("router_compute.cpp", r_crs, [CB_X, CB_W, CB_OUT, K_TILES, kc], [], hifi4, c_def)
        else:  # hifi_mm sets the phases itself: the expert kernels' compute configuration
            lofi = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
            )
            r_compute = kernel(
                "router_compute_hifi.cpp", r_crs, [CB_X, CB_W, CB_OUT, K_TILES, kc], [], lofi,
                c_def + ([("ROUTER_PLAIN", "1")] if self.router_mm == "hifi4_plain" else []),
            )  # fmt: skip
        return [
            kernel("hub_router.cpp", h_crs, hub_ct, hub_rt, writer_cfg, defines=hub_def, pre=True),
            kernel("stream_reader.cpp", r_crs, reader_ct, [], reader_cfg, defines=r_reader_def, stream=self.w_router),
            kernel("router_writer.cpp", r_crs, router_ct, [], writer_cfg, w_def),
            r_compute,
        ]

    def bias_args(self):
        """bias_rt: the bias as the hub's runtime arguments BIAS_ARG .. (Q30 words)."""
        assert self.bias_values is not None and len(self.bias_values) == self.num_experts, "bias_rt: set_router first"
        return [int(v) & 0xFFFFFFFF for v in self.bias_values]

    def set_router(self, weight, bias):
        """The router's weight [E, 6144] (stored BF16, exact for the BF16 checkpoint: column c of weight.T in DRAM
        bank c) and its selection bias [E] (as Q30 integers)."""
        E = self.num_experts
        assert tuple(weight.shape) == (E, K_TILES * TILE) and tuple(bias.shape) == (E,)
        from .layout import stream_memory_config

        self.w_router = ttnn.from_torch(
            weight.float().T.contiguous()[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=stream_memory_config(K_TILES * TILE),
        )
        q = torch.round(bias.double() * (1 << 30)).to(torch.int32).reshape(1, E)
        self.bias_values = q.flatten().tolist()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(q, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), self.bias)

    def set_rows(self, mask):
        """row_mask: the rows that decode in the next passes, bit r = row r (it stays until the next call)."""
        assert self.row_mask and 0 <= mask < 1 << self.n_rows, mask
        words = torch.full((1, 16), mask, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.rows)

    def set_x(self, x):
        """Host -> the hub's x buffer: [8, 6144]."""
        from .layout import to_row_tiles

        host_x = ttnn.from_torch(to_row_tiles(x.float()), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_x, self.x)

    def read_router(self):
        """What the router left for the host: scores [8, E] (FP32 sigmoid), the rows' picks [8, 8] (expert ids, best
        first) and their weights [8, 8] (BF16)."""
        from .layout import from_row_tiles

        scores = from_row_tiles(ttnn.to_torch(self.scores).float(), self.n_rows)
        picks = ttnn.to_torch(self.picks).to(torch.int32) & 0xFFFF
        ids = picks[:, :8]
        weights = picks[:, 8:].contiguous().to(torch.int16).view(torch.bfloat16).float()
        return scores, ids, weights

    def set_inputs(self, x, ids, weights, n_plain=0):
        """Host -> the hub's buffers: x [8, 6144], the union's local expert ids, weights [8, U]; the last n_plain
        slots are plain SwiGLU (no clamp)."""
        from .layout import meta_words, to_row_tiles

        host_x = ttnn.from_torch(to_row_tiles(x.float()), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        host_meta = ttnn.from_torch(meta_words(ids, weights, n_plain), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host_x, self.x)
        ttnn.copy_host_to_device_tensor(host_meta, self.meta)

    def __call__(self, w_gate_up, w_down):
        """Run on the routing result and x currently in the hub's buffers; returns the output buffer. On the mock
        device the program is compiled and checked, not run."""
        program, io = self.descriptor(w_gate_up, w_down)
        if MOCK:
            ttnn.experimental.prepare_generic_op(io, program)
        else:
            if os.environ.get("HY4_MOE_BOARD") != "1":
                raise RuntimeError(BOARD_GATE)
            ttnn.generic_op(io, program)
        return self.out

    def _core_words(self, w_gate_up, w_down):
        """[cores, 16] sync words: 0..7 the hand-over words (zero), 8.. each core's constants (moe_common.hpp CFG_*):
        its DRAM bank, its index in its role, the virtual channel of its DRAM reads, its weight stream's address."""
        gx = self.placement.grid[0]
        words = torch.zeros(self.placement.grid[0] * self.placement.grid[1], 16, dtype=torch.int64)

        def put(core, bank, index, vc, addr):
            assert addr % 32 == 0 and addr >> 5 < 1 << 31, hex(addr)  # stored >> 5: it stays a positive int32
            words[core.y * gx + core.x, 8:12] = torch.tensor([bank, index, vc, addr >> 5])

        g_list = [(c, b, j) for b in self.banks for j, c in enumerate(self.g_cores[b])]
        for (c, b, j), vc in zip(g_list, self._vcs(g_list)):
            put(c, b, j, vc, w_gate_up.buffer_address())
        d_list = [(c, b, d) for b in self.banks for d, c in enumerate(self.d_cores[b])]
        for (c, b, d), vc in zip(d_list, self._vcs(d_list)):
            put(c, b, d, vc, w_down.buffer_address())
        for c in self.placement.idle_gate_up + self.placement.idle_down:
            put(c, 0, IDLE, 0, 0)
        for f, c in enumerate(self.fin):
            put(c, 0, f, 0, 0)
        for col, c in enumerate(self.r_cores):
            put(c, col % BANKS, col, col & 0x3, self.w_router.buffer_address() if self.w_router is not None else 0)
        return words

    def _write_core_words(self, w_gate_up, w_down):
        """Host -> every core's sync words, when the streams (their addresses) changed. Also clears the hand-over
        words."""
        key = (
            w_gate_up.buffer_address(),
            w_down.buffer_address(),
            self.w_router.buffer_address() if self.router and self.w_router is not None else 0,
        )
        if self.stream_rt:  # the words hold no address a kernel reads: written once
            key = ("stream_rt",)
        if key != self._core_words_key:
            words = self._core_words(w_gate_up, w_down)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(words.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.sync
            )
            self._core_words_key = key

    def reset_sync(self):
        """Clear the hand-over words on every core: after a run that reported a timeout a late hand-over may have
        left one set."""
        self._core_words_key = None  # the next descriptor() writes the cores' words again, hand-over words zero

    def prepare(self, w_gate_up, w_down):
        """Compile the program and check its buffers without running it."""
        program, io = self.descriptor(w_gate_up, w_down)
        ttnn.experimental.prepare_generic_op(io, program)

    def read_output(self):
        """The output buffer as [8, 6144] and the status words (word 0: runs; 1..4: last timeout or failed send of
        a gate|up / finisher / down / router core, 5: the hub could not send; 0 when none)."""
        from .layout import from_row_tiles

        out = self.out_rows(ttnn.to_torch(self.out).float())
        status = ttnn.to_torch(self.status).flatten().tolist()
        return out, [int(v) & 0xFFFFFFFF for v in status]

    def out_rows(self, tiles):
        """The output buffer's bytes as BF16 values (any shape) -> [rows, 6144]."""
        from .layout import from_row_tiles

        if not self.out_split:
            return from_row_tiles(tiles.reshape(K_TILES, -1), self.n_rows)
        a, b = tiles.reshape(2, K_TILES, -1)  # two 8-row payloads of [8, 32] row tiles
        return torch.cat((from_row_tiles(a, ROWS), from_row_tiles(b, ROWS)))

    def read_timing(self):
        """With the HY4_TIMING define: per role, each core's (logical x, y, cycles from the release to its first
        hand-over, cycles to its end), and the hub's cycles to (x sent, scores in, release sent)."""
        words = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(self.status).flatten().tolist()]

        def core(c):
            n = self._noc(c)
            i = 16 + 2 * ((n.y - 2) * 16 + n.x)
            return (c.x, c.y, words[i], words[i + 1])

        return {
            "hub": words[8:11],
            # fin_count="relay": forwards, the longest in cycles, forwards over 5 us, slots in the largest
            "relay": words[11:15],
            "gate_up": {b: [core(c) for c in self.g_cores[b]] for b in self.banks},
            "down": {b: [core(c) for c in self.d_cores[b]] for b in self.banks},
            "finish": [core(c) for c in self.fin],
            "router": [core(c) for c in self.r_cores],  # (probe "router_stamps": x to its score tile, to its end)
        }

    def _early_defines(self):
        """plain_early on a chip with plain slots: the hub's and the expert cores' defines (kernels/moe_common.hpp
        HY4_IS_PLAIN); nothing on a chip without them, whose kernels stay as they were."""
        n = max(self.pre_slots, self.n_plain) if self.plain_early else 0
        if n == 0:
            return []
        assert n * self.share.pb <= self.G, "plain_early / pre_slots: one early item a gate|up core at most"
        return [
            ("HY4_PLAIN_EARLY", str(self.n_plain)), ("HY4_PLAIN_ID0", str(self.plain_id0)), ("HY4_PRE_SLOTS", str(n)),
        ] + ([("HY4_EARLY_DELAY", f"{self.early_delay}u")] if self.early_delay else [])  # fmt: skip

    def _guesses(self):
        """pre_slots: the local ids of the chip's guessed experts (its early slots behind the plain ones)."""
        n = max(self.pre_slots, self.n_plain) - self.n_plain
        ids = list(range(n)) if self.pre_ids is None else [int(i) for i in self.pre_ids[:n]]
        assert len(ids) == n and len(set(ids)) == n and all(0 <= i < self.expert_count for i in ids), ids
        return ids

    def _relay_defines(self):
        """fin_count="relay": what the hub's kernel needs to forward the finishers' slots (kernels/fin_relay.hpp)."""
        if self.fin_count != "relay":
            return []
        SL = -(-self.max_slots // self.NF)
        return [
            ("FIN_RELAY_HUB", "1"), ("FIN_RELAY_CB_ACT", str(CB_ACT)), ("FIN_RELAY_NF", str(self.NF)),
            ("FIN_RELAY_SL", str(SL)), ("FIN_RELAY_P", str(self.share.P)),
        ]  # fmt: skip

    def _probe_defines(self):
        return [("HY4_EVENTS", f"{self.events.buffer_address()}u")] if "events" in self.probes else []

    def read_events(self):
        """probes "events": {"finish": per finisher [(ready, write issued, increment issued, slots)], "gate_up":
        {bank: per core [(packed, handed)]}}, cycles after each core's release."""
        words = ttnn.to_torch(self.events).reshape(-1, EVENT_WORDS).to(torch.int64) & 0xFFFFFFFF
        gx = self.placement.grid[0]
        row = lambda c: [int(v) for v in words[c.y * gx + c.x]]
        fin = []
        for c in self.fin:
            w = row(c)
            fin.append([tuple(w[1 + 4 * i : 5 + 4 * i]) for i in range(min(w[0], 15))])
        gu = {}
        for b in self.banks:
            gu[b] = []
            for c in self.g_cores[b]:
                w = row(c)
                gu[b].append([tuple(w[1 + 2 * i : 3 + 2 * i]) for i in range(min(w[0], 31))])
        NF = self.NF
        # what counter_dump.cpp copied on every core of the grid (None where it has not run): {(x, y): [counter f]}
        dumped = {}
        for i in range(words.shape[0]):
            w = [int(v) for v in words[i]]
            dumped[(i % gx, i // gx)] = (w[65], w[66 : 66 + NF]) if w[64] == (0xC0DE0000 | NF) else None
        # the down cores' own check, summed over the launches since the buffer was cleared:
        # (a counter seen lower than before, a counter not at its total at the end, launches, counters checked)
        down = {(c.x, c.y): tuple(row(c)[80:84]) + (row(c)[84 : 84 + NF],) for c in self.all_d}
        hub = row(self.hub)
        # fin_count="relay", the hub's own count: tiles and multicasts per finisher in the last launch, tiles summed
        # over the launches since the buffer was cleared, launches
        relay = dict(tiles=hub[0:NF], forwards=hub[16 : 16 + NF], total=hub[32 : 32 + NF], launches=hub[48])
        return {
            "finish": fin, "gate_up": gu, "dumped": dumped, "down_check": down, "meta_l1": [row(c)[62] for c in self.fin],
            "relay": relay,
        }  # fmt: skip

    def clear_events(self):
        zero = torch.zeros(self.placement.grid[0] * self.placement.grid[1], EVENT_WORDS, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(zero, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.events)

    def dump_counters(self):
        """probes "events": run counter_dump.cpp on every core of the grid (a program of its own, after the MoE
        program): each core's copy of the finishers' delivery counters goes into its probe words (read_events)."""
        cbs = [
            self._cb(CB_X, self.grid_crs, ttnn.bfloat16, ROW_TILE, K_TILES, row_tile=True),
            self._cb(CB_META, self.grid_crs, ttnn.uint32, META_PAGE, 1),
        ]
        dump = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "counter_dump.cpp"),
            core_ranges=self.grid_crs,
            compile_time_args=[CB_META, self.NF],
            runtime_args=[],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            defines=self.defines + self._probe_defines(),
        )
        program = ttnn.ProgramDescriptor(kernels=[dump], semaphores=[], cbs=cbs)
        io = [self.sync, self.events]  # (generic_op wants an input and an output; the kernel takes addresses)
        if MOCK:
            ttnn.experimental.prepare_generic_op(io, program)
        else:
            if os.environ.get("HY4_MOE_BOARD") != "1":
                raise RuntimeError(BOARD_GATE)
            ttnn.generic_op(io, program)

    def expected_counters(self, U):
        """A finisher's delivery counter after a union of U slots: its slots x P."""
        return [((U - f + self.NF - 1) // self.NF if U > f else 0) * self.share.P for f in range(self.NF)]

    def read_router_steps(self):
        """probes "router_stamps" with router_rows: per router core, cycles after x to (the bias in hand, the lists
        cut and sent, the other columns' lists in, the row's result sent)."""
        words = ttnn.to_torch(self.sync).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
        gx = self.placement.grid[0]
        return [[int(v) for v in words[c.y * gx + c.x, 12:16]] for c in self.r_cores]

    def read_stream_steps(self):
        """probes "stream_stamps": per router core, cycles after its BRISC saw x to (the last
        weight block pushed by the reader: negative as a signed number when it was before x; every block taken by
        the compute kernel)."""
        words = ttnn.to_torch(self.sync).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
        gx = self.placement.grid[0]
        signed = lambda v: int(v) - (1 << 32) if int(v) >= 1 << 31 else int(v)
        return [
            [signed((words[c.y * gx + c.x, i] - words[c.y * gx + c.x, 7]) & 0xFFFFFFFF) for i in (5, 6)]
            for c in self.r_cores
        ]

    def read_end_marks(self):
        """probes "end_marks": per router core (the reader's word: 0xE0D0 | blocks issued; compute's: 0xE0D1 | tiles
        when it ended without a start word, 0xE0D2 | tiles after the matmul)."""
        words = ttnn.to_torch(self.sync).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
        gx = self.placement.grid[0]
        return [(int(words[c.y * gx + c.x, 12]), int(words[c.y * gx + c.x, 13])) for c in self.r_cores]

    def read_fin_prof(self, sync=None):
        """probes "fin_prof": per finisher (multicast of activation tiles, waiting for partial sums, waiting for
        compute) in cycles, the number of multicasts and the largest one in slots. sync: this chip's sync words
        [cores, 16] when the caller has read them (a mesh)."""
        words = (ttnn.to_torch(self.sync) if sync is None else sync).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
        gx = self.placement.grid[0]
        out = []
        for c in self.fin:
            w = [int(v) for v in words[c.y * gx + c.x, 12:16]]
            out.append((w[0], w[1], w[2], w[3] & 0xFFFF, w[3] >> 16))
        return out

    def bytes_read(self, n_slots, n_plain=0):
        """Expert weight bytes the chip streams for a union of n_slots, n_plain of them plain (with all banks
        active)."""
        entries = n_slots + n_plain * (self.plain_terms - 1)
        return entries * self.share.expert_bytes * len(self.banks) // BANKS
