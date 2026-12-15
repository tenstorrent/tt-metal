# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A MoE layer's routed experts SLICED over the sequence axis, on weights another model shares (Hy4-preview: the
fused decode model's routed-expert tensors). Off unless ``TtMoe(hy4_shared_experts=...)`` is given.

Layout (mesh 8 x 4, sequence over axis 0, hidden over axis 1): mesh column g owns the routed experts
[64 g, 64 g + 64) as today, but instead of 8 WHOLE experts a chip, the chip in mesh row r holds the intermediate
channels [256 r, 256 r + 256) of all 64: one DRAM-interleaved BFP4 tensor ``[1, 1, entries * 2 * 6144, 256]``
(per entry the rows of gate^T, then of up^T) and one ``[1, 1, entries * 256, 6144]`` (down^T). The routed-expert op
(``unified_routed_expert_moe``) reads them through per-expert ``ttnn.narrow`` views: 64 local experts of
intermediate 256. Entries past the 64 routed ones (decode's shared-expert terms) are not read here.

Every chip of a column computes its slice of EVERY (token, pick) of the column's experts, so the tokens are gathered
over the sequence axis and the transport is chip-local:

  1. counts and region offsets of the 64 local experts over the whole chunk: masked_bincount + offset_cumsum with
     experts_per_chip = 64 (TtMoERoutingSetup), which also gives each source chunk's start in every region
  2. all-gather over the sequence axis of x (already gathered over the hidden axis), the picks and the weights
  3. row index [S, 8] (kernels/shared_index.cpp) and the row gather into the dispatch buffer
     (kernels/shared_gather.cpp): two data-movement programs of this module, no fabric
  4. unified_routed_expert_moe on the 64 views -> bf8 tiles; untilize
  5. post_combine_reduce, row-indexed: the weighted sum over a token's local picks -> [S, 6144], this chip's slice
  6. reduce-scatter over the sequence axis along the tokens (sums the 8 slices), then over the hidden axis along the
     hidden dim (sums the 4 columns): [S / 8, 6144 / 4], the layout of the whole-expert path's routed output

``HY4_SHARED_STAGE_TIMES=1`` synchronizes after every stage and logs its wall time (measurement only).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_routing_setup import TtMoERoutingSetup
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import COMPUTE_KERNEL_CONFIG_LOFI

KERNEL_DIR = Path(__file__).parent / "kernels"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
DRAM_ALIGNMENT = 64  # a row-major page (one row) is padded to it
BANKS = 8
CB_SCRATCH = 0
# the untilize of the rows in use (kernels/used_untilize_*.cpp): tiles in, rows out, the reader's two parameter
# pages (to the compute kernel and to the writer) and its scratch
CB_UT_IN, CB_UT_PARAM_COMPUTE, CB_UT_PARAM_WRITER, CB_UT_SCRATCH, CB_UT_OUT = 0, 1, 2, 3, 16
CB_UT_WSCRATCH = 4  # the writer's scratch (untilize_used)
BF8_TILE_BYTES, BF16_TILE_BYTES, BF4_TILE_BYTES = 1088, 2048, 576
# the unit program's buffers (kernels/unit_*.cpp): the reader's and the writer's inputs, the parameter pages, the
# reader's scratch; the packer's (16 on)
CB_U_X_RM, CB_U_X, CB_U_GATE, CB_U_UP, CB_U_DOWN, CB_U_PARAM_C, CB_U_PARAM_W, CB_U_SCRATCH = 0, 1, 2, 3, 4, 5, 6, 7
CB_U_OUT, CB_U_PG, CB_U_PU, CB_U_ACT, CB_U_PD = 16, 24, 25, 26, 27
UNIT_NONE = 0xFFFFFFFF
# A core's circular buffers of the UNIT program at most (bytes): the worker L1 starts at 112,576 (41,888 B + the default
# kernel-config ring of 70,688) and the serving form's lowest L1 tensor is at 946,944, so a unit program within the cap
# ends below the decode model's L1 tensors. It is a limit on THAT program only (the newest one: it adds no overlap), not
# an invariant of the serving form: the stack's stock programs reach past 946,944 (unified_routed_expert_moe fits its
# buffers to the WHOLE of a core's L1; the stack's first program alone ends at 1,097,728), and so do two of this
# module's at a hidden size of 6144: untilize_gather_rows (trim xg) with 1,225,984 B a core at 4,096 rows and
# untilize_used on the expert output (trim out) with 1,208,704 B, i.e. up to 1,338,560 (tests/hy4/
# test_hy4_sliced_cell.py logs them). What keeps the decode step right is the restore trace that follows EVERY
# prefill pass (fused/model/restore.py: every host-written L1 tensor of the step rewritten, its zero ranges and
# semaphores set) and the frame tables written again before the next decode pass (fused/model/
# prefill_decode_model.py). The two untilize programs would fit under the cap with CB_UT_IN and CB_UT_OUT at two
# column blocks instead of one / two tile rows (242,944 and 155,008 B by the same arithmetic): not done, their time
# has not been measured that way.
UNIT_L1_CAP = 834368


def _trims(value: str | None = None) -> frozenset:
    """HY4_SHARED_TRIMS: names joined by commas, or "all". Each switches one change of the sliced path on (default:
    none, the path as it was):
      out   the expert output untilized over the rows in use only, reads batched (used_untilize_*.cpp)
      x     the gathered x untilized by the same program (all rows, reads batched)
      skip  the row gather does not read the x row of a token with no local pick (padding included)
      xg    the gathered x untilized AND dispatched by one program (untilize_gather_rows: the untilize's reader and
            compute kernel, kernels/shared_scatter_writer.cpp): no row-major copy of x, the same rows in the dispatch
            buffer (not in "all"; goal50/pf)
      unit  the routed experts by a program of this module instead of unified_routed_expert_moe (routed_unit:
            kernels/unit_*.cpp): one core takes a whole expert-slice with all its rows, reads that slice's weights
            itself and runs the op's tile arithmetic; no multicast, no semaphore (not in "all"; goal50/pf)
    and two that need a build whose ops have them (HY4_KBUILD: the tree with unified_routed_expert_moe's x_row_index
    and moe_fused_swiglu's ClampedSiluGlu; "all" does not include them):
      xidx  the routed op reads x's rows by index (x_row_index): no dispatch buffer, no row gather
      fused the routed experts by moe_fused_swiglu on a core grid 8 x 8 instead of unified_routed_expert_moe
    (xidx and fused exclude each other: moe_fused_swiglu reads a dispatch buffer)."""
    value = os.environ.get("HY4_SHARED_TRIMS", "") if value is None else value
    names = {v for v in value.split(",") if v}
    if "all" in names:
        names = (names - {"all"}) | {"out", "x", "skip"}
    assert names <= {"out", "x", "skip", "xidx", "fused", "xg", "unit"}, f"HY4_SHARED_TRIMS: {sorted(names)}"
    assert not (names & {"xidx", "fused"} and "unit" in names), "HY4_SHARED_TRIMS: unit replaces the routed op"
    assert not {"xidx", "fused"} <= names, "HY4_SHARED_TRIMS: xidx and fused exclude each other"
    assert not {"xidx", "xg"} <= names, "HY4_SHARED_TRIMS: xidx has no dispatch buffer for xg to fill"
    return frozenset(names)


def capacity_factor(topk: int, stack_factor: int | None = None) -> int:
    """Rows of a sliced layer's dispatch buffer, in chunks of the pass's tokens (rows = factor x tokens + a tile an
    expert), for a model of ``topk`` picks a token. HY4_SHARED_CAPACITY:
      unset    ``topk``: every (token, pick) pair of a column has a row whatever the picks are, so no pass can
               overflow the buffer. This is the default because overflow is NOT handled (TtSlicedRoutedExperts,
               "cap") and the host cannot see it coming: with a buffer of 4 x the tokens a column that got about 6
               picks a token came out wrong in 609 of 1,024 and in 3,543 of 4,096 tokens on the board
               (tests/hy4/test_hy4_sliced_cell.py test_sliced_cell_overfull with HY4_PF_CELL_CAPACITY=4). The larger
               buffer changes no value and no time that was measured while nothing overflows (the stack's cache rows
               at 78 layers equal in every bit, the pass within 0.3 %).
      <n>      n: an explicit smaller buffer (it warns at build; 4 is the buffer of the forms before 2026-12-02)
      stack    the factor of the stack that builds the layer (``stack_factor``: tt_prefill_block.py hands its
               dispatch_buffer_capacity_factor down; Hy4's bridge builds with 8). Without a stack: ``topk``.
    """
    value = os.environ.get("HY4_SHARED_CAPACITY", "").strip()
    if not value or (value == "stack" and stack_factor is None):
        return int(topk)
    factor = int(stack_factor) if value == "stack" else int(value)
    assert factor >= 1, f"HY4_SHARED_CAPACITY={value!r}"
    return factor


def buffer_rows(tokens: int, capacity: int, local: int = 64, topk: int = 8) -> int:
    """Rows of a chip's dispatch buffer for ``tokens`` tokens a pass: ``capacity`` x tokens (never more than the
    ``topk`` picks a token: every pair then has a row) and a tile of alignment per local expert, in whole tiles."""
    rows = min(int(capacity), int(topk)) * tokens + ttnn.TILE_SIZE * (local - 1)
    return -(-rows // ttnn.TILE_SIZE) * ttnn.TILE_SIZE


def _page(row_bytes: int) -> int:
    return -(-row_bytes // DRAM_ALIGNMENT) * DRAM_ALIGNMENT


def _column_blocks(tiles_per_row: int, tile_rows: int, n_cores: int, batch: int):
    """(block, blocks, read batch): the untilize's unit of work is one tile row's column block of ``block`` tiles
    (``blocks`` of them a row); the count that makes the busiest core's share of rows smallest (the MOST blocks on a
    tie, segments of at least 1 KB: several units a core let its reads, untilize and writes overlap)."""
    best = None
    for b in (1, 2, 3, 4, 6, 8):
        if tiles_per_row % b or (b > 1 and (tiles_per_row // b) % 8):
            continue
        if b > 1 and (tiles_per_row // b) * 64 < 1024:
            continue
        load = -(-max(tile_rows, 1) * b // n_cores) / b
        if best is None or load < best[0] + 1e-9:
            best = (load, b)
    blocks = best[1]
    block = tiles_per_row // blocks
    step = block if block <= 64 else math.gcd(batch, block)
    return block, blocks, step


@dataclass
class SharedExpertTensors:
    """One layer's routed experts in the shared order, as mesh tensors (one shard a chip; DRAM interleaved BFP4, or
    BFP8 for a diagnostic: fused/moe/shared.py HY4_SHARED_BFP8_LAYERS; the stock routed op only).

    gate_up: [1, 1, entries * 2 * emb, slice]; down: [1, 1, entries * slice, emb]; ``routed``: the leading entries
    that are the chip's routed experts (mesh column g: experts [routed * g, routed * (g + 1)))."""

    gate_up: ttnn.Tensor
    down: ttnn.Tensor
    routed: int = 64

    def views(self, emb_dim: int):
        """(gate, up, down) lists of per-expert views (no DRAM allocated: ttnn.narrow at a multiple of 8 pages)."""
        channels = self.gate_up.shape[-1]
        assert self.down.shape[-1] == emb_dim and self.gate_up.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        gate = [ttnn.narrow(self.gate_up, 2, 2 * e * emb_dim, emb_dim) for e in range(self.routed)]
        up = [ttnn.narrow(self.gate_up, 2, (2 * e + 1) * emb_dim, emb_dim) for e in range(self.routed)]
        down = [ttnn.narrow(self.down, 2, e * channels, channels) for e in range(self.routed)]
        return gate, up, down


# Layers whose routed experts run sliced when the prefill stack is built: {global layer index: SharedExpertTensors}.
# Empty (the default): the stack as it is. Whoever owns the shared tensors registers them BEFORE building the stack
# (tt_prefill_block.py hands TtMoe ``registered(layer_idx)``) and clears the registry when the tensors go.
_REGISTRY: dict = {}


def register(layer_idx: int, tensors: SharedExpertTensors) -> None:
    _REGISTRY[int(layer_idx)] = tensors


def registered(layer_idx: int):
    return _REGISTRY.get(int(layer_idx))


def clear() -> None:
    _REGISTRY.clear()


_CAPACITY_WARNED = False


class TtSlicedRoutedExperts:
    """The routed half of a MoE layer on SharedExpertTensors: forward(x, scores, indices) -> routed output."""

    def __init__(
        self,
        mesh_device,
        shared: SharedExpertTensors,
        *,
        tt_ccl,
        expert_dispatch_table: torch.Tensor,
        num_routed_experts: int,
        num_experts_per_tok: int,
        seq_len_per_chip: int,
        emb_dim: int,
        sp_axis: int,
        sp_num_links: int,
        tp_num_links: int,
        sp_topology,
        tp_topology,
        activation,
        capacity_factor: int | None = None,
        compute_kernel_config=COMPUTE_KERNEL_CONFIG_LOFI,
        routing_use_l1_small_for_semaphores: bool = False,
    ):
        self.mesh_device, self.shared, self.tt_ccl = mesh_device, shared, tt_ccl
        self.sp_axis, self.tp_axis = sp_axis, 1 - sp_axis
        self.sp, self.groups = (int(mesh_device.shape[a]) for a in (self.sp_axis, self.tp_axis))
        self.local = shared.routed
        assert self.local * self.groups == num_routed_experts, (self.local, self.groups, num_routed_experts)
        self.num_routed_experts, self.topk = num_routed_experts, num_experts_per_tok
        self.chunk, self.emb_dim = seq_len_per_chip, emb_dim
        self.tokens = seq_len_per_chip * self.sp
        assert self.chunk % BANKS == 0 and self.tokens % ttnn.TILE_SIZE == 0
        self.sp_num_links, self.tp_num_links = sp_num_links, tp_num_links
        self.sp_topology, self.tp_topology = sp_topology, tp_topology
        self.activation, self.compute_kernel_config = activation, compute_kernel_config
        # rows of the chip's dispatch buffer: capacity_factor x the chunk's tokens (a chip reads the rows of ALL the
        # (token, pick) pairs of its column's experts: 2 x the tokens when the picks are even over the 4 columns),
        # and a tile of alignment per local expert. With capacity_factor = the picks a token (None: the default)
        # every pair has a row. With less, a column whose regions (each rounded up to a tile) need more than ``cap`` rows OVERFLOWS, and
        # that is NOT handled: the counts and region offsets stay whole (offset_cumsum knows no cap), the pairs at
        # and past row ``cap`` get the skip value as their row (shared_index.cpp), are not gathered and not
        # computed (unit_reader.cpp stops at the buffer's end; the stock op reads past the dispatch buffer for
        # them and its writer drops the tiles), and post_combine_reduce does not drop them: its reader skips the
        # READ of a slot whose row is the skip value, its compute kernel decides by the group mask alone, so the
        # pick's weight multiplies whatever row the core read last and that product is ADDED. The counts are known
        # on the device only (masked_bincount inside the pass): the host cannot refuse such a pass. So a factor
        # below the picks a token is right only while no column of a pass exceeds it (``overflows``: the host's
        # check for a test that knows the picks).
        if capacity_factor is None:
            capacity_factor = num_experts_per_tok
        self.capacity_factor = min(int(capacity_factor), num_experts_per_tok)
        self.cap = buffer_rows(self.tokens, capacity_factor, self.local, num_experts_per_tok)
        global _CAPACITY_WARNED
        if self.capacity_factor < num_experts_per_tok and not _CAPACITY_WARNED:
            _CAPACITY_WARNED = True  # (once a process: every sliced layer of every stack has the same factor)
            logger.warning(
                f"HY4_G50S sliced routed experts: dispatch buffer {self.cap} rows = {self.capacity_factor} x "
                f"{self.tokens} tokens + alignment, less than the {num_experts_per_tok} picks a token: a pass with "
                f"more pairs in one column of {self.local} experts is computed wrong and nothing raises "
                f"(the default, {num_experts_per_tok}, holds every pass)"
            )
        self.gate_views, self.up_views, self.down_views = shared.views(emb_dim)
        self.stage_times = bool(os.environ.get("HY4_SHARED_STAGE_TIMES"))
        self.last_stage_ms = {}
        self._logged = False
        # x untilized per chip before the gather over the sequence axis (rows gathered) instead of after it
        self.x_row_major_gather = os.environ.get("HY4_SHARED_X_RM_GATHER", "0") == "1"
        # data-movement processors a core gives the row gather (1 or 2)
        self.gather_processors = int(os.environ.get("HY4_SHARED_GATHER_PROCESSORS", "2"))
        self.trims = _trims()
        assert shared.gate_up.dtype == ttnn.bfloat4_b or not self.trims & {"unit", "fused"}, (
            f"HY4_SHARED_TRIMS {sorted(self.trims)}: the unit / fused programs read BFP4 weights only, these are "
            f"{shared.gate_up.dtype} (HY4_SHARED_BFP8_LAYERS: the stock routed op)"
        )
        if self.trims:
            logger.info(f"HY4_G50P sliced routed experts: trims {sorted(self.trims)}")

        # counts / region offsets over groups of `local` experts: every chip of a column gets the same values
        self.routing_setup = TtMoERoutingSetup(
            mesh_device,
            expert_dispatch_table,
            num_links=sp_num_links,
            experts_per_chip=self.local,
            use_l1_small_for_semaphores=routing_use_l1_small_for_semaphores,
            sp_axis=sp_axis,
        )
        # the chip's local experts' global ids: [local] per chip, column g holds local * g ..
        coords = torch.arange(self.groups).reshape((1, self.groups) if sp_axis == 0 else (self.groups, 1))
        ids = coords.expand(tuple(mesh_device.shape))[..., None] * self.local + torch.arange(self.local)
        table = ttnn.from_torch(
            ids.to(torch.int32),
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1)),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            dtype=ttnn.uint32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.local_ids = ttnn.squeeze(ttnn.squeeze(table, 0), 0)
        # the group mask post_combine_reduce skips other columns' picks with: >= 0 for this column's experts
        mask = torch.full((self.groups, num_routed_experts + 1), -1, dtype=torch.int32)
        for g in range(self.groups):
            mask[g, g * self.local : (g + 1) * self.local] = 0
        mask = mask.reshape((1, self.groups, -1) if sp_axis == 0 else (self.groups, 1, -1)).expand(
            *tuple(mesh_device.shape), -1
        )
        self.group_mask = ttnn.squeeze(
            ttnn.squeeze(
                ttnn.from_torch(
                    mask.contiguous(),
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1)),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh_device,
                    dtype=ttnn.int32,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                0,
            ),
            0,
        )
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        assert grid.x >= self.sp, "the row index runs one core a source chunk on the first core row"

    @staticmethod
    def overflows(picks: torch.Tensor, cap: int, local: int = 64, groups: int = 4) -> list:
        """Host: the columns whose pairs do not fit ``cap`` buffer rows, as (column, rows needed), from a pass's picks
        [S, topk] (global expert ids; a padded token's sentinel id past the last expert counts nowhere)."""
        counts = torch.bincount(picks.flatten().long(), minlength=local * groups + 1)[: local * groups]
        need = ((counts + ttnn.TILE_SIZE - 1) // ttnn.TILE_SIZE * ttnn.TILE_SIZE).reshape(groups, local).sum(1)
        return [(g, int(n)) for g, n in enumerate(need) if int(n) > cap]

    # ---------------------------------------------------------------------------------------------- programs
    def _dm(self):
        return ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)

    def _run(self, io, program):
        if MOCK:
            ttnn.experimental.prepare_generic_op(io, program)
        else:
            ttnn.generic_op(io, program)

    def row_index(self, indices_rm, all_offsets, inverse: bool = False):
        """[1, 1, S, topk] uint32: per (token, pick) its row in the chip's dispatch buffer, or ``cap``.
        inverse: returns (that, [1, cap] uint32 in one page: per buffer row the token whose row it is), for a
        routed-expert op that reads x by row index (rows nobody was given hold whatever was there)."""
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.tokens, self.topk]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            self.mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        idx_page, out_page, off_page = _page(2 * self.topk), _page(4 * self.topk), _page(4 * self.num_routed_experts)
        n = self.chunk // BANKS
        trims = getattr(self, "trims", frozenset())
        deferred = (
            not inverse and "xg" in trims and "xidx" not in trims and not getattr(self, "x_row_major_gather", False)
        )
        if deferred:
            # The row gather that follows (untilize_gather_rows) computes and writes this row index in its writer:
            # nothing is launched here. ONE index can wait at a time, and it must be taken by the next
            # untilize_gather_rows of this object (an index nobody writes would be read as it lies in DRAM).
            waiting = getattr(self, "_row_index_pending", None)
            assert waiting is None, "a deferred row index was never written: no untilize_gather_rows took it"
            self._row_index_pending = (out, indices_rm, all_offsets)
            return out
        scratch = BANKS * n * (idx_page + out_page) + off_page + 64 + 64
        inv = None
        if inverse:
            assert 4 * self.cap % DRAM_ALIGNMENT == 0
            inv = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, self.cap]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, ttnn.DRAM_MEMORY_CONFIG
            )
            scratch += 4 * self.local + 4 * self.cap + 64
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.sp - 1, 0))])
        rt = ttnn.RuntimeArgs()
        for r in range(self.sp):
            rt[r][0] = [r]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "shared_index.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_SCRATCH,
                self.chunk,
                self.topk,
                self.local,
                self.cap,
                idx_page,
                out_page,
                off_page,
                int(inverse),
            ],  # fmt: skip
            runtime_args=rt,
            common_runtime_args=[
                indices_rm.buffer_address(),
                all_offsets.buffer_address(),
                self.local_ids.buffer_address(),
                out.buffer_address(),
                inv.buffer_address() if inverse else 0,
            ],
            config=self._dm(),
        )
        cb = ttnn.CBDescriptor(
            total_size=scratch,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=scratch)
            ],
        )
        io = [indices_rm, all_offsets, self.local_ids] + ([inv] if inverse else []) + [out]
        self._run(io, ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb]))
        return (out, inv) if inverse else out

    def gather_rows(self, x_rm, row_index, batch: int = 8, processors: int | None = None):
        """[cap, emb] bf16 row-major: x's rows at the rows of their local picks. Every core takes a range of the
        tokens; with ``processors`` 2 its two data-movement processors take half of it each (NoC 0 and NoC 1): that
        form compiles on the mock and has NOT run on the board (the measured form is 1)."""
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.cap, self.emb_dim]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            self.mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        processors = processors or getattr(self, "gather_processors", 1)
        gx, gy = self.grid
        n_movers = gx * gy * processors
        row_bytes, index_page = 2 * self.emb_dim, _page(4 * self.topk)
        assert row_bytes % DRAM_ALIGNMENT == 0 and processors in (1, 2)
        max_tokens = -(-self.tokens // n_movers)
        scratch = max_tokens * index_page + batch * row_bytes + 64
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        dm = ttnn.DataMovementConfigDescriptor
        configs = [
            dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        ]
        kernels, cbs = [], []
        for p in range(processors):
            rt = ttnn.RuntimeArgs()
            for y in range(gy):
                for x in range(gx):
                    i = (y * gx + x) * processors + p
                    rt[x][y] = [i * self.tokens // n_movers, (i + 1) * self.tokens // n_movers]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "shared_gather.cpp"),
                    core_ranges=cores,
                    compile_time_args=[CB_SCRATCH + p, row_bytes, self.topk, self.cap, index_page, batch, max_tokens],
                    runtime_args=rt,
                    common_runtime_args=[x_rm.buffer_address(), row_index.buffer_address(), out.buffer_address()],
                    config=configs[p],
                    defines=[("HY4_GATHER_SKIP", "1")] if "skip" in getattr(self, "trims", ()) else [],
                )
            )
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=scratch,
                    core_ranges=cores,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH + p, data_format=ttnn.uint32, page_size=scratch)
                    ],
                )
            )
        self._run([x_rm, row_index, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return out

    def untilize_used(self, t, counts=None, regions=None, batch: int = 32):
        """Row-major bf16 copy of a TILE tensor [.., rows, width] (bf8 or bf16). With ``counts`` and ``regions`` (the
        routed-expert op's: one page of num_routed_experts uint32 each) only the tile rows the chip's local experts'
        regions reach are read, converted and written (the other rows of the result are not written); without them
        all rows. Every core takes a contiguous share of the tile rows in use; no fabric, no semaphore."""
        rows, width = int(t.shape[-2]), int(t.shape[-1])
        assert t.layout == ttnn.TILE_LAYOUT and rows % ttnn.TILE_SIZE == 0 and width % ttnn.TILE_SIZE == 0
        assert t.dtype in (ttnn.bfloat8_b, ttnn.bfloat16), t.dtype
        tiles_per_row, tile_rows = width // ttnn.TILE_SIZE, rows // ttnn.TILE_SIZE
        in_tile = BF8_TILE_BYTES if t.dtype == ttnn.bfloat8_b else BF16_TILE_BYTES
        assert (2 * width) % DRAM_ALIGNMENT == 0
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(t.shape)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
        gx, gy = self.grid
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        use_counts = counts is not None
        experts_page = _page(4 * self.num_routed_experts)
        # (with counts: the regions fill about 2 x the tokens' rows when the picks are even over the columns, half of
        # a buffer of capacity 4; the estimate is that one whatever the capacity, so the split does not follow it)
        in_use = tile_rows
        if use_counts:
            in_use = tile_rows // 2
            if getattr(self, "tokens", None):
                in_use = min(in_use, buffer_rows(self.tokens, 4, self.local) // 2 // ttnn.TILE_SIZE)
        block, blocks, step = _column_blocks(tiles_per_row, max(1, in_use), gx * gy, batch)
        assert tiles_per_row % block == 0 and block % step == 0
        rt = ttnn.RuntimeArgs()
        for y in range(gy):
            for x in range(gx):
                rt[x][y] = [y * gx + x]
        dm = ttnn.DataMovementConfigDescriptor
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "used_untilize_reader.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_UT_IN,
                CB_UT_PARAM_COMPUTE,
                CB_UT_PARAM_WRITER,
                CB_UT_SCRATCH,
                tiles_per_row,
                step,
                in_tile,
                tile_rows,
                gx * gy,
                self.local,
                experts_page,
                int(use_counts),
                block,
            ],  # fmt: skip
            runtime_args=rt,
            common_runtime_args=[t.buffer_address()]
            + (
                [counts.buffer_address(), regions.buffer_address(), self.local_ids.buffer_address()]
                if use_counts
                else []
            ),
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "used_untilize_compute.cpp"),
            core_ranges=cores,
            compile_time_args=[CB_UT_IN, CB_UT_OUT, CB_UT_PARAM_COMPUTE, block],
            runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "used_untilize_writer.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_UT_OUT,
                CB_UT_PARAM_WRITER,
                block,
                2 * width,
                blocks,
                CB_UT_WSCRATCH,
                self.local,
                experts_page,
                int(use_counts),
            ],  # fmt: skip
            runtime_args=[],
            common_runtime_args=[out.buffer_address()]
            + (
                [counts.buffer_address(), regions.buffer_address(), self.local_ids.buffer_address()]
                if use_counts
                else []
            ),
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        )

        def cb(index, fmt, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
            )

        scratch = 2 * experts_page + 64 + 64
        cbs = [
            # the writer's own copy of the counts, regions and table (the rows a region uses)
            cb(CB_UT_WSCRATCH, ttnn.uint32, scratch, 1),
            # two tile rows of bf8 input in flight, one of bf16 (L1); the rows of two tile rows packed
            cb(CB_UT_IN, t.dtype, in_tile, tiles_per_row * (2 if t.dtype == ttnn.bfloat8_b else 1)),
            cb(CB_UT_OUT, ttnn.bfloat16, BF16_TILE_BYTES, tiles_per_row * 2),
            cb(CB_UT_PARAM_COMPUTE, ttnn.uint32, 64, 1),
            cb(CB_UT_PARAM_WRITER, ttnn.uint32, 64, 1),
            cb(CB_UT_SCRATCH, ttnn.uint32, scratch, 1),
        ]
        io = [t, out] + ([counts, regions, self.local_ids] if use_counts else [])
        self._run(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
        return out

    def untilize_gather_rows(self, x, row_index, batch: int = 32):
        """[cap, emb] bf16 row-major: ``gather_rows(untilize(x), row_index)`` as ONE program, from x [.., S, emb] TILE
        bf16: every core untilizes a contiguous share of x's tile rows (the untilize's reader and compute kernel) and
        its writer puts each token's row at the rows of the token's local picks. No fabric, no semaphore."""
        rows, width = int(x.shape[-2]), int(x.shape[-1])
        assert x.layout == ttnn.TILE_LAYOUT and x.dtype == ttnn.bfloat16, (x.layout, x.dtype)
        assert rows == self.tokens and width == self.emb_dim and rows % ttnn.TILE_SIZE == 0, (x.shape, self.tokens)
        tiles_per_row, tile_rows = width // ttnn.TILE_SIZE, rows // ttnn.TILE_SIZE
        row_bytes, index_page = 2 * width, _page(4 * self.topk)
        assert row_bytes % DRAM_ALIGNMENT == 0
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([self.cap, self.emb_dim]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            self.mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        gx, gy = self.grid
        n_cores = gx * gy
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        # units: a tile row's column block of `block` tiles; the reader gives core k the units [k U / N, (k + 1) U / N)
        block, blocks, step = _column_blocks(tiles_per_row, tile_rows, n_cores, batch)
        assert tiles_per_row % block == 0 and block % step == 0
        max_units = -(-tile_rows * blocks // n_cores)
        max_span = min(tile_rows, (max_units - 1) // blocks + 2)  # tile rows a core's units can span
        experts_page = _page(4 * self.num_routed_experts)
        # a row index from a deferred row_index(): this program's writer computes and writes it
        entry = getattr(self, "_row_index_pending", None)
        fused = entry is not None
        if fused:  # (the index row_index() deferred to this program: this one and no other)
            assert entry[0] is row_index, "untilize_gather_rows: another row index is waiting to be written"
            self._row_index_pending = None
        pick_page, off_page = _page(2 * self.topk), _page(4 * self.num_routed_experts)
        if fused:
            _, picks_rm, offsets = entry
            assert self.chunk % BANKS == 0, self.chunk
            max_picks = self.chunk + max_span * ttnn.TILE_SIZE  # picks from a chunk start to the end of a span
        else:
            max_picks = 0
        rt = ttnn.RuntimeArgs()
        for y in range(gy):
            for xx in range(gx):
                rt[xx][y] = [y * gx + xx]
        dm = ttnn.DataMovementConfigDescriptor
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "used_untilize_reader.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_UT_IN,
                CB_UT_PARAM_COMPUTE,
                CB_UT_PARAM_WRITER,
                CB_UT_SCRATCH,
                tiles_per_row,
                step,
                BF16_TILE_BYTES,
                tile_rows,
                n_cores,
                self.local,
                experts_page,
                0,
                block,
            ],  # fmt: skip
            runtime_args=rt,
            common_runtime_args=[x.buffer_address()],
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "used_untilize_compute.cpp"),
            core_ranges=cores,
            compile_time_args=[CB_UT_IN, CB_UT_OUT, CB_UT_PARAM_COMPUTE, block],
            runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "shared_scatter_writer.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_UT_OUT,
                CB_UT_PARAM_WRITER,
                CB_UT_SCRATCH,
                block,
                row_bytes,
                self.topk,
                self.cap,
                index_page,
                max_units,
                blocks,
                max_span,
                int(fused),
                self.chunk,
                self.local,
                pick_page,
                off_page,
                max_picks,
            ],  # fmt: skip
            runtime_args=[],
            common_runtime_args=[row_index.buffer_address(), out.buffer_address()]
            + ([picks_rm.buffer_address(), offsets.buffer_address(), self.local_ids.buffer_address()] if fused else []),
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        )

        def cb(index, fmt, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
            )

        scratch = max_span * ttnn.TILE_SIZE * index_page + 64  # (the writer's: its tokens' row-index pages)
        if fused:  # (+ the picks from the chunk start, an offsets page, the expert table)
            scratch += max_picks * pick_page + off_page + 64
        cbs = [
            cb(CB_UT_IN, ttnn.bfloat16, BF16_TILE_BYTES, tiles_per_row),
            cb(CB_UT_OUT, ttnn.bfloat16, BF16_TILE_BYTES, tiles_per_row * 2),
            cb(CB_UT_PARAM_COMPUTE, ttnn.uint32, 64, 1),
            cb(CB_UT_PARAM_WRITER, ttnn.uint32, 64, 1),
            cb(CB_UT_SCRATCH, ttnn.uint32, scratch, 1),
        ]
        io = [x, row_index, out] + ([picks_rm, offsets, self.local_ids] if fused else [])
        self._run(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
        return out

    def routed_unit(
        self,
        buffer,
        region_offsets,
        counts,
        m_max: int | None = None,
        part: int | None = None,
    ):
        """The chip's local experts on the rows of the dispatch buffer -> bf8 tiles [cap, emb], each expert's rows in
        its region: what ``routed`` gives, by ONE program of this module (the trim ``unit``). Every core of the grid
        runs it; a core's tasks (pieces of at most ``m_max`` tile rows of an expert-slice, cut by the reader from the
        real counts: the kernel-agent line's form, 9d2b21e521d) are derived on the device; the core reads its slices'
        gate, up and down tiles itself and runs the op's tile arithmetic (kernels/unit_compute.cpp). No fabric, no
        semaphore, nothing between cores. ``part``: down's output tiles a pass over its K rows (one bank's run).
        HY4_UNIT_M / HY4_UNIT_P: m_max / part for a job (defaults 5 / 8)."""
        m_max = m_max or int(os.environ.get("HY4_UNIT_M", "5"))
        part = part or int(os.environ.get("HY4_UNIT_P", "8"))
        shared = self.shared
        emb, channels = self.emb_dim, int(shared.gate_up.shape[-1])
        tile = ttnn.TILE_SIZE
        bw, n_gu, kd, nd, w = 16, channels // tile, channels // tile, emb // tile, 8
        nb = emb // tile // bw
        assert tuple(buffer.shape)[-2:] == (self.cap, emb) and buffer.dtype == ttnn.bfloat16, (
            buffer.shape,
            buffer.dtype,
        )
        assert buffer.layout == ttnn.ROW_MAJOR_LAYOUT and n_gu == BANKS and nb * bw * tile == emb and nd % part == 0
        assert part % w == 0 and 1 <= m_max <= 8 and self.local <= self.grid[0] * self.grid[1]
        assert (nd // BANKS) % part == 0 and nd % BANKS == 0  # a down part is one bank's run of `part` tiles
        for t in (shared.gate_up, shared.down):
            mc = t.memory_config()
            assert t.dtype == ttnn.bfloat4_b and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
            assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(buffer.shape)), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, self.mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
        gx, gy = self.grid
        # Every core of the grid runs the program with its index as its one runtime argument. The reader derives the
        # tasks on the device from the counts page (kernels/unit_reader.cpp): each slice cut into ceil(T / m_max)
        # near-equal pieces, core c takes piece c and piece c + cores.
        n_cores = gx * gy
        assert self.local <= n_cores, (self.local, n_cores)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        rt = ttnn.RuntimeArgs()
        for y in range(gy):
            for x in range(gx):
                rt[x][y] = [y * gx + x]
        experts_page, row_bytes = _page(4 * self.num_routed_experts), 2 * emb
        dm = ttnn.DataMovementConfigDescriptor
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "unit_reader.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_U_X_RM,
                CB_U_GATE,
                CB_U_DOWN,
                CB_U_PARAM_C,
                CB_U_PARAM_W,
                CB_U_SCRATCH,
                m_max,
                part,
                bw,
                nb,
                n_gu,
                kd,
                nd,
                experts_page,
                row_bytes,
                self.cap // tile,
                BF4_TILE_BYTES,
                self.local,
                n_cores,
            ],  # fmt: skip
            runtime_args=rt,
            common_runtime_args=[
                buffer.buffer_address(),
                counts.buffer_address(),
                region_offsets.buffer_address(),
                self.local_ids.buffer_address(),
                shared.gate_up.buffer_address(),
                shared.down.buffer_address(),
            ],
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "unit_compute.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_U_X_RM,
                CB_U_X,
                CB_U_GATE,
                CB_U_UP,
                CB_U_PG,
                CB_U_PU,
                CB_U_ACT,
                CB_U_DOWN,
                CB_U_PD,
                CB_U_OUT,
                CB_U_PARAM_C,
                m_max,
                part,
                bw,
                nb,
                n_gu,
                kd,
                nd,
                w,
            ],  # fmt: skip
            runtime_args=[],
            # the routed-expert op's: LoFi, a bf16 DEST
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                dst_full_sync_en=False,
            ),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "unit_writer.cpp"),
            core_ranges=cores,
            compile_time_args=[
                CB_U_UP,
                CB_U_OUT,
                CB_U_PARAM_W,
                m_max,
                part,
                bw,
                nb,
                n_gu,
                nd,
                w,
                BF4_TILE_BYTES,
                BF8_TILE_BYTES,
            ],  # fmt: skip
            runtime_args=[],
            common_runtime_args=[shared.gate_up.buffer_address(), out.buffer_address()],
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        )

        def cb(index, fmt, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
            )

        sizes = [
            (CB_U_X_RM, ttnn.bfloat16, BF16_TILE_BYTES, 2 * bw),  # two strips (a strip: 32 rows of a K-block's columns)
            (CB_U_X, ttnn.bfloat8_b, BF8_TILE_BYTES, m_max * bw),  # one K-block of x, tilized
            (CB_U_GATE, ttnn.bfloat4_b, BF4_TILE_BYTES, 2 * bw * n_gu),  # two K-blocks of weights each
            (CB_U_UP, ttnn.bfloat4_b, BF4_TILE_BYTES, 2 * bw * n_gu),
            (CB_U_PG, ttnn.bfloat16, BF16_TILE_BYTES, m_max * n_gu),
            (CB_U_PU, ttnn.bfloat16, BF16_TILE_BYTES, m_max * n_gu),
            (CB_U_ACT, ttnn.bfloat8_b, BF8_TILE_BYTES, m_max * n_gu),
            (CB_U_DOWN, ttnn.bfloat4_b, BF4_TILE_BYTES, 8 * part),  # two read batches of four K rows of a part
            (CB_U_PD, ttnn.bfloat16, BF16_TILE_BYTES, m_max * part),
            (CB_U_OUT, ttnn.bfloat8_b, BF8_TILE_BYTES, 4 * w),
            (CB_U_PARAM_C, ttnn.uint32, 64, 1),
            (CB_U_PARAM_W, ttnn.uint32, 64, 1),
            # the reader's scratch: counts, regions, table, then its gate staging (a quarter K-block: 4 K rows x 8 banks)
            (CB_U_SCRATCH, ttnn.uint32, 2 * experts_page + 64 + 64 + (bw // 4) * n_gu * BF4_TILE_BYTES, 1),
        ]
        total = sum(page * pages for _, _, page, pages in sizes)
        assert total <= UNIT_L1_CAP, (
            f"the unit program's circular buffers take {total} B a core (m_max {m_max}, part {part}); the cap is "
            f"{UNIT_L1_CAP}: with more this program would no longer end below the serving form's lowest L1 tensor"
        )
        if not getattr(self, "_unit_logged", False):
            self._unit_logged = True
            logger.info(
                f"HY4_PF unit program: {self.local} slices on {gx} x {gy} cores (pieces derived on the device), chunks of {m_max} tile rows, down in "
                f"parts of {part} tiles; circular buffers {sum(page * pages for _, _, page, pages in sizes)} B a core"
            )
        io = [buffer, counts, region_offsets, self.local_ids, shared.gate_up, shared.down, out]
        program = ttnn.ProgramDescriptor(
            kernels=[reader, writer, compute], semaphores=[], cbs=[cb(*size) for size in sizes]
        )
        self._run(io, program)
        return out

    def routed(self, buffer, region_offsets, counts, by_index=None):
        """The chip's local experts on the rows of ``buffer`` (the dispatch buffer, or x with by_index) -> bf8 tiles
        [rows, emb], each expert's rows in its region."""
        if "unit" in self.trims:
            assert not by_index, "unit reads the dispatch buffer"
            return self.routed_unit(buffer, region_offsets, counts)
        if "fused" not in self.trims:
            return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                buffer,
                region_offsets,
                counts,
                self.local_ids,
                self.gate_views,
                self.up_views,
                self.down_views,
                max_dispatched_tokens_per_expert=min(self.tokens, self.cap),
                compute_kernel_config=self.compute_kernel_config,
                activation=self.activation,
                **(by_index or {}),
            )
        from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import _fused_compute_config

        if getattr(self, "_views2", None) is None:  # the op takes rank-2 weights: the views reshaped (no copy)
            r2 = lambda views: [ttnn.reshape(v, (v.shape[-2], v.shape[-1])) for v in views]
            self._views2 = (r2(self.gate_views), r2(self.up_views), r2(self.down_views))
            for a, b in zip(sum(self._views2, []), self.gate_views + self.up_views + self.down_views):
                assert a.buffer_address() == b.buffer_address()
        y = ttnn.empty(
            buffer.shape,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.experimental.deepseek_prefill.moe_fused_swiglu(
            buffer,
            *self._views2,
            counts,
            self.local_ids,
            input_m_tiles=min(self.tokens, self.cap) // ttnn.TILE_SIZE,
            core_grid=ttnn.CoreCoord(8, 8),
            compute_kernel_config=_fused_compute_config(self.compute_kernel_config),
            activation=self.activation,
            output=y,
            expert_region_offsets=region_offsets,
            read_x_at_offset=True,
        )
        return y

    # ----------------------------------------------------------------------------------------------- forward
    def _sp_gather(self, t, dim):
        return ttnn.experimental.all_gather_async(
            t,
            dim=dim,
            cluster_axis=self.sp_axis,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.sp_axis),
            num_links=self.sp_num_links,
            topology=self.sp_topology,
            num_workers_per_link=8,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward(self, x, scores, indices):
        """x [1, S / sp, emb] TILE bf16 (gathered over the hidden axis), scores [S / sp, topk] bf16 and indices
        [S / sp, topk] uint16, both TILE as the gate returns them. Returns [1, 1, S / sp, emb / tp] TILE."""
        marks = [("start", time.perf_counter())]

        controller, layer = getattr(self, "trace_marks", None) or (None, -1)

        def mark(name):
            if self.stage_times and not MOCK:
                ttnn.synchronize_device(self.mesh_device)
                marks.append((name, time.perf_counter()))
            # (splits a capture only with the stage marks on: utils/sub_device_trace.py. The path's last stage is
            # closed by the layer's own mark "sliced": a segment with no device work cannot be closed.)
            if controller is not None and not name.startswith("reduce-scatter over the hidden"):
                controller.mark(("sl " + name, layer))

        if controller is not None:
            controller.mark(("sl (shared expert, TP gather of x: before the path)", layer))

        routing = self.routing_setup(
            ttnn_top_k_experts_indices=indices,
            num_routed_experts=self.num_routed_experts,
            num_experts_per_tok=self.topk,
        )
        _, counts, region_offsets, _, all_offsets = routing
        mark("counts and offsets")

        S, K = self.tokens, self.topk
        x4 = ttnn.reshape(x, (1, 1, self.chunk, self.emb_dim))
        if self.x_row_major_gather:
            # the chip's own rows untilized (1/8 of the work of untilizing the gathered tensor), gathered as rows
            x_local = ttnn.untilize(x4, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            mark("untilize x (own chunk)")
            x_all = self._sp_gather(x_local, dim=2)  # [1, 1, S, emb] ROW_MAJOR
            ttnn.deallocate(x_local)
        else:
            x_all = self._sp_gather(x4, dim=2)  # [1, 1, S, emb] TILE
        idx_all = self._sp_gather(ttnn.reshape(indices, (1, 1, self.chunk, indices.shape[-1])), dim=2)
        w_all = self._sp_gather(ttnn.reshape(scores, (1, 1, self.chunk, scores.shape[-1])), dim=2)
        mark("gather over the sequence axis")

        def row_major(t, batched=False):
            if t.layout != ttnn.TILE_LAYOUT:
                return t
            if batched:
                out = self.untilize_used(t)
            else:
                out = ttnn.untilize(t, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(t)
            return out

        if not self._logged:
            self._logged = True
            logger.info(
                f"HY4_G50S sliced routed experts: gathered x {tuple(x_all.shape)} {x_all.layout}, picks "
                f"{tuple(idx_all.shape)} {idx_all.dtype} {idx_all.layout}, weights {tuple(w_all.shape)} {w_all.layout}; "
                f"dispatch buffer {self.cap} rows"
            )
        # xg: x stays in tiles; one program untilizes it and fills the dispatch buffer (behind the row index)
        x_tiles = "xg" in self.trims and "xidx" not in self.trims and x_all.layout == ttnn.TILE_LAYOUT
        x_rm = None if x_tiles else row_major(x_all, "x" in self.trims)
        idx_rm, w_rm = row_major(idx_all), row_major(w_all)
        assert tuple(idx_rm.shape) == (1, 1, S, K) and tuple(w_rm.shape) == (1, 1, S, K), (idx_rm.shape, w_rm.shape)
        mark("untilize x, picks, weights")

        row_tokens = None
        if "xidx" in self.trims:
            # the op fetches each region row's token row from x by index: no dispatch buffer, no row gather
            row_index, row_tokens = self.row_index(idx_rm, all_offsets, inverse=True)
            mark("row index")
            buffer, by_index = x_rm, dict(x_row_index=row_tokens)
        else:
            row_index = self.row_index(idx_rm, all_offsets)
            mark("row index")
            if x_tiles:
                buffer, by_index = self.untilize_gather_rows(x_all, row_index), {}
                ttnn.deallocate(x_all)
            else:
                buffer, by_index = self.gather_rows(x_rm, row_index), {}
                ttnn.deallocate(x_rm)
            mark("row gather")

        y = self.routed(buffer, region_offsets, counts, by_index)
        ttnn.deallocate(buffer)
        if row_tokens is not None:
            ttnn.deallocate(row_tokens)
        mark("routed experts (64 views)")
        if "out" in self.trims:
            y_rm = self.untilize_used(y, counts, region_offsets)
        else:
            y_rm = ttnn.untilize(y, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(y)
        mark("untilize expert output")

        part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y_rm,
            w_rm,
            idx_rm,
            self.group_mask,
            expert_dim=3,
            combine_row_index=row_index,
            skip_row=self.cap,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        for t in (y_rm, w_rm, idx_rm, row_index):
            ttnn.deallocate(t)
        mark("weighted sum of the local picks")

        out = ttnn.reduce_scatter(
            part, dim=2, cluster_axis=self.sp_axis, num_links=self.sp_num_links, topology=self.sp_topology
        )
        ttnn.deallocate(part)
        mark("reduce-scatter over the sequence axis")
        if self.groups > 1:
            summed = out
            out = ttnn.reduce_scatter(
                summed, dim=3, cluster_axis=self.tp_axis, num_links=self.tp_num_links, topology=self.tp_topology
            )
            ttnn.deallocate(summed)
            mark("reduce-scatter over the hidden axis")
        if self.stage_times and len(marks) > 1:
            self.last_stage_ms = {name: round((t - marks[i][1]) * 1e3, 3) for i, (name, t) in enumerate(marks[1:])}
            logger.info(
                f"HY4_G50S sliced routed experts, stages (ms, wall with a synchronize each): {self.last_stage_ms}"
            )
        if getattr(self, "keep_output", False) and not MOCK:  # (a test's: the result of the last call, per chip)
            self.last_output = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)]
        return out

    __call__ = forward
