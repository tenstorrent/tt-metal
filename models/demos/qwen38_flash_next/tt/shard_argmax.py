# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The greedy ids of a vocab-sharded LM head in two small programs and one all_gather (TEN-152, chained MTP drafts).

What it replaces (Qwen38FlashNextModel._greedy_device + _resolve_greedy_device, 0.175 + 0.067 ms per chain depth
[measured on the Galaxy, 11-27]): an untilize of the fp32 logits, ttnn.argmax and gather per chip, then pads, two
all_gathers (values, indices), an argmax over the row, typecasts, layouts and a gather: ~16 ops.

What runs instead, after upstream's QWEN36_SPEC_ARGMAX_FUSED (models/demos/blackhole/qwen36/tt/spec_argmax_fused.py,
atupe/qwen38-glx-mtp 9a1ead4bcd; upstream measured its fp32 drafter tail 491 -> 34 us per step on the Galaxy):
  1. tt/fused/kernels/shard_argmax/local.cpp, multi-core: reads the fp32 TILE logits in place and writes, per row, the
     order value of the chip's maximum and its lowest local column into one uint32 [32, 32] TILE;
  2. one ttnn.all_gather of that tile along the row (dim 3, the mesh row's chips in vocab order) -> [1, 1, 32, 32 D];
  3. tt/fused/kernels/shard_argmax/pick.cpp, one core: per row the chip with the strictly greatest value, scanning the
     chips upward, id = chip * vocab part + local column, written as the token-id row [1, R] (_token_ids' layout).

Exact: the ids are torch.argmax over the full vocabulary row (the lowest id among the maxima), as greedy_merge_host and
the device merge it replaces: the ranking is on the fp32 bits (order value |v| or -|v|, +0 == -0), no float reduction.
NaN logits are the only inputs where it can differ. emulate() is the kernels' arithmetic in torch (core split, two-level
merge, pick), tests/test_shard_argmax.py compares it with greedy_merge_host.
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

TILE = 32
_CB_IN0, _CB_IN1, _CB_PART1, _CB_PART2, _CB_OUT = 0, 1, 2, 3, 4  # stage 1
_SLOT_BYTES = 32 * 16  # a stage-1 partial slot: 32 rows x (order, col, 0, 0)
ORDER_INF = 0x7F800000  # the order value of +inf (fp32); above it: a positive NaN
INT32_MAX = (1 << 31) - 1


def row_split(rows):
    """The rows of the BRISC half and the NCRISC half: [0, ceil(R / 2)) and [ceil(R / 2), R) (empty at R = 1)."""
    h = (rows + 1) // 2
    return [(0, h), (h, rows)]


def stage_tile_stride(lo, hi, esz):
    """Bytes one tile takes in a RISC's staging buffer (local.cpp TILE_STRIDE)."""
    frb = 16 * esz
    ra = 64 // frb

    def chunk(a, b):
        if b <= a:
            return 0
        al, ah = a // ra * ra, (b + ra - 1) // ra * ra
        return (ah - al) * frb

    return 2 * (chunk(min(lo, 16), min(hi, 16)) + chunk(max(lo, 16) - 16, max(hi, 16) - 16))


def core_split(width_tiles, max_cores):
    """(cores, tiles per core): core c scans tiles [c * tpc, min((c + 1) * tpc, WT)), every core has tiles."""
    n = min(max_cores, width_tiles)
    tpc = -(-width_tiles // n)
    return -(-width_tiles // tpc), tpc


class ShardArgmax:
    """The greedy ids of the mesh rows' vocab-sharded logits (each chip [1, 1, R, vocab / cols] fp32 TILE, chip c of a
    row holding ids [c * part, (c + 1) * part)) -> uint32 ROW_MAJOR [1, R] on every chip of the row. Device ops only
    (a trace may capture them); every call allocates its outputs, the caller owns the result."""

    def __init__(self, mesh, vocab, cols, cluster_axis, max_cores=None):
        assert vocab % cols == 0, (vocab, cols)
        self.mesh, self.cols, self.axis = mesh, cols, cluster_axis
        self.shard = vocab // cols
        grid = mesh.compute_with_storage_grid_size()
        self.grid = ttnn.CoreCoord(grid.x, grid.y)
        self.max_cores = grid.x * grid.y if max_cores is None else max(1, min(max_cores, grid.x * grid.y))
        # NoC coordinates of the level-1 merge leader of every grid row (core (0, y)); row 0's is the root.
        self.leaders = []
        for y in range(grid.y):
            self.leaders += list(fp.noc_xy(mesh, ttnn.CoreCoord(0, y)))

    def local(self, logits):
        """Stage 1: [1, 1, 32, 32] uint32 TILE (DRAM) per chip; row r < R: lane 0 = the order value of the part's row
        maximum, lane 1 = its lowest local column. logits is not freed."""
        rows, width = int(logits.shape[2]), int(logits.shape[3])
        assert tuple(logits.shape)[:2] == (1, 1) and 1 <= rows <= TILE, logits.shape
        assert width == self.shard, f"logits width {width}, vocab part {self.shard}"
        assert logits.layout == ttnn.TILE_LAYOUT and logits.dtype in (ttnn.float32, ttnn.bfloat16), logits.dtype
        assert not logits.is_sharded(), "interleaved logits"
        fp32 = logits.dtype == ttnn.float32
        wt = int(logits.padded_shape[3]) // TILE
        n, tpc = core_split(wt, self.max_cores)
        crs = ttnn.num_cores_to_corerangeset(n, self.grid, row_wise=True)  # core c = y * grid.x + x
        ng = -(-n // self.grid.x)  # grid rows in use
        esz = 4 if fp32 else 2
        halves = [(h, lo, hi) for h, (lo, hi) in enumerate(row_split(rows)) if hi > lo]
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, TILE, TILE]), ttnn.uint32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        cbs = []
        for h, lo, hi in halves:
            size = tpc * stage_tile_stride(lo, hi, esz) + 64
            cbs.append(_cb((_CB_IN0, _CB_IN1)[h], size, crs))
        for idx, size in ((_CB_PART1, self.grid.x * _SLOT_BYTES), (_CB_PART2, ng * _SLOT_BYTES)):
            cbs.append(_cb(idx, size, crs))
        cbs.append(_cb(_CB_OUT, 64 + 4096 + _SLOT_BYTES, crs))
        # 0 / 1: the level-1 post counters of the two halves, 2 / 3: level 2 (all four, even when one half is idle)
        sems = [fp.semaphore(i, crs) for i in range(4)]
        accessors = fp.accessor_args(logits) + fp.accessor_args(out)
        common = [logits.buffer_address(), out.buffer_address()] + self.leaders[: 2 * ng]
        kernels = []
        for h, lo, hi in halves:
            ct = [rows, width, wt, int(fp32), int(self.grid.x), n, tpc, lo, hi, h, (_CB_IN0, _CB_IN1)[h]]
            ct += [_CB_PART1, _CB_PART2, _CB_OUT] + accessors
            make = fp.reader_kernel if h == 0 else fp.writer_kernel
            kernels.append(make(fp.kernel_source("shard_argmax", "local.cpp"), crs, ct, [], common_runtime_args=common))
        ttnn.generic_op([logits, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        out.update_tensor_topology(logits.tensor_topology())  # generic_op leaves the allocation's default placement
        return out

    def pick(self, gathered, rows):
        """Stage 2 on one core: the ids row [1, rows] from the all-gathered stage-1 tiles [1, 1, 32, 32 cols]
        (not freed)."""
        assert int(gathered.shape[3]) == TILE * self.cols, f"gathered width {gathered.shape[3]}, {self.cols} chips"
        assert rows % 4 == 0, f"{rows} rows: the ids page is written whole (16 B NOC write alignment)"
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, rows]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        cbs = [_cb(0, self.cols * 2048 + 64, core), _cb(1, 128 + 64, core)]
        ct = [rows, self.cols, self.shard, 0, 1] + fp.accessor_args(gathered) + fp.accessor_args(out)
        common = [gathered.buffer_address(), out.buffer_address()]
        kernel = fp.reader_kernel(
            fp.kernel_source("shard_argmax", "pick.cpp"), core, ct, [], common_runtime_args=common
        )
        ttnn.generic_op([gathered, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
        out.update_tensor_topology(gathered.tensor_topology())
        return out

    def __call__(self, logits):
        rows = int(logits.shape[2])
        tile = self.local(logits)
        gathered = ttnn.all_gather(tile, dim=3, cluster_axis=self.axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(tile)
        ids = self.pick(gathered, rows)
        ttnn.deallocate(gathered)
        return ids


def _cb(index, size, cores):
    return ttnn.CBDescriptor(
        total_size=size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=size)],
    )


# ------------------------------------------------------------------------------------------- host emulation
def order_values(values):
    """fp32 values -> the kernels' order values (int64): the bits if the sign bit is clear, else -(bits & 0x7FFFFFFF);
    above ORDER_INF (a positive NaN): INT32_MAX."""
    bits = values.float().contiguous().view(torch.int32).to(torch.int64)
    o = torch.where(bits >= 0, bits, -(bits & INT32_MAX))
    return torch.where(o > ORDER_INF, torch.full_like(o, INT32_MAX), o)


def _first_max(o):
    """Per row of o [R, n] the (max, first index of it): a strict '>' scan in increasing order."""
    best = o.max(dim=-1).values
    first = (o == best[:, None]).float().argmax(dim=-1)  # the first True
    return best, first


def emulate(logits, part, grid=(12, 10), max_cores=None):
    """The kernels on host: logits fp32 [rows, chips * part] (a mesh row's chips' parts side by side, chip c's part
    [c * part, (c + 1) * part)) -> int64 ids [rows]. Stage 1 per chip: each core's tiles scanned in column order
    (first maximum), its (order, col) merged into its grid row's leader in core order, the leaders' into the root in
    grid-row order (strict '>': the lower slot wins a tie); stage 2: the chips in order (strict '>'), id = chip * part +
    col."""
    rows, total = logits.shape
    chips = total // part
    gx, gy = grid
    wt = -(-part // TILE)
    n, tpc = core_split(wt, gx * gy if max_cores is None else max_cores)
    stage1 = []
    for c in range(chips):
        o = order_values(logits[:, c * part : (c + 1) * part])
        slots = []
        for core in range(n):
            lo, hi = core * tpc * TILE, min((core + 1) * tpc * TILE, part)
            best, first = _first_max(o[:, lo:hi])
            slots.append((best, first + lo))
        leaders = []  # level 1: each grid row's cores in x order
        for y in range(-(-n // gx)):
            group = slots[y * gx : (y + 1) * gx]
            vals = torch.stack([b for b, _ in group], dim=-1)
            cols = torch.stack([col for _, col in group], dim=-1)
            best, which = _first_max(vals)
            leaders.append((best, cols.gather(-1, which[:, None])[:, 0]))
        vals = torch.stack([b for b, _ in leaders], dim=-1)  # level 2: the grid rows in y order
        cols = torch.stack([col for _, col in leaders], dim=-1)
        best, which = _first_max(vals)
        stage1.append((best, cols.gather(-1, which[:, None])[:, 0]))
    vals = torch.stack([b for b, _ in stage1], dim=-1)
    cols = torch.stack([col for _, col in stage1], dim=-1)
    _, chip = _first_max(vals)
    return chip * part + cols.gather(-1, chip[:, None])[:, 0]
