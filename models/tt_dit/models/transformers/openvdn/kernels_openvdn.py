# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN device kernels for the linear branch, run through `ttnn.generic_op`. The kernel sources are in `kernels/`
and compile at first use like any ttnn kernel. In the order the branch runs them:

- `conv_kv_features`: k and v features in one launch (5x5 spatial + 5-tap temporal depthwise conv, SiLU, k's L2
  norm), left in the conv cores' L1 for the statistics.
- `frame_statistics`: per (frame, head) `A = sym(K^T diag(beta) K)` and `B = (V beta)^T K`, left in L1 for the solve.
- `frame_alpha`: the per-frame decay alpha and its logs from the frame means.
- `delta_solve`: `(I + A)^-1` by Newton-Schulz with the transition and injection products, one 128x128 matrix pair
  per core (ttnn has no Cholesky, triangular solve or inverse; `I + A` is SPD with eigenvalues in `[1, max_eig]`);
  the text state's solve and the readout's prep (`ReadoutPrep`) run on the cores it leaves free.
- `frame_scan`: the forward and reverse scans over frames, one state tile per core.
- `state_gather`: each frame's boundary states with their decay bridges.
- `readout`: `RMSNorm(q . state^T) * w * gate`, written token-major.
- `conv_spatial`, `conv_temporal_features`: the features of the text rows (no conv), in the head layout.
- `copy_rows`: a tile-row copy into a larger tensor at a device-side offset.

Precision: fp32 operands split into bf16 hi/lo parts for every matmul, accumulated in fp32 DST at HiFi4; sums and
scalings in fp32 on the SFPU; fp32 tiles enter DST unpacked (exact). bf16 where the reference rounds to bf16 (the
features, the gate, the gated readout).

Programs that run every layer are built once per shape and cached: their buffer addresses are common runtime args set
per call, so an eager call does not rebuild per-core argument lists (host dispatch time on every device).
"""

from __future__ import annotations

import collections
import math

import torch

import ttnn

from ....utils import generic_op
from . import linear_ops_openvdn as ops

KERNEL_DIR = "models/tt_dit/models/transformers/openvdn/kernels"
TILE = ttnn.TILE_SIZE
FP32_TILE_BYTES = TILE * TILE * 4
BF16_TILE_BYTES = TILE * TILE * 2


def _cores(device: ttnn.MeshDevice, count: int) -> tuple[list[ttnn.CoreCoord], ttnn.CoreRangeSet]:
    """The first `count` worker cores, row by row, and their range set."""
    grid = device.compute_with_storage_grid_size()
    assert count <= grid.x * grid.y, f"{count} work units need more than the {grid.x}x{grid.y} grid"
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]
    ranges = []
    for y in range(math.ceil(count / grid.x)):
        last = min(grid.x, count - y * grid.x) - 1
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(last, y)))
    return cores, ttnn.CoreRangeSet(ranges)


def _split_work(device: ttnn.MeshDevice, units: int) -> list[tuple[ttnn.CoreCoord, int, int]]:
    """`(core, first unit, unit count)` per core, units spread as evenly as the grid allows."""
    grid = device.compute_with_storage_grid_size()
    num_cores = min(units, grid.x * grid.y)
    cores, _ = _cores(device, num_cores)
    base, extra = divmod(units, num_cores)
    out, first = [], 0
    for i, core in enumerate(cores):
        n = base + (1 if i < extra else 0)
        out.append((core, first, n))
        first += n
    return out


def _cb(index: int, dtype: ttnn.DataType, tiles: int, cores: ttnn.CoreRangeSet) -> ttnn.CBDescriptor:
    page = FP32_TILE_BYTES if dtype == ttnn.float32 else BF16_TILE_BYTES
    return generic_op.cb_descriptor(index, tiles, cores, page_size=page, dtype=dtype)


def _compute_config(
    unpack_to_dest: list[int],
    *,
    full_sync: bool = False,
    fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4,
) -> ttnn.ComputeConfigDescriptor:
    """fp32 DST; the listed buffers unpack fp32 tiles straight to DST (exact)."""
    return generic_op.compute_config(full_sync=full_sync, math_fidelity=fidelity, unpack_to_dest_fp32=unpack_to_dest)


# Data movement on both NoCs: DRAM reads from cores spread over the grid are faster on NoC 0, writes go on NoC 1.
def _reader_config(noc_mode=None) -> ttnn.DataMovementConfigDescriptor:
    extra = {} if noc_mode is None else {"noc_mode": noc_mode}
    return ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0, **extra)


def _writer_config(noc_mode=None) -> ttnn.DataMovementConfigDescriptor:
    extra = {} if noc_mode is None else {"noc_mode": noc_mode}
    return ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1, **extra)


def _kernel(name: str, cores: ttnn.CoreRangeSet, compile_time_args: list[int], runtime_args, config, common=()):
    return generic_op.kernel_descriptor(
        f"{KERNEL_DIR}/{name}.cpp", cores, compile_time_args, list(common), config, runtime_args=runtime_args
    )


def _program(kernels, cbs, semaphores=()) -> ttnn.ProgramDescriptor:
    """A program descriptor with its hash precomputed, for the cached programs."""
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=list(semaphores), cbs=cbs)
    prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
    return prog


def _semaphores(count: int, cores: ttnn.CoreRangeSet) -> list[ttnn.SemaphoreDescriptor]:
    return [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(count)]


def _empty(device: ttnn.MeshDevice, shape: list[int], dtype: ttnn.DataType = ttnn.float32) -> ttnn.Tensor:
    return ttnn.empty(shape, dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)


def _all_cores(device: ttnn.MeshDevice) -> ttnn.CoreRangeSet:
    return generic_op.core_grid(device)[2]


def _l1_shards(device: ttnn.MeshDevice, words: int) -> ttnn.Tensor:
    """`words` uint32 words of L1 on every grid core, at the same address on each (height-sharded `[cores, words]`):
    a kernel's output left in its cores' L1 for the next kernel, which reads it over the NoC."""
    grid = device.compute_with_storage_grid_size()
    spec = ttnn.ShardSpec(_all_cores(device), [1, words], ttnn.ShardOrientation.ROW_MAJOR)
    config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([grid.x * grid.y, words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, config
    )


def _noc_xy(device: ttnn.MeshDevice, core: ttnn.CoreCoord) -> ttnn.CoreCoord:
    return device.worker_core_from_logical_core(core)


def _mesh_positions(device: ttnn.MeshDevice, axis: int | None):
    """`(position, MeshCoordinateRange)` per position along `axis` (the whole mesh as position 0 without one)."""
    shape = list(device.shape)
    if axis is None:
        yield 0, ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(shape[0] - 1, shape[1] - 1))
        return
    for p in range(shape[axis]):
        lo, hi = [0, 0], [shape[0] - 1, shape[1] - 1]
        lo[axis] = hi[axis] = p
        yield p, ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*lo), ttnn.MeshCoordinate(*hi))


#: Cached programs by kernel and shape; each entry holds its device so the device's id is not reused.
_programs: dict[tuple, tuple] = {}


def _cached(key: tuple, device: ttnn.MeshDevice, build):
    """The program for `key` (`build()` the first time)."""
    key = (id(device),) + key
    if key not in _programs:
        _programs[key] = (device, build())
    return _programs[key][1]


# ---------------------------------------------------------------------------------------------- k / v features


def conv_kv_pages(sp: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
    """`conv_kv_features`' weight pages from the depthwise taps: sp `[C, 1, 5, 5]`, tm `[C, 1, 5]` -> `[1, 1, 32, C]`
    (bf16 on device), one 32 x 32 tile per 32-channel group g.

    A page is what unpacker 1 writes to SrcB rows 0..63 (face f -> rows 16 f ..): row q < 32 holds the group's
    channels 0-15 of tap q, row 32 + q channels 16-31, with tap q = 5 i + j (spatial offset (i - 2, j - 2)) for
    q < 25 and 25 + dt (temporal offset dt - 2) for q < 30. As tile element [r, 32 g + col]: SrcB row
    16 (2 (r // 16) + col // 16) + r % 16, so tap 16 (col // 16) + r % 16 and channel 32 g + 16 (r // 16) + col % 16."""
    channels = sp.shape[0]
    taps = torch.zeros(32, channels, dtype=torch.float32)
    taps[:25] = sp.reshape(channels, 25).T.float()
    taps[25:30] = tm.reshape(channels, 5).T.float()
    r = torch.arange(32).view(32, 1)
    col = torch.arange(32).view(1, 32)
    q = 16 * (col // 16) + r % 16  # [32, 32]
    ch_in_group = 16 * (r // 16) + col % 16
    groups = channels // TILE
    ch = (torch.arange(groups).view(groups, 1, 1) * TILE + ch_in_group.unsqueeze(0)).reshape(groups, -1)
    page = taps[q.reshape(-1).repeat(groups, 1), ch].reshape(groups, 32, 32)
    return page.permute(1, 0, 2).reshape(1, 1, 32, channels)


def conv_kv_fits(frame_size: tuple[int, int]) -> bool:
    """`conv_kv_features` handles the frame: the 5x5 stencil (2 gw + 2 tokens) within its 3-tile-row halo, and at most
    12 wrapped tokens a tile row (2 per image row start in 32 tokens, the compute kernel's MAX_WRAP)."""
    gw = frame_size[1]
    return 2 * gw + 2 <= 96 and 2 * (TILE // gw + 1) <= 12


class ConvKVLayout(
    collections.namedtuple("ConvKVLayout", "cores noc k_units per_stream base extra max_rows tiles_per_frame")
):
    """conv_kv_features' work split: `cores` the conv cores in order, `noc` their NoC coordinates: the k cores first,
    one per (head, tile row) with the head's 4 groups (`k_units`), then the v (head, group) streams, each of
    `per_stream` cores, the first `extra` with `base + 1` tile rows, the rest `base` (at most `max_rows`).
    `tiles_per_frame`: the most feature tiles a core makes per frame."""

    def reader_args(self, rt: int) -> list[int]:
        """The layout as `frame_stats_l1_reader.cpp` takes it (after the three addresses)."""
        return [rt, self.k_units, self.per_stream, self.base, self.extra] + [c.x | (c.y << 16) for c in self.noc]


class ConvKVL1(collections.namedtuple("ConvKVL1", "buffer layout frames heads rows")):
    """k / v features left in the conv cores' L1 (`conv_kv_features(..., l1=True)`): `buffer` the per-core shards
    (core i's tile t at its shard + 2048 t, see kernels/conv_kv_writer.cpp), for `frame_statistics`. Deallocate
    `buffer` once the statistics ran."""


def _conv_kv_layout(device, heads: int, rt: int) -> ConvKVLayout:
    grid = device.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    k_units = heads * rt
    streams = heads * 4
    # At most one core per tile row of a stream (small frames have few rows).
    per_stream = min(rt, (n_cores - k_units) // streams)
    assert per_stream >= 1 and math.ceil(rt / per_stream) <= 5, f"{n_cores} cores are too few for {heads} heads"
    # Cores in snake order (rows alternately left to right and right to left), so a stream's consecutive cores, which
    # exchange halos, are next to each other on the NoC, also across grid rows.
    n_used = k_units + streams * per_stream
    cores = [ttnn.CoreCoord(x if y % 2 == 0 else grid.x - 1 - x, y) for y in range(grid.y) for x in range(grid.x)]
    cores = cores[:n_used]
    noc = [_noc_xy(device, core) for core in cores]
    base, extra = divmod(rt, per_stream)
    max_rows = base + (1 if extra else 0)
    return ConvKVLayout(cores, noc, k_units, per_stream, base, extra, max_rows, max(4, max_rows))


def conv_kv_features(
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    k_pages: ttnn.Tensor,
    v_pages: ttnn.Tensor,
    *,
    frames: int,
    frame_size: tuple[int, int],
    row0: int,
    frame_stride: int,
    l1: bool = False,
) -> tuple[ttnn.Tensor, ttnn.Tensor] | ConvKVL1:
    """k and v features in one launch: depthwise 5x5 spatial conv per frame (bf16 result), 5-tap temporal conv over
    the frames (both zero padded), SiLU, and for k the L2 norm over each head's 128 channels; bf16 out.

    k, v: `[1, 1, R, H 128]` bf16 tiled, frame f's S = gh gw tokens at rows `row0 + f frame_stride ..` (row0 and the
    stride multiples of 32, stride >= S). k_pages, v_pages: `conv_kv_pages` on device, `[1, 1, 32, H 128]` bf16.
    Returns `[frames, H, S, 128]` bf16 each, pad rows zero. With `l1`, the features stay in the L1 of the cores that
    computed them (`ConvKVL1`, for `frame_statistics`): no DRAM writes, and the statistics read them over the NoC.

    k cores: one per (head, tile row), the head's 4 channel groups (the L2 norm stays in the core). v cores: the
    rest, split over the (head, group) streams, each a run of consecutive tile rows of one group. See
    kernels/conv_kv_compute.cpp."""
    device = k.device()
    gh, gw = frame_size
    S = gh * gw
    channels = k.shape[-1]
    heads, rt = channels // 128, math.ceil(S / TILE)
    assert row0 % TILE == 0 and frame_stride % TILE == 0 and frame_stride >= S
    assert row0 + (frames - 1) * frame_stride + S <= k.shape[-2] and list(v.shape) == list(k.shape)
    assert k.dtype == v.dtype == k_pages.dtype == v_pages.dtype == ttnn.bfloat16
    assert list(k_pages.shape) == [1, 1, TILE, channels] and conv_kv_fits(frame_size), f"frame {frame_size}"
    layout = _conv_kv_layout(device, heads, rt)
    if l1:
        k_out = v_out = _l1_shards(device, frames * layout.tiles_per_frame * BF16_TILE_BYTES // 4)
    else:
        k_out, v_out = (_empty(device, [frames, heads, S, 128], ttnn.bfloat16) for _ in range(2))

    key = ("conv_kv", tuple(k.shape), frames, frame_size, row0, frame_stride, l1)
    tensors = (k, v, k_pages, v_pages, k_out, v_out)
    prog = _cached(key, device, lambda: _conv_kv_program(tensors, frames, frame_size, row0, frame_stride, layout, l1))
    for t, (x, pages, out_t) in enumerate(((k, k_pages, k_out), (v, v_pages, v_out))):
        prog.kernels[3 * t].common_runtime_args = [x.buffer_address(), pages.buffer_address()]
        prog.kernels[3 * t + 1].common_runtime_args = [out_t.buffer_address()]
    ttnn.generic_op([k, v, k_pages, v_pages, k_out] + ([] if l1 else [v_out]), prog)
    if l1:
        return ConvKVL1(k_out, layout, frames, heads, S)
    return k_out, v_out


def _conv_kv_program(tensors, frames, frame_size, row0, frame_stride, layout, l1) -> ttnn.ProgramDescriptor:
    """The conv_kv_features program (runtime args without the buffer addresses, see `conv_kv_features`)."""
    k, v, k_pages, v_pages, k_out, v_out = tensors
    gh, gw = frame_size
    S = gh * gw
    channels = k.shape[-1]
    heads, rt = channels // 128, math.ceil(S / TILE)
    cores, noc, k_units = layout.cores, layout.noc, layout.k_units
    per_stream, base, extra, max_rows = layout.per_stream, layout.base, layout.extra, layout.max_rows
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    # (core index, head, first group, first row, rows) per core, by stream in core order.
    k_work = [(h * rt + c, h, 0, c, 1) for h in range(heads) for c in range(rt)]
    v_work = []
    for s in range(heads * 4):
        first = 0
        for j in range(per_stream):
            n = base + (1 if j < extra else 0)
            v_work.append((k_units + s * per_stream + j, s // 4, s % 4, first, n))
            first += n
    # Planes CB in 1 KB units (a tile row of a half plane): planes (3 slots x NG groups x 2 halves x PU = maxr + 6
    # window rows), then the ring (7 frames x MAXR x NG tiles of 2 KB), sized for the larger of the two kinds of core,
    # then one zero unit.
    plane_tiles = max(3 * ng * (maxr + 6) + 7 * maxr * ng for ng, maxr in ((4, 1), (1, max_rows)))
    zero_unit = 2 * plane_tiles
    # The readers' halo pushes use both NoCs (dynamic NoC mode).
    noc_mode = ttnn.NOC_MODE.DM_DYNAMIC_NOC
    kernels = []
    for is_k, work, x, pages, out in ((True, k_work, k, k_pages, k_out), (False, v_work, v, v_pages, v_out)):
        ng = 4 if is_k else 1
        maxr = 1 if is_k else max_rows
        pu = maxr + 6  # 1 KB units per half plane: its window rows
        kernel_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[i], cores[i]) for i, *_ in work])
        reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for idx, (i, h, g0, a, n) in enumerate(work):
            core = cores[i]
            # Neighbours: the stream's cores whose rows meet the window [a - 3, a + n + 3).
            nbs = []
            for d in (-3, -2, -1, 1, 2, 3):
                if 0 <= idx + d < len(work):
                    j, hj, gj, aj, nj = work[idx + d]
                    if (hj, gj) == (h, g0) and aj < a + n + 3 and aj + nj > a - 3:
                        nbs.append((d, j, aj, nj))
            args = [h, g0, a, n, row0 // TILE, frame_stride // TILE, len(nbs)]
            for d, j, aj, nj in nbs:
                args += [d & 0xFFFFFFFF, noc[j].x, noc[j].y, aj, nj]
            reader_rt[core.x][core.y] = args
            writer_rt[core.x][core.y] = [h, g0, a, n]
            compute_rt[core.x][core.y] = [a, n]
        kernels += [
            _kernel(
                "conv_kv_reader",
                kernel_set,
                [frames, channels // TILE, S, ng, pu, zero_unit] + generic_op.accessor_args(x, pages),
                reader_rt,
                _reader_config(noc_mode),
            ),
            _kernel(
                "conv_kv_writer",
                kernel_set,
                [frames, heads, rt, S, ng, int(l1)] + generic_op.accessor_args(x if l1 else out),
                writer_rt,
                _writer_config(noc_mode),
            ),
            _kernel(
                "conv_kv_compute",
                kernel_set,
                [frames, gw, S, int(is_k), ng, pu, maxr, zero_unit],
                compute_rt,
                _compute_config([], full_sync=True),
            ),
        ]
    cbs = [
        _cb(1, ttnn.bfloat16, plane_tiles + 1, core_set),  # planes, ring, zero unit
        _cb(2, ttnn.bfloat16, 4, core_set),  # weight pages
        generic_op.cb_descriptor(3, 3, core_set, page_size=16),  # frame slots (sync only)
        generic_op.cb_descriptor(4, 7, core_set, page_size=16),  # ring frames (sync only)
        _cb(16, ttnn.bfloat16, 8, core_set),  # out
    ]
    # READY (0..5) and FREE (6..11) per neighbour offset, see kernels/conv_kv_reader.cpp.
    return _program(kernels, cbs, _semaphores(12, core_set))


# ---------------------------------------------------------------------------------------------- frame statistics

STATS_CHUNK = 4  # row tiles per chunk (the unit dealt to cores); the reader keeps two chunks of key ahead


class StatsL1(collections.namedtuple("StatsL1", "buffer table shape")):
    """A and B of `frame_statistics(..., l1_out=True)` in the L1 of the cores that finished each unit: unit u's 32
    fp32 tiles (A row-major, then B) at `buffer`'s shard + 4096 (32 slot + t) on core `table[u]` = x | y << 8 | slot <<
    16 (NoC coordinates). `shape` the statistics' `[F, H, 128, 128]`. Deallocate `buffer` once the solve ran."""


def frame_statistics(
    key: ttnn.Tensor | ConvKVL1,
    value: ttnn.Tensor | None,
    beta: ttnn.Tensor,
    *,
    row0: int,
    frame_stride: int,
    head_split: tuple[int, int] | None = None,
    l1_out: bool = False,
) -> tuple[ttnn.Tensor, ttnn.Tensor] | StatsL1:
    """Per (frame, head) `A = sym(K^T diag(beta) K)` and `B = (V beta)^T K`, fp32 (the reference's
    `frame_statistics`).

    key, value: `[F, H, S, 128]` bf16 tiled, or key a `ConvKVL1` (`conv_kv_features(..., l1=True)`) and value None.
    beta: the token rows `[1, 1, R, heads]` bf16 tiled as the branch's `RowInputs` hold them: frame f's S tokens at
    rows `row0 + f frame_stride ..` (multiples of 32), head h of key at column h; columns past the last head give zero
    statistics (padded heads). `head_split = (axis, h)`: on a mesh, the devices at position p along `axis` take
    columns from `p h` (one program per position). Rows past S are ignored. Returns `[F, H, 128, 128]` fp32 twice, or
    with `l1_out` a `StatsL1` (A and B left in the L1 of the cores that finish each unit, for `delta_solve`: in DRAM
    the writes would be the kernel's tail, all units finishing together).

    Work: the units' rows in chunks of `STATS_CHUNK` row tiles, dealt to the cores in order (`_frame_stats_plan`).
    From DRAM (read-bound) whole units per core; from the conv cores' L1 all cores, a unit's rows then split over up
    to three cores with a reduction."""
    from_l1 = isinstance(key, ConvKVL1)
    if from_l1:
        layout = key.layout
        frames, heads, rows = key.frames, key.heads, key.rows
        key = value = key.buffer
    else:
        frames, heads, rows, d = key.shape
        assert d == 128 and list(value.shape) == list(key.shape), f"frame_statistics: key {key.shape}, {value.shape}"
        assert key.dtype == value.dtype == ttnn.bfloat16
    assert beta.dtype == ttnn.bfloat16 and list(beta.shape)[:2] == [1, 1]
    assert row0 % TILE == 0 and frame_stride % TILE == 0 and frame_stride >= rows
    assert row0 + (frames - 1) * frame_stride + rows <= beta.shape[-2], f"frame_statistics: beta {beta.shape} too short"
    device = key.device()
    rt = math.ceil(rows / TILE)
    # Buffers hold two chunks; each unit must fill them in whole chunks so its tiles never wrap.
    chunk = max(c for c in range(1, min(STATS_CHUNK, rt) + 1) if rt % c == 0)
    # (row_tile0, stride_tiles, beta column tiles, units per frame, beta's heads)
    beta_layout = (row0 // TILE, frame_stride // TILE, math.ceil(beta.shape[-1] / TILE), heads, beta.shape[-1])
    plan_key = (frames * heads, rt // chunk, from_l1)
    if l1_out:
        table, slots = _cached(("stats_table",) + plan_key, device, lambda: _stats_owner_table(device, *plan_key))
        a = b = _l1_shards(device, slots * 2 * 16 * FP32_TILE_BYTES // 4)
    else:
        a, b = _empty(device, [frames, heads, 128, 128]), _empty(device, [frames, heads, 128, 128])

    cache_key = (
        "frame_stats",
        (frames, heads, rows),
        tuple(beta.shape),
        beta_layout,
        head_split,
        chunk,
        from_l1,
        l1_out,
    )
    mesh = _cached(
        cache_key,
        device,
        lambda: _frame_stats_mesh_program(
            key, value, beta, a, b, rt, rows, beta_layout, head_split, chunk, (frames, heads), from_l1, l1_out
        ),
    )
    addresses = [key.buffer_address(), value.buffer_address(), beta.buffer_address()]
    for _, prog in mesh:
        constants = layout.reader_args(rt) if from_l1 else list(prog.kernels[0].common_runtime_args)[3:]
        prog.kernels[0].common_runtime_args = addresses + constants
        prog.kernels[1].common_runtime_args = [a.buffer_address(), b.buffer_address()]
    io = [key, beta, a] if from_l1 else [key, value, beta, a]
    io += [] if l1_out else [b]
    ttnn.generic_op(io, mesh)
    if l1_out:
        return StatsL1(a, table, [frames, heads, 128, 128])
    return a, b


def _stats_owner_table(device, units: int, chunks_per_unit: int, spread: bool) -> tuple[list[int], int]:
    """Per unit, the core of the plan that finishes it and its slot there (the core's finishing segments in order), as
    `StatsL1.table` entries; and the most slots a core needs."""
    table = [0] * units
    slots = 1
    for core, segments in _frame_stats_plan(device, units, chunks_per_unit, spread):
        xy = _noc_xy(device, core)
        slot = 0
        for unit, _, _, finisher, _, _ in segments:
            if finisher is None:
                table[unit] = xy.x | (xy.y << 8) | (slot << 16)
                slot += 1
        slots = max(slots, slot)
    return table, slots


def _frame_stats_mesh_program(
    key, value, beta, a, b, rt, rows, beta_layout, head_split, chunk, shape, from_l1, l1_out
) -> ttnn.MeshProgramDescriptor:
    """One program per head-split position (the whole mesh without `head_split`); `shape` (frames, heads)."""
    device = key.device()
    frames, heads = shape
    plan = _frame_stats_plan(device, frames * heads, rt // chunk, spread=from_l1)
    _, cores = _cores(device, len(plan))
    row_tile0, stride_tiles, width, units_per_frame, beta_heads = beta_layout
    noc_xy = [_noc_xy(device, core) for core, _ in plan]
    batch = 1  # the reader's row tiles per barrier

    # Uniform: core i takes all of unit i and finishes it (whole units, no more units than cores), so the kernels find
    # their unit from their grid index and need no per-core args. The L1 reader keeps its per-core args.
    unit_chunks = rt // chunk
    uniform = not from_l1 and all(segs == [(i, 0, unit_chunks, None, 0, 0)] for i, (_, segs) in enumerate(plan))
    grid_x = device.compute_with_storage_grid_size().x

    def program(first_head: int) -> ttnn.ProgramDescriptor:
        geometry = [rows, rt, row_tile0, stride_tiles, width, units_per_frame, first_head, beta_heads, batch]
        reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        if not uniform:
            for core, segments in plan:
                reader = (geometry if from_l1 else []) + [len(segments)]
                writer, compute = [len(segments)], [len(segments)]
                for unit, c0, nc, finisher, slot, partials in segments:
                    finish = int(finisher is None)
                    reader += [unit, c0 * chunk, nc * chunk, finish, partials]
                    xy = (0, 0) if finish else (noc_xy[finisher].x, noc_xy[finisher].y)
                    writer += [unit, finish, *xy, slot]
                    compute += [nc, finish, partials]
                reader_rt[core.x][core.y] = reader
                writer_rt[core.x][core.y] = writer
                compute_rt[core.x][core.y] = compute
        place = [int(uniform), grid_x]
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            # key, value, beta^T: two chunks (the matmuls index a chunk's tiles from the front, so a chunk must not wrap)
            _cb(0, bf16, 2 * chunk * 4, cores),
            _cb(1, bf16, 2 * chunk * 4, cores),
            _cb(2, bf16, 2 * chunk, cores),
            _cb(3, bf16, 1, cores),  # zeros
            _cb(4, bf16, 2, cores),  # reader scratch (beta faces of 4 row tiles)
            _cb(8, bf16, chunk * 4, cores),  # (beta key)^T hi
            _cb(9, bf16, chunk * 4, cores),  # (beta key)^T lo
            _cb(10, bf16, chunk * 4, cores),  # (value beta)^T
            _cb(16, f32, 32, cores),  # out: a whole unit, so the compute never waits on the writes
            _cb(24, f32, 26, cores),  # accumulators of a unit this core finishes
            _cb(25, f32, 26, cores),  # partial sums sent to the finishing core
            _cb(26, f32, 26, cores),  # partial sums received, two senders at most
            _cb(27, f32, 26, cores),
        ]
        # With l1_out the writer does not use its accessors: an fp32 DRAM tensor's, for the argument layout.
        out_args = generic_op.accessor_args(*([_empty(device, [1, 1, TILE, TILE])] * 2 if l1_out else [a, b]))
        if from_l1:
            reader = _kernel(
                "frame_stats_l1_reader", cores, generic_op.accessor_args(beta), reader_rt, _reader_config()
            )
        else:
            reader = _kernel(
                "frame_stats_reader",
                cores,
                place + generic_op.accessor_args(key, value, beta),
                reader_rt,
                _reader_config(),
                common=[0, 0, 0] + geometry,  # the addresses (first three) are set per call
            )
        kernels = [
            reader,
            _kernel("frame_stats_writer", cores, place + [int(l1_out)] + out_args, writer_rt, _writer_config()),
            _kernel(
                "frame_stats_compute",
                cores,
                [chunk, int(uniform), unit_chunks],
                compute_rt,
                _compute_config([24, 26, 27]),
            ),
        ]
        return _program(kernels, cbs, _semaphores(2, cores))

    mesh = ttnn.MeshProgramDescriptor()
    axis, per_position = head_split if head_split is not None else (None, 0)
    for p, where in _mesh_positions(device, axis):
        mesh[where] = program(p * per_position)
    return mesh


def _frame_stats_plan(device: ttnn.MeshDevice, units: int, chunks_per_unit: int, spread: bool) -> list[tuple]:
    """Deals the units' chunks (row-tile runs) evenly to the cores, in order. Per core `(core, segments)`, each segment
    `(unit, first chunk, chunks, finisher, slot, partials)`: `finisher` None when this core holds the unit's last
    chunk and writes A and B (`partials`: how many other cores send it partial sums), else the index into the plan of
    the core that does, which receives this core's sums in inbox `slot`. A core's sending segment (it can only be its
    last run) is moved first, so its sums are on their way early. Without `spread`, whole units per core where there
    are enough of them."""
    grid = device.compute_with_storage_grid_size()
    total = units * chunks_per_unit
    # At least (C - 1) / 2 chunks a core, so a unit of C chunks spans three cores at most (two inboxes).
    least = max(1, math.ceil((chunks_per_unit - 1) / 2))
    count = max(1, min(total // least, grid.x * grid.y))
    if not spread:
        count = min(count, max(units, 1))
    cores, _ = _cores(device, count)
    base, extra = divmod(total, count)
    ranges, start = [], 0
    for i in range(count):
        n = base + (1 if i < extra else 0)
        ranges.append((start, start + n))
        start += n
    owner = {}  # unit -> index of the core holding its last chunk
    for i, (lo, hi) in enumerate(ranges):
        for unit in range(lo // chunks_per_unit, (hi - 1) // chunks_per_unit + 1):
            if (unit + 1) * chunks_per_unit <= hi:
                owner[unit] = i
    received = collections.Counter()
    plan = []
    for i, (lo, hi) in enumerate(ranges):
        segments = []
        for unit in range(lo // chunks_per_unit, (hi - 1) // chunks_per_unit + 1):
            c0 = max(lo, unit * chunks_per_unit)
            c1 = min(hi, (unit + 1) * chunks_per_unit)
            if owner[unit] == i:
                segments.append([unit, c0 - unit * chunks_per_unit, c1 - c0, None, 0, 0])
            else:
                slot = received[unit]
                received[unit] += 1
                assert slot < 2, "frame_statistics: a unit spread over more than three cores"
                segments.append([unit, c0 - unit * chunks_per_unit, c1 - c0, owner[unit], slot, 0])
        segments.sort(key=lambda s: s[3] is None)  # the sending segment first
        plan.append((cores[i], segments))
    for _, segments in plan:
        for s in segments:
            if s[3] is None:
                s[5] = received[s[0]]
    return [(core, [tuple(s) for s in segments]) for core, segments in plan]


# ---------------------------------------------------------------------------------------------- alpha, state gather

ALPHA_COLUMNS = 8  # the column cores: this device's 256 channels (2 heads) in 32-wide tiles


def frame_alpha(
    mean: ttnn.Tensor,
    down: ttnn.Tensor,
    up: ttnn.Tensor,
    dt_bias: ttnn.Tensor,
    scale: ttnn.Tensor,
    *,
    first: int,
    frames: int,
    heads: int,
    axis: int | None = None,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """`FrameKDAAlpha` for frames `first .. first + frames - 1` of the per-frame means `[1, 1, Fm, hidden]` fp32
    (Fm <= 64): `exp(-scale softplus(up(down(mean)) + dt_bias))`, fp32-grade. down `[hidden, 128]`, up `[128, C]`
    bf16; dt_bias, scale `[1, 1, 1, C]` fp32. With `axis`, the devices at position p along it take channels
    `p heads 128 ..` (the branch's head split); channels past C (padded heads) get zero weights.

    Returns `(alpha, la_parts)`: alpha `[frames, heads, 1, 128]` fp32 (row 0 of each tile, as the delta solve reads
    it; the other rows are not written) and `log(max(alpha, 1e-12))` as three bf16 parts `[1, 3, 64, heads 128]`,
    rows = mean rows, for `state_gather`."""
    device = mean.device()
    rows, hidden = mean.shape[-2], mean.shape[-1]
    channels = up.shape[-1]
    assert heads * 128 == ALPHA_COLUMNS * TILE and rows <= 2 * TILE and first + frames <= rows
    assert list(down.shape) == [hidden, 128] and up.shape[-2] == 128 and hidden % TILE == 0
    assert mean.dtype == dt_bias.dtype == scale.dtype == ttnn.float32
    kt = hidden // TILE
    senders = max(g for g in range(1, 25) if kt % g == 0)
    kg = kt // senders
    alpha = _empty(device, [frames, heads, 1, 128])
    la = _empty(device, [1, 3, 2 * TILE, heads * 128], ttnn.bfloat16)

    def build() -> ttnn.MeshProgramDescriptor:
        cores, core_set = _cores(device, senders + ALPHA_COLUMNS)
        xy = []
        for core in cores[senders:]:
            w = _noc_xy(device, core)
            xy += [w.x, w.y]
        mesh = ttnn.MeshProgramDescriptor()
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        grid_x = device.compute_with_storage_grid_size().x
        # No per-core args: the kernels take their role from their grid index (`_cores` lays the cores out
        # row-major); the addresses (the first five common args, two for the writer) are set per call.
        for p, where in _mesh_positions(device, axis):
            cbs = [
                _cb(0, f32, 2 * kg, core_set),  # mean
                _cb(1, bf16, 4 * kg, core_set),  # down
                _cb(3, bf16, 1, core_set),  # zeros
                _cb(4, bf16, 4, core_set),  # up
                _cb(5, f32, 1, core_set),  # dt_bias rows
                _cb(6, f32, 1, core_set),  # scale rows
                _cb(8, bf16, max(2 * kg, ALPHA_COLUMNS), core_set),  # split hi
                _cb(9, bf16, max(2 * kg, ALPHA_COLUMNS), core_set),  # split lo
                _cb(10, bf16, 2, core_set),  # la parts
                _cb(11, bf16, 2, core_set),
                _cb(12, bf16, 2, core_set),
                _cb(16, f32, ALPHA_COLUMNS, core_set),  # partial sums of delta1 (sender)
                _cb(17, f32, 1, core_set),  # delta1 tile j
                _cb(18, f32, 2, core_set),  # la
                _cb(19, f32, 2, core_set),  # alpha
                _cb(24, f32, senders, core_set),  # inbox: the senders' partial sums
                _cb(25, f32, ALPHA_COLUMNS, core_set),  # inbox: delta1
            ]
            kernels = [
                _kernel(
                    "frame_alpha_reader",
                    core_set,
                    [senders, kg, kt, grid_x] + generic_op.accessor_args(mean, down, up, dt_bias, scale),
                    ttnn.RuntimeArgs(),
                    _reader_config(),
                    common=[0] * 5 + [math.ceil(rows / TILE), p * ALPHA_COLUMNS, math.ceil(channels / TILE)],
                ),
                _kernel(
                    "frame_alpha_writer",
                    core_set,
                    [senders, grid_x] + generic_op.accessor_args(alpha, la),
                    ttnn.RuntimeArgs(),
                    _writer_config(),
                    common=[0] * 2 + xy + [frames, first, heads],
                ),
                _kernel(
                    "frame_alpha_compute",
                    core_set,
                    [kg, senders, grid_x],
                    ttnn.RuntimeArgs(),
                    _compute_config([0, 5, 6, 17, 18, 24, 25], fidelity=ttnn.MathFidelity.HiFi3),
                ),
            ]
            mesh[where] = _program(kernels, cbs, _semaphores(2, core_set))
        return mesh

    mesh = _cached(("frame_alpha", tuple(mean.shape), tuple(up.shape), first, frames, heads, axis), device, build)
    reader_addresses = [t.buffer_address() for t in (mean, down, up, dt_bias, scale)]
    writer_addresses = [alpha.buffer_address(), la.buffer_address()]
    for _, prog in mesh:
        prog.kernels[0].common_runtime_args = reader_addresses + list(prog.kernels[0].common_runtime_args)[5:]
        prog.kernels[1].common_runtime_args = writer_addresses + list(prog.kernels[1].common_runtime_args)[2:]
    ttnn.generic_op([mean, down, up, dt_bias, scale, alpha, la], mesh)
    return alpha, la


def _bridge_selectors(device: ttnn.MeshDevice, bounds, frames: int, first: int) -> ttnn.Tensor:
    """`[frames 4, 1, 32, 32]` bf16, tile (t, side, r): every row the 0/1 indicator over mean rows 32 r .. of the
    frames u (mean row u + first) in t's bridge range (`ops.bridge_matrices`; side 0 before, 1 after)."""

    def make():
        before, after = ops.bridge_matrices(bounds, frames)
        sel = torch.zeros(frames, 2, 2 * TILE)
        sel[:, 0, first : first + frames] = before
        sel[:, 1, first : first + frames] = after
        sel = sel.reshape(frames, 2, 2, 1, TILE).expand(frames, 2, 2, TILE, TILE)
        return sel.reshape(frames * 4, 1, TILE, TILE).contiguous()

    return ops.constant(device, ("bridge_sel", tuple(bounds), frames, first), make, ttnn.bfloat16)


def state_gather(
    prefix: ttnn.Tensor,
    suffix: ttnn.Tensor,
    la_parts: ttnn.Tensor,
    bounds,
    *,
    first: int,
    text_state: ttnn.Tensor | None = None,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """The reference's `gather_linear_state` (bridge "alpha"): per query frame t and head, the prefix state just
    before t's window and the suffix state just after it (or the text state / zeros outside), each scaled along the
    key channels by its bridge `exp(sum of la over the bridge frames)`. prefix, suffix: `[F, h, 128, 128]` fp32;
    la_parts from `frame_alpha` (mean row u + first is frame u). Returns the state `[F, h, 128, 128]` as its bf16 hi
    and lo parts (hi = bf16(x), lo = bf16(x - hi)), as `readout` takes it."""
    device = prefix.device()
    frames, heads = prefix.shape[0], prefix.shape[1]
    units = frames * heads
    grid = device.compute_with_storage_grid_size()
    assert units <= grid.x * grid.y and list(suffix.shape) == list(prefix.shape)
    sel = _bridge_selectors(device, bounds, frames, first)
    text = text_state if text_state is not None else prefix
    hi, lo = (_empty(device, [frames, heads, 128, 128], ttnn.bfloat16) for _ in range(2))

    def build() -> ttnn.ProgramDescriptor:
        idx = ops.gather_indices(bounds, frames)
        outside = 1 if text_state is not None else 2
        cores, core_set = _cores(device, units)
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for u, core in enumerate(cores):
            t, h = divmod(u, heads)
            before = (0, idx["before_idx"][t]) if idx["has_before"][t] else (outside, 0)
            after = (0, idx["after_idx"][t]) if idx["has_after"][t] else (outside, 0)
            reader_rt[core.x][core.y] = [t, h, heads, *before, *after]
            writer_rt[core.x][core.y] = [u]
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            _cb(0, bf16, 4, core_set),  # bridge selectors
            _cb(1, bf16, 24, core_set),  # la parts
            _cb(2, f32, 4, core_set),  # state tiles, before and after
            _cb(3, f32, 8, core_set),  # bridges
            _cb(16, bf16, 4, core_set),  # out hi
            _cb(17, bf16, 4, core_set),  # out lo
        ]
        kernels = [
            _kernel(
                "state_gather_reader",
                core_set,
                generic_op.accessor_args(sel, la_parts, prefix, suffix, text),
                reader_rt,
                _reader_config(),
            ),
            _kernel("state_gather_writer", core_set, generic_op.accessor_args(hi, lo), writer_rt, _writer_config()),
            _kernel("state_gather_compute", core_set, [], ttnn.RuntimeArgs(), _compute_config([2, 3])),
        ]
        return _program(kernels, cbs)

    prog = _cached(("state_gather", tuple(prefix.shape), tuple(bounds), first, text_state is not None), device, build)
    prog.kernels[0].common_runtime_args = [t.buffer_address() for t in (sel, la_parts, prefix, suffix, text)]
    prog.kernels[1].common_runtime_args = [hi.buffer_address(), lo.buffer_address()]
    io = [sel, la_parts, prefix, suffix] + ([text_state] if text_state is not None else []) + [hi, lo]
    ttnn.generic_op(io, prog)
    return hi, lo


# ---------------------------------------------------------------------------------------------- delta-rule solve


def solve_start(max_eig: float) -> tuple[float, int]:
    """Newton-Schulz start `X0 = c I` and iteration count for SPD matrices with eigenvalues in `[1, max_eig]`.
    `c` is `2 / (1 + max_eig)` rounded down to bf16 (so `X0` splits exactly and `c lambda < 2` still holds). The
    residual `1 - c lambda` squares every iteration, so the count reaches 1e-7 from the worst start `1 - c`, plus 3
    to settle at the rounding floor."""
    c = torch.tensor(2.0 / (1.0 + max_eig), dtype=torch.float32)
    c = (c.view(torch.int32) & ~0xFFFF).view(torch.float32).item()
    r0, tol, extra = 1.0 - c, 1e-7, 3
    return c, max(1, math.ceil(math.log2(math.log(tol) / math.log(r0)))) + extra


def _solve_constants(device: ttnn.MeshDevice, c: float) -> ttnn.Tensor:
    def make():
        eye = torch.eye(TILE)
        return torch.stack([eye, torch.zeros(TILE, TILE), c * eye]).reshape(1, 3, TILE, TILE)

    return ops.constant(device, ("solve_constants", c), make, ttnn.float32)


def delta_solve(
    a: ttnn.Tensor | StatsL1,
    b: ttnn.Tensor | None,
    alpha: ttnn.Tensor,
    *,
    max_eig: float,
    extra: tuple[ttnn.Tensor, ttnn.Tensor, float] | None = None,
    companion: ReadoutPrep | None = None,
) -> tuple:
    """`VdnDelta.factor_apply`: `inv = (I + a)^-1`, returns `((hi, lo), b inv)` with `(hi, lo)` the bf16 parts of the
    transition `Diag(alpha) inv` (the split `frame_scan`'s matmuls take).

    a, b: `[..., 128, 128]` fp32 tiled, interleaved, or a the `StatsL1` of `frame_statistics(..., l1_out=True)` and
    b None. alpha: `[..., 1, 128]` fp32 tiled (row 0 of each tile, `frame_alpha`). Eigenvalues of `I + a` must lie in
    `[1, max_eig]`. Each core stops one iteration after its residual `E = I - M X` reaches Frobenius norm <= 2^-6
    (then `|E|_2 <= 2^-24`), checking from half the count on; the count for the worst start is the upper bound.

    `extra = (a2, b2, max_eig2)`: a second set without alpha (the text state's), solved on cores of their own in the
    same launch (each with its own start `c`, all with the larger iteration count, run in full); `b2 inv2` is
    returned third. `companion` (`ReadoutPrep`): launched in the same program on the cores the solve leaves free, or
    alone just before when there are none."""
    stats_l1 = a if isinstance(a, StatsL1) else None
    if stats_l1 is not None:
        assert b is None
        a = b = stats_l1.buffer
        shape = list(stats_l1.shape)
    else:
        shape = list(a.shape)
        assert shape[-2:] == [128, 128] and list(b.shape) == shape, f"delta_solve: a {shape}, b {list(b.shape)}"
        assert a.dtype == b.dtype == ttnn.float32
    device = a.device()
    units = math.prod(shape[:-2])
    assert list(alpha.shape) == shape[:-2] + [1, 128] and alpha.dtype == ttnn.float32

    c, iterations = solve_start(max_eig)
    constants = _solve_constants(device, c)
    injection = _empty(device, shape)
    transition = (_empty(device, shape, ttnn.bfloat16), _empty(device, shape, ttnn.bfloat16))

    grid = device.compute_with_storage_grid_size()
    main_cores = min(units, grid.x * grid.y)
    units2, shape2 = 0, None
    a2, b2, constants2, injection2 = a, b, constants, injection  # the extra set's, when there is one
    if extra is not None:
        a2, b2, max_eig2 = extra
        shape2 = list(a2.shape)
        assert shape2[-2:] == [128, 128] and list(b2.shape) == shape2 and a2.dtype == b2.dtype == ttnn.float32
        units2 = math.prod(shape2[:-2])
        assert main_cores + units2 <= grid.x * grid.y, "delta_solve: no cores left for the extra matrices"
        c2, iterations2 = solve_start(max_eig2)
        iterations = max(iterations, iterations2)
        constants2 = _solve_constants(device, c2)
        injection2 = _empty(device, shape2)
    if companion is not None and main_cores + units2 == grid.x * grid.y:
        companion.launch()
        companion = None

    # No per-core runtime args: core i of the grid (row-major, as `_cores` lays them out) takes the main set's
    # matrices `_split_work` deals it, or, past the main cores, extra matrix `i - main_cores`.
    key = ("delta_solve", tuple(shape), None if shape2 is None else tuple(shape2), iterations, stats_l1 is not None)
    key += (companion.key,) if companion is not None else ()

    def build() -> ttnn.ProgramDescriptor:
        prog = _delta_solve_program(
            a, b, alpha, constants, transition, injection, units, main_cores, units2, iterations, stats_l1 is not None
        )
        if companion is None:
            return prog
        more_kernels, more_cbs = companion.program(main_cores + units2)
        return _program(list(prog.kernels) + more_kernels, list(prog.cbs) + more_cbs)

    prog = _cached(key, device, build)
    if companion is not None:
        companion.update(prog, 3)
    prog.kernels[0].common_runtime_args = [t.buffer_address() for t in (a, b, alpha, constants, a2, b2, constants2)] + (
        list(stats_l1.table) if stats_l1 is not None else []
    )
    prog.kernels[1].common_runtime_args = [t.buffer_address() for t in (transition[0], injection, transition[1])]
    prog.kernels[1].common_runtime_args.append(injection2.buffer_address())
    io = ([a] if stats_l1 is not None else [a, b]) + [alpha, constants, *transition, injection]
    if extra is not None:
        io += [a2, b2, constants2, injection2]
    if companion is not None:
        io += companion.io
    ttnn.generic_op(io, prog)
    if extra is not None:
        return transition, injection, injection2
    return transition, injection


def _delta_solve_program(
    a, b, alpha, constants, transition, injection, units, main_cores, units2, iterations, l1_in
) -> ttnn.ProgramDescriptor:
    device = a.device()
    grid = device.compute_with_storage_grid_size()
    _, cores = _cores(device, main_cores + units2)
    # Where each core finds its matrices: [units, main cores, grid width] (see delta_solve).
    place = [units, main_cores, grid.x]
    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(0, f32, 16, cores),  # a, a whole matrix
        _cb(1, f32, 16, cores),  # b, a whole matrix (read while the iterations run)
        _cb(2, f32, 4, cores),  # alpha, column broadcast
        _cb(3, f32, 3, cores),  # constants
        _cb(4, f32, 1, cores),  # reader scratch
        _cb(5, f32, 1, cores),  # the residual's sums of squares (converged stop)
        _cb(23, bf16, 3, cores),  # [I, 0, I]
        _cb(8, bf16, 16, cores),  # M hi
        _cb(9, bf16, 16, cores),  # M lo
        _cb(12, bf16, 16, cores),  # E hi
        _cb(13, bf16, 16, cores),  # E lo
        _cb(14, bf16, 16, cores),  # B hi
        _cb(15, bf16, 16, cores),  # B lo
        _cb(17, f32, 2, cores),  # injection out
        _cb(18, bf16, 16, cores),  # transition hi out
        _cb(19, bf16, 16, cores),  # transition lo out
    ]
    for x_rem, x_hi, x_lo in ((7, 10, 11), (20, 21, 22)):  # X: remainder x - hi (fp32), hi, lo; two sets
        cbs += [_cb(x_rem, f32, 16, cores), _cb(x_hi, bf16, 16, cores), _cb(x_lo, bf16, 16, cores)]
    # With l1_in, a and b are read over the NoC: an fp32 DRAM tensor's accessor args, for the argument layout.
    ab = [_empty(device, [1, 1, TILE, TILE])] * 2 if l1_in else [a, b]
    kernels = [
        _kernel(
            "delta_solve_reader",
            cores,
            place + [int(l1_in)] + generic_op.accessor_args(*ab, alpha, constants),
            ttnn.RuntimeArgs(),
            ttnn.ReaderConfigDescriptor(),
        ),
        _kernel(
            "delta_solve_writer",
            cores,
            place + generic_op.accessor_args(transition[0], injection, transition[1]),
            ttnn.RuntimeArgs(),
            ttnn.WriterConfigDescriptor(),
        ),
        # The converged-stop check runs from half the count on (each costs ~2 us an iteration).
        _kernel(
            "delta_solve_compute",
            cores,
            [iterations] + place + [iterations // 2],
            ttnn.RuntimeArgs(),
            _compute_config([0, 1, 2, 3, 7, 20]),
        ),
    ]
    return _program(kernels, cbs)


# ---------------------------------------------------------------------------------------------- frame scan


def frame_scan(
    transition: tuple[ttnn.Tensor, ttnn.Tensor],
    injection: ttnn.Tensor,
    *,
    text_state: ttnn.Tensor | None = None,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """The reference's `run_scans`: `state <- state @ T[f] + J[f]` forward and in reverse over the frames from
    `text_state` `[1, H, 128, 128]` fp32 (or zero). transition: the delta solve's bf16 hi, lo parts
    `[F, H, 128, 128]`; injection `[F, H, 128, 128]` fp32. Returns the prefix and suffix banks, fp32.

    One output tile per core: core (head, direction, row block, column tile) carries one tile of the state through
    the frames, the four cores of a row block exchanging their new tiles every step (kernels/frame_scan_*.cpp)."""
    t_hi, t_lo = transition
    device = injection.device()
    shape = list(injection.shape)
    frames, heads = shape[0], shape[1]
    assert shape[2:] == [128, 128] and list(t_hi.shape) == list(t_lo.shape) == shape
    assert t_hi.dtype == t_lo.dtype == ttnn.bfloat16 and injection.dtype == ttnn.float32
    has_start = text_state is not None
    if has_start:
        assert list(text_state.shape) == [1, heads, 128, 128] and text_state.dtype == ttnn.float32
    updates = frames if has_start else frames - 1
    units = heads * 2 * 16
    grid = device.compute_with_storage_grid_size()
    assert units <= grid.x * grid.y, f"frame_scan: {units} cores needed"
    prefix, suffix = _empty(device, shape), _empty(device, shape)
    start = text_state if has_start else injection

    def build():
        # No per-core runtime args: the kernels take their place from their grid index (`_cores` lays the cores out
        # row-major).
        cores, core_set = _cores(device, units)
        noc_table = []
        for core in cores:
            w = _noc_xy(device, core)
            noc_table += [w.x, w.y]
        geometry = [frames, heads, updates, grid.x]
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            _cb(0, bf16, 16, core_set),  # T column, two updates
            _cb(1, f32, 2, core_set),  # J tile
            _cb(2, f32, 1, core_set),  # seed tile
            _cb(3, bf16, 16, core_set),  # inbox, two halves (written by the row peers)
            _cb(6, f32, 1, core_set),  # new tile
            _cb(8, bf16, 1, core_set),  # new tile hi
            _cb(9, bf16, 1, core_set),  # new tile lo
            _cb(16, f32, 2, core_set),  # bank out
        ]
        kernels = [
            _kernel(
                "frame_scan_reader",
                core_set,
                [int(has_start)] + generic_op.accessor_args(t_hi, t_lo, injection, start),
                ttnn.RuntimeArgs(),
                _reader_config(),
            ),
            _kernel(
                "frame_scan_writer",
                core_set,
                [int(has_start)] + generic_op.accessor_args(prefix),
                ttnn.RuntimeArgs(),
                _writer_config(),
            ),
            _kernel(
                "frame_scan_compute",
                core_set,
                [int(has_start), updates],
                ttnn.RuntimeArgs(),
                _compute_config([1, 2, 6]),
            ),
        ]
        return _program(kernels, cbs, _semaphores(1, core_set)), geometry, noc_table

    prog, geometry, noc_table = _cached(("frame_scan", tuple(shape), has_start), device, build)
    prog.kernels[0].common_runtime_args = [t.buffer_address() for t in (t_hi, t_lo, injection, start)] + geometry
    # The forward cores write the prefix bank, the reverse ones the suffix (the writer picks by its direction).
    prog.kernels[1].common_runtime_args = [prefix.buffer_address(), suffix.buffer_address()] + geometry + noc_table
    io = [t_hi, t_lo, injection] + ([text_state] if has_start else []) + [prefix, suffix]
    ttnn.generic_op(io, prog)
    return prefix, suffix


# ---------------------------------------------------------------------------------------------- readout


class ReadoutPrep:
    """The readout's state-independent part (readout_prep_*.cpp): per unit (frame, head, 32 q rows) the q features
    `bf16(l2_normalize(silu(q)))` and the output gate `bf16(sigmoid(bf16(gate_down @ Wg + b)))`, rounded as the
    reference's bf16 ops. Launched beside the delta solve on the cores it leaves free (`delta_solve(...,
    companion=prep)`), or alone (`launch()`); it writes into the L1 of the cores that read each unit out (`readout`'s
    split), 8 tiles a unit (features, gate), in one buffer on every grid core: `release()` it after the readout.

    q_rows: `[1, 1, R, h 128]` bf16 tiled, frame f's `frame_stride` rows from `row0 + f frame_stride` (whole slots,
    read in place). gate_rows: `(gate_down rows [1, 1, R, 128], gate_up weight [128, h 128], bias [1, h 128])` bf16,
    the gate_down rows in q's rows. h = 2 (the head split's share on the 4x8 mesh). SiLU and sigmoid are
    kernels/vdn_sfpu.h's (errors below 1/100 bf16 ulp before the bf16 roundings)."""

    HEADS = 2

    def __init__(self, q_rows: ttnn.Tensor, gate_rows: tuple, *, frames: int, row0: int, frame_stride: int):
        down, wg, bg = gate_rows
        assert q_rows.dtype == down.dtype == wg.dtype == bg.dtype == ttnn.bfloat16
        assert row0 % TILE == 0 and frame_stride % TILE == 0
        assert row0 + frames * frame_stride <= q_rows.shape[-2], "frames past the end of q"
        self.heads = q_rows.shape[-1] // 128
        assert self.heads == self.HEADS and list(wg.shape) == [128, self.heads * 128] and down.shape[-1] == 128
        self.device = q_rows.device()
        self.q_rows, self.gate_rows = q_rows, gate_rows
        self.frames, self.rt = frames, frame_stride // TILE
        self.row0, self.frame_stride = row0, frame_stride
        self.units = frames * self.heads * self.rt
        grid = self.device.compute_with_storage_grid_size()
        self.readout_cores = min(self.units, grid.x * grid.y)
        slots = -(-self.units // self.readout_cores)
        self.buffer = _l1_shards(self.device, slots * 2 * 4 * BF16_TILE_BYTES // 4)
        cores, _ = _cores(self.device, self.readout_cores)
        table = [(xy.x | (xy.y << 8)) for xy in (_noc_xy(self.device, c) for c in cores)]
        self.key = ("readout_prep", self.units, self.heads, self.rt)
        self.io = [q_rows, down, wg, bg, self.buffer]
        self._reader_common = [t.buffer_address() for t in (q_rows, down, wg, bg)]
        self._reader_common += [self.heads, self.rt, row0 // TILE, frame_stride // TILE]
        self._writer_common = [self.buffer.buffer_address(), self.units, self.readout_cores] + table

    def program(self, first_core: int) -> tuple[list, list]:
        """Kernels and circular buffers on the grid's cores from `first_core` (row-major) to the last."""
        grid = self.device.compute_with_storage_grid_size()
        total = grid.x * grid.y
        assert first_core < total, "readout prep: no cores left"
        count = min(total - first_core, self.units)
        cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(first_core, first_core + count)]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        base, extra = divmod(self.units, count)
        dm_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for i, core in enumerate(cores):
            n = base + (1 if i < extra else 0)
            dm_rt[core.x][core.y] = [first, n]
            compute_rt[core.x][core.y] = [n, first, self.rt, self.heads]
            first += n
        bf16 = ttnn.bfloat16
        cbs = [
            _cb(0, bf16, 8, core_set),  # q, 2 units
            _cb(5, bf16, 8, core_set),  # q features, 2 units
            _cb(7, bf16, 8, core_set),  # gate
            _cb(10, bf16, 8, core_set),  # gate_down rows
            _cb(11, bf16, 4 * 4 * self.heads, core_set),  # gate_up weight, both heads
            _cb(12, bf16, 4 * self.heads, core_set),  # gate_up bias tiles
        ]
        down, wg, bg = self.gate_rows
        kernels = [
            _kernel(
                "readout_prep_reader",
                core_set,
                generic_op.accessor_args(self.q_rows, down, wg, bg),
                dm_rt,
                ttnn.ReaderConfigDescriptor(),
                common=self._reader_common,
            ),
            _kernel(
                "readout_prep_writer", core_set, [], dm_rt, ttnn.WriterConfigDescriptor(), common=self._writer_common
            ),
            _kernel("readout_prep_compute", core_set, [], compute_rt, _compute_config([], full_sync=True)),
        ]
        return kernels, cbs

    def update(self, prog: ttnn.ProgramDescriptor, first_kernel: int) -> None:
        """This call's buffer addresses into `prog`'s kernels (reader, writer, compute from `first_kernel`)."""
        prog.kernels[first_kernel].common_runtime_args = list(self._reader_common)
        prog.kernels[first_kernel + 1].common_runtime_args = list(self._writer_common)

    def launch(self) -> None:
        """Alone, on the whole grid."""
        kernels, cbs = self.program(0)
        ttnn.generic_op(self.io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))

    def release(self) -> None:
        """Frees the L1 buffer (after the readout)."""
        ttnn.deallocate(self.buffer)


def readout(
    prep: ReadoutPrep,
    state: tuple[ttnn.Tensor, ttnn.Tensor],
    weight_rows: ttnn.Tensor,
    out: ttnn.Tensor,
) -> ttnn.Tensor:
    """The linear branch's readout: per (frame, head) and 32-row block, `bf16(RMSNorm(q^ @ state^T) * w * gate)` with
    the q features q^ and the gate from `prep` (already run), written token-major into `out` `[1, 1, R, h 128]` bf16
    at prep's rows (frame f's slot from `row0 + f frame_stride`, head h's 128 columns); rows no frame covers are left
    untouched.

    state: `[F, h, 128, 128]` as its bf16 hi, lo parts (`state_gather`). weight_rows: `[1, 1, 32, 128]` fp32 tiled,
    every row the norm weight."""
    device = prep.device
    hi, lo = state
    frames, heads = prep.frames, prep.heads
    assert list(hi.shape) == list(lo.shape) == [frames, heads, 128, 128] and hi.dtype == lo.dtype == ttnn.bfloat16
    assert weight_rows.dtype == ttnn.float32 and list(weight_rows.shape) == [1, 1, TILE, 128]
    assert out.dtype == ttnn.bfloat16 and list(out.shape)[-2:] == list(prep.q_rows.shape)[-2:]

    work = _split_work(device, prep.units)
    assert len(work) == prep.readout_cores
    _, core_set = _cores(device, len(work))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    row_tile0, stride_tiles = prep.row0 // TILE, prep.frame_stride // TILE
    for core, first, n in work:
        addresses = [
            prep.buffer.buffer_address(),
            hi.buffer_address(),
            lo.buffer_address(),
            weight_rows.buffer_address(),
        ]
        reader_rt[core.x][core.y] = addresses + [first, n, prep.rt]
        writer_rt[core.x][core.y] = [out.buffer_address(), first, n, heads, prep.rt, row_tile0, stride_tiles]
        compute_rt[core.x][core.y] = [n, first, prep.rt]

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(2, f32, 1, core_set),  # w face
        _cb(3, bf16, 16, core_set),  # state hi
        _cb(4, bf16, 16, core_set),  # state lo
        _cb(5, bf16, 8, core_set),  # q features, 2 units
        _cb(6, f32, 4, core_set),  # norm weight rows (reader scratch)
        _cb(7, bf16, 8, core_set),  # gate, 2 units
        _cb(16, bf16, 8, core_set),  # out, 2 units
    ]
    kernels = [
        _kernel(
            "readout_reader",
            core_set,
            generic_op.accessor_args(hi, lo, weight_rows),
            reader_rt,
            ttnn.ReaderConfigDescriptor(),
        ),
        _kernel("readout_writer", core_set, generic_op.accessor_args(out), writer_rt, ttnn.WriterConfigDescriptor()),
        _kernel("readout_compute", core_set, [], compute_rt, _compute_config([2], full_sync=True)),
    ]
    io = [prep.buffer, hi, lo, weight_rows, out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


# ---------------------------------------------------------------------------------------------- text features


def conv_fits(device: ttnn.MeshDevice, channels: int) -> bool:
    """`conv_spatial` gives each 32-channel group its own cores, so the groups must fit the grid."""
    grid = device.compute_with_storage_grid_size()
    return channels % 128 == 0 and channels // TILE <= grid.x * grid.y


def conv_spatial(
    x: ttnn.Tensor,
    weights: ttnn.Tensor,
    *,
    frames: int,
    frame_size: tuple[int, int],
    kernel: int,
    row0: int = 0,
    frame_stride: int | None = None,
) -> ttnn.Tensor:
    """Depthwise `kernel` x `kernel` conv per frame (zero padding `kernel // 2`), straight into the head layout.

    x: `[1, 1, rows, C]` bf16 tiled, frame f's tokens at rows `row0 + f stride ..` (S = gh gw, row-major over the
    grid; `frame_stride` defaults to S, contiguous frames).
    weights: `[kernel^2, 1, 32, C]` fp32 tiled, tap `i k + j` (cross-correlation offset (i - k/2, j - k/2)) with every
    tile row the channel weights. Returns `[frames, C / 128, S, 128]` fp32 tiled, pad rows zero. `kernel=1` with unit
    weights is an exact re-layout (the text rows' features)."""
    device = x.device()
    gh, gw = frame_size
    S, channels = gh * gw, x.shape[-1]
    rt, c_tiles, heads = math.ceil(S / TILE), channels // TILE, channels // 128
    taps = kernel * kernel
    assert channels % 128 == 0 and x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT
    assert weights.dtype == ttnn.float32 and list(weights.shape) == [taps, 1, TILE, channels]
    stride = S if frame_stride is None else frame_stride
    assert stride >= S and row0 + (frames - 1) * stride + S <= x.shape[-2], "frames past the end of x"
    out = _empty(device, [frames, heads, S, 128])

    grid = device.compute_with_storage_grid_size()
    per_group = max(1, min(grid.x * grid.y // c_tiles, frames * rt))
    cores, core_set = _cores(device, per_group * c_tiles)
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    base, extra = divmod(frames * rt, per_group)
    for g in range(c_tiles):
        first = 0
        for k in range(per_group):
            core = cores[g * per_group + k]
            n = base + (1 if k < extra else 0)
            reader_rt[core.x][core.y] = [x.buffer_address(), weights.buffer_address(), g, first, n, row0, stride]
            writer_rt[core.x][core.y] = [out.buffer_address(), g, first, n]
            compute_rt[core.x][core.y] = [n]
            first += n

    reach = (kernel // 2) * (gw + 1)
    window = (TILE + 2 * reach + TILE - 1) // TILE + 1
    cbs = [
        _cb(0, ttnn.float32, taps, core_set),  # weights
        _cb(1, ttnn.bfloat16, window, core_set),  # input window
        _cb(2, ttnn.bfloat16, 2 * taps, core_set),  # shifted tiles, one tile's taps ahead
        _cb(16, ttnn.float32, 2, core_set),  # out
    ]
    kernels = [
        _kernel(
            "conv_spatial_reader",
            core_set,
            [kernel, gh, gw, c_tiles] + generic_op.accessor_args(x, weights),
            reader_rt,
            ttnn.ReaderConfigDescriptor(),
        ),
        _kernel(
            "conv_spatial_writer",
            core_set,
            [heads, rt] + generic_op.accessor_args(out),
            writer_rt,
            ttnn.WriterConfigDescriptor(),
        ),
        _kernel("conv_spatial_compute", core_set, [taps], compute_rt, _compute_config([0])),
    ]
    ttnn.generic_op([x, weights, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def _ones_tile(device: ttnn.MeshDevice) -> ttnn.Tensor:
    return ops.constant(device, ("ones_tile",), lambda: torch.ones(1, 1, TILE, TILE), ttnn.bfloat16)


def conv_temporal_features(y: ttnn.Tensor, weights: ttnn.Tensor | None, *, l2: bool) -> ttnn.Tensor:
    """`prepare_linear_features` after the spatial conv, in the head layout: the 5-tap temporal conv over frames
    (zero padded; skipped when `weights` is None), SiLU, the L2 norm over each head's 128 channels when `l2`, bf16.

    y: `[F, H, S, 128]` fp32 tiled (`conv_spatial`). weights: `[5, 1, 32, H 128]` fp32 tiled, rows the channel
    weights. Returns `[F, H, S, 128]` bf16 tiled."""
    device = y.device()
    frames, heads, S, _ = y.shape
    rt, c_tiles = math.ceil(S / TILE), heads * 128 // TILE
    temporal = weights is not None
    if temporal:
        assert list(weights.shape) == [5, 1, TILE, heads * 128]
    ones = _ones_tile(device)
    w = weights if temporal else ones
    out = _empty(device, [frames, heads, S, 128], ttnn.bfloat16)

    work = _split_work(device, frames * heads * rt)
    _, core_set = _cores(device, len(work))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, first, n in work:
        reader_rt[core.x][core.y] = [
            y.buffer_address(),
            w.buffer_address(),
            ones.buffer_address(),
            first,
            n,
            frames,
            heads,
            rt,
        ]
        writer_rt[core.x][core.y] = [out.buffer_address(), first, n]
        compute_rt[core.x][core.y] = [n, frames, first, heads, rt]

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(0, y.dtype, 4, core_set),  # y
        _cb(1, f32, 5 * c_tiles if temporal else 1, core_set),  # weights
        _cb(2, bf16, 1, core_set),  # ones
        _cb(3, f32, 1, core_set),  # 1 / norm
        _cb(6, f32, 4, core_set),  # silu output
        _cb(7, f32, 1, core_set),  # row partial sums
        _cb(8, bf16, 1, core_set),  # sums hi
        _cb(9, bf16, 1, core_set),  # sums lo
        _cb(16, bf16, 2, core_set),  # out
    ]
    flags = [int(temporal), int(l2), c_tiles]
    kernels = [
        _kernel(
            "conv_temporal_reader",
            core_set,
            flags + generic_op.accessor_args(y, w, ones),
            reader_rt,
            ttnn.ReaderConfigDescriptor(),
        ),
        _kernel(
            "conv_temporal_writer", core_set, generic_op.accessor_args(out), writer_rt, ttnn.WriterConfigDescriptor()
        ),
        _kernel(
            "conv_temporal_compute",
            core_set,
            flags,
            compute_rt,
            _compute_config(([0] if y.dtype == f32 else []) + [1, 3, 6, 7]),
        ),
    ]
    ttnn.generic_op([y, w, ones, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


# ---------------------------------------------------------------------------------------------- row copy


def copy_rows(src: ttnn.Tensor, dst: ttnn.Tensor, *, row_tiles: ttnn.Tensor) -> ttnn.Tensor:
    """Writes src `[1, H, R, W]` into rows `[row0, row0 + R)` of dst `[1, H, Rd, W]` in place (tiled, same dtype, R a
    multiple of 32) and returns dst. `row_tiles`: a uint32 row-major `[1, 1, 1, 8]` tensor whose first word is
    `row0 / 32`, read on device, so it may differ per device of a mesh; the caller keeps it in range."""
    device = src.device()
    _, heads, rows, width = src.shape
    assert dst.shape[1] == heads and dst.shape[3] == width and src.dtype == dst.dtype
    assert rows % TILE == 0 and rows <= dst.shape[2] and width % TILE == 0
    assert src.shape[0] == dst.shape[0] == 1 and src.layout == dst.layout == ttnn.TILE_LAYOUT
    rt, wt = rows // TILE, width // TILE
    work = _split_work(device, heads * rt * wt)
    _, core_set = _cores(device, len(work))
    runtime = ttnn.RuntimeArgs()
    for core, first, n in work:
        runtime[core.x][core.y] = [
            src.buffer_address(),
            dst.buffer_address(),
            first,
            n,
            rt,
            dst.shape[2] // TILE,
            wt,
            row_tiles.buffer_address(),
        ]
    kernel = _kernel(
        "copy_rows", core_set, generic_op.accessor_args(src, dst, row_tiles), runtime, ttnn.ReaderConfigDescriptor()
    )
    cbs = [
        _cb(0, src.dtype, 8, core_set),
        generic_op.cb_descriptor(1, 1, core_set, page_size=32, dtype=ttnn.uint32),  # [1, 1, 1, 8] uint32: one page
    ]
    ttnn.generic_op([src, row_tiles, dst], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
    return dst
