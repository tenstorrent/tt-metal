# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN fused device kernels for the linear branch (stage 4), run through `ttnn.generic_op`. The kernel sources are
in `kernels/` and compile at first use like any ttnn kernel; nothing in ttnn is rebuilt.

`delta_solve`: `vdn_factor_apply` (`linear_ops_openvdn`) as one kernel, one 128x128 matrix pair per core.

Precision is that of the composites they replace: fp32 operands split into bf16 hi/lo parts for every matmul,
accumulated in fp32 DST at HiFi4; sums and scalings in fp32 on the SFPU; fp32 tiles enter DST unpacked (exact).
"""

from __future__ import annotations

import collections
import math
import os

import torch

import ttnn

from . import linear_ops_openvdn as ops

KERNEL_DIR = "models/tt_dit/models/transformers/openvdn/kernels"
TILE = ttnn.TILE_SIZE
FP32_TILE_BYTES = TILE * TILE * 4
BF16_TILE_BYTES = TILE * TILE * 2
MAX_CBS = 64  # the unpack-to-dest vector covers Blackhole's buffer count
# Passed as an extra compile-time arg to the kernels that include kernels/vdn_sfpu.h: the on-disk JIT cache keys on
# the kernel file, not its includes, so bump this with every vdn_sfpu.h change.
VDN_SFPU_TAG = 13


def enabled(name: str) -> bool:
    """`OPENVDN_KERNELS` (comma list, default all) selects which fused kernels replace their composites."""
    selected = os.environ.get("OPENVDN_KERNELS", "solve,scan,scan2,conv,convkv,convl1,statsl1,readout,prep,stats,alpha")
    return name in {s.strip() for s in selected.split(",")}


# The low-precision configuration (stage 4 "Low precision", default off): OPENVDN_LOW_PRECISION=1 turns on the
# options of LOW_PRECISION_DEFAULT (those that gained in the traced block A/B); OPENVDN_LOW_PRECISION=opt.opt selects
# options by name.
#   fid_solve   delta_solve's matmuls at HiFi2 (lofi_solve: LoFi, the same time at twice the error)
#   conv_fid2   conv_kv_features' matmuls at two fidelity phases (conv_fid3: without the A-low x B-low phase)
LOW_PRECISION_OPTIONS = ("fid_solve", "lofi_solve", "conv_fid2", "conv_fid3")
LOW_PRECISION_DEFAULT = ("fid_solve",)


def low_precision(option: str) -> bool:
    """Whether the low-precision `option` is on (OPENVDN_LOW_PRECISION, see above)."""
    value = os.environ.get("OPENVDN_LOW_PRECISION", "0").strip()
    if value in ("", "0"):
        return False
    selected = LOW_PRECISION_DEFAULT if value == "1" else value.replace(",", ".").split(".")
    unknown = set(selected) - set(LOW_PRECISION_OPTIONS)
    assert not unknown, f"OPENVDN_LOW_PRECISION: unknown options {sorted(unknown)}"
    return option in selected


def _solve_fidelity() -> ttnn.MathFidelity:
    """delta_solve's math fidelity: HiFi4 (lossless), or HiFi2 / LoFi under fid_solve / lofi_solve."""
    if low_precision("lofi_solve"):
        return ttnn.MathFidelity.LoFi
    if low_precision("fid_solve"):
        return ttnn.MathFidelity.HiFi2
    return ttnn.MathFidelity.HiFi4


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
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _compute_config(
    unpack_to_dest: list[int], fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4
) -> ttnn.ComputeConfigDescriptor:
    config = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * MAX_CBS
    for i in unpack_to_dest:
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    return config


def _accessor_args(*tensors: ttnn.Tensor) -> list[int]:
    args = []
    for t in tensors:
        args += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    return args


def _empty(device: ttnn.MeshDevice, shape: list[int]) -> ttnn.Tensor:
    return ttnn.empty(shape, ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)


# ---------------------------------------------------------------------------------------------- delta-rule solve


def solve_start(max_eig: float) -> tuple[float, int]:
    """Newton-Schulz start `X0 = c I` and iteration count for SPD matrices with eigenvalues in `[1, max_eig]`.
    `c` is `2 / (1 + max_eig)` rounded down to bf16 (so `X0` splits exactly and `c lambda < 2` still holds); the count
    is `ops.newton_schulz_iterations`' rule for the resulting worst start `1 - c`."""
    c = torch.tensor(2.0 / (1.0 + max_eig), dtype=torch.float32)
    c = (c.view(torch.int32) & ~0xFFFF).view(torch.float32).item()
    r0, tol, extra = 1.0 - c, 1e-7, 3
    return c, max(1, math.ceil(math.log2(math.log(tol) / math.log(r0)))) + extra


def _solve_constants(device: ttnn.MeshDevice, c: float) -> ttnn.Tensor:
    def make():
        eye = torch.eye(TILE)
        return torch.stack([eye, torch.zeros(TILE, TILE), c * eye]).reshape(1, 3, TILE, TILE)

    return ops._constant(device, ("solve_constants", c), make, ttnn.float32)


def delta_solve(
    a: ttnn.Tensor,
    b: ttnn.Tensor,
    alpha_rows: ttnn.Tensor | None,
    *,
    max_eig: float,
    iterations: int | None = None,
    extra: tuple[ttnn.Tensor, ttnn.Tensor, float] | None = None,
    split_transition: bool = False,
    stop: bool | None = None,
    companion=None,
) -> tuple:
    """`vdn_factor_apply(alpha, a, b)` fused: `inv = (I + a)^-1`, returns `(Diag(alpha) inv, b inv)`.

    a, b: `[..., 128, 128]` fp32 tiled, interleaved. alpha_rows: `[..., 1, 128]` fp32 tiled (`ops.rows_to_heads`), or
    None (no transition). Eigenvalues of `I + a` must lie in `[1, max_eig]`. `iterations` overrides the
    Newton-Schulz count (tests).

    `extra = (a2, b2, max_eig2)`: a second set of matrices without alpha (the text state's), solved in the same launch
    on cores of their own (each with its own start `c`, all with the larger iteration count: the count only depends
    on the worst start `1 - c`, so the second set converges no later); `b2 inv2` is returned third. One launch instead
    of two, and the second set rides beside the first instead of running alone on a few cores.

    `split_transition`: the transition comes out as its bf16 hi / lo parts (a pair of `[..., 128, 128]` bf16 tensors,
    the split the scan's matmuls take), so `frame_scan` need not split it again at every step on every core.

    `a` may be a `StatsL1` (`frame_statistics(..., l1_out=True)`), `b` then None: A and B are read from the L1 of the
    statistics cores.

    `stop` (default on, `OPENVDN_SOLVE_STOP=0` turns it off): each core of the main set ends its iterations one after
    the residual `E = I - M X` has Frobenius norm <= 2^-6 (then `|E|_2 <= 2^-24` at the end), checking from half the
    count on; the count for the worst start stays the upper bound, and the extra set runs it in full.

    `companion`: other kernels launched in the same program on the cores the solve leaves free (`ReadoutPrep`):
    `.key`, `.program(device, first_core) -> (kernels, cbs)`, `.io`, `.update(prog, first_kernel)` (sets their common
    args)."""
    # `a` may be a `StatsL1` (frame_statistics(..., l1_out=True)), b then None: A and B read from the statistics
    # cores' L1.
    stats_l1 = a if isinstance(a, StatsL1) else None
    if stats_l1 is not None:
        assert b is None
        a = b = stats_l1.buffer
    if stop is None:
        stop = os.environ.get("OPENVDN_SOLVE_STOP", "1") != "0"
    device = a.device()
    if stats_l1 is not None:
        shape = list(stats_l1.shape)
    else:
        shape = list(a.shape)
        assert shape[-2:] == [128, 128] and list(b.shape) == shape, f"delta_solve: a {shape}, b {list(b.shape)}"
        assert a.dtype == ttnn.float32 and b.dtype == ttnn.float32
    units = math.prod(shape[:-2])
    has_alpha = alpha_rows is not None
    if has_alpha:
        assert list(alpha_rows.shape) == shape[:-2] + [1, 128] and alpha_rows.dtype == ttnn.float32

    c, default_iterations = solve_start(max_eig)
    constants = _solve_constants(device, c)
    injection = _empty(device, shape)
    split = split_transition and has_alpha
    if split:
        transition = ttnn.empty(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        transition_lo = ttnn.empty(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    else:
        transition = _empty(device, shape) if has_alpha else injection
        transition_lo = injection  # unused
    alpha = alpha_rows if has_alpha else constants

    grid = device.compute_with_storage_grid_size()
    main_cores = min(units, grid.x * grid.y)
    units2, c2, shape2 = 0, None, None
    if extra is not None:
        a2, b2, max_eig2 = extra
        shape2 = list(a2.shape)
        assert shape2[-2:] == [128, 128] and list(b2.shape) == shape2 and a2.dtype == b2.dtype == ttnn.float32
        units2 = math.prod(shape2[:-2])
        assert main_cores + units2 <= grid.x * grid.y, "delta_solve: no cores left for the extra matrices"
        c2, iterations2 = solve_start(max_eig2)
        default_iterations = max(default_iterations, iterations2)
        constants2 = _solve_constants(device, c2)
        injection2 = _empty(device, shape2)
    iterations = default_iterations if iterations is None else iterations

    # No per-core runtime args (in eager mode each core's args are host dispatch time on every device): core i of the
    # grid (row-major, as `_cores` lays them out) takes the main set's matrices `_split_work` deals it, or, past the
    # main cores, extra matrix `i - main_cores`. Buffer addresses go in as common args, set per call.
    key = (
        id(device),
        tuple(shape),
        None if shape2 is None else tuple(shape2),
        has_alpha,
        split,
        iterations,
        stop,
        stats_l1 is not None,
        _solve_fidelity(),
    ) + ((companion.key,) if companion is not None else ())
    if key not in _solve_programs:
        _solve_programs[key] = (
            device,
            _delta_solve_program(
                a, b, alpha, constants, transition, injection, transition_lo, units, main_cores, units2, iterations,
                has_alpha, split, stop, stats_l1 is not None,
            ),
        )
        if companion is not None:
            prog = _solve_programs[key][1]
            more_kernels, more_cbs = companion.program(device, main_cores + units2)
            prog = ttnn.ProgramDescriptor(
                kernels=list(prog.kernels) + more_kernels, semaphores=list(prog.semaphores), cbs=list(prog.cbs) + more_cbs
            )
            prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
            _solve_programs[key] = (device, prog)
    prog = _solve_programs[key][1]
    if companion is not None:
        companion.update(prog, 3)
    if extra is None:
        a2, b2, constants2, injection2 = a, b, constants, injection  # unused
    prog.kernels[0].common_runtime_args = [
        t.buffer_address() for t in (a, b, alpha, constants, a2, b2, constants2)
    ] + (list(stats_l1.table) if stats_l1 is not None else [])
    prog.kernels[1].common_runtime_args = [
        t.buffer_address() for t in (transition, injection, transition_lo, injection2)
    ]
    io = ([a] if stats_l1 is not None else [a, b]) + [alpha, constants]
    io += ([transition] if has_alpha else []) + ([transition_lo] if split else [])
    io += [injection]
    if extra is not None:
        io += [a2, b2, constants2, injection2]
    if companion is not None:
        io += companion.io
    ttnn.generic_op(io, prog)
    out = (transition, transition_lo) if split else (transition if has_alpha else None)
    if extra is not None:
        return out, injection, injection2
    return out, injection


#: delta-solve programs by shape and options; the device is held so its id is not reused.
_solve_programs: dict[tuple, tuple[ttnn.MeshDevice, ttnn.ProgramDescriptor]] = {}


def _delta_solve_program(
    a, b, alpha, constants, transition, injection, transition_lo, units, main_cores, units2, iterations, has_alpha,
    split, stop, l1_in=False,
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
        _cb(5, f32, 1, cores),  # the residual's sums of squares (stop)
        _cb(23, bf16, 3, cores),  # [I, 0, I]
        _cb(8, bf16, 16, cores),  # M hi
        _cb(9, bf16, 16, cores),  # M lo
        _cb(12, bf16, 16, cores),  # E hi
        _cb(13, bf16, 16, cores),  # E lo
        _cb(14, bf16, 16, cores),  # B hi
        _cb(15, bf16, 16, cores),  # B lo
        _cb(16, f32, 2, cores),  # transition out
        _cb(17, f32, 2, cores),  # injection out
        _cb(18, bf16, 16, cores),  # transition hi out (split_transition)
        _cb(19, bf16, 16, cores),  # transition lo out
    ]
    for x_rem, x_hi, x_lo in ((7, 10, 11), (20, 21, 22)):  # X: remainder x - hi (fp32), hi, lo; two sets
        cbs += [_cb(x_rem, f32, 16, cores), _cb(x_hi, bf16, 16, cores), _cb(x_lo, bf16, 16, cores)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/delta_solve_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            # (with l1_in, a and b are read over the NoC: an fp32 DRAM tensor's accessor args for the layout)
            compile_time_args=[int(has_alpha)] + place + [int(l1_in)]
            + _accessor_args(*([_empty(device, [1, 1, TILE, TILE])] * 2 if l1_in else [a, b]), alpha, constants),
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/delta_solve_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(has_alpha), int(split)] + place + _accessor_args(transition, injection, transition_lo),
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/delta_solve_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            # stop checks from half the count on (each costs ~2 us an iteration)
            compile_time_args=[iterations, int(has_alpha), int(split)] + place + [int(stop), iterations // 2],
            runtime_args=ttnn.RuntimeArgs(),
            config=_compute_config([0, 1, 2, 3, 7, 20], _solve_fidelity()),
        ),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
    return prog


# ---------------------------------------------------------------------------------------------- frame statistics

STATS_CHUNK = 4  # row tiles per chunk (the unit dealt to cores); the reader keeps two chunks of key ahead


def frame_statistics(
    key: ttnn.Tensor,
    value: ttnn.Tensor,
    beta: ttnn.Tensor,
    *,
    beta_rows: tuple[int, int] | None = None,
    head0: int = 0,
    head_split: tuple[int, int] | None = None,
    chunk: int = STATS_CHUNK,
    read_batch: int = 1,
    spread: bool = False,
    l1_out: bool = False,
) -> tuple[ttnn.Tensor, ttnn.Tensor] | StatsL1:
    """`ops.frame_statistics` fused: per (frame, head) `A = sym(K^T diag(beta) K)` and `B = (V beta)^T K`, fp32.

    key, value: `[F, H, S, 128]` bf16 tiled. beta, bf16 tiled, either `[F, H, S, 1]` (`ops.frame_statistics`' layout)
    or, with `beta_rows = (row0, frame_stride)`, the token rows `[1, 1, R, heads]` as the branch's `RowInputs` hold
    them: frame f's S tokens at rows `row0 + f frame_stride ..` (multiples of 32), head h of key at column
    `head0 + h`; columns past the last head give zero statistics (padded heads). `head_split = (axis, h)`: on a mesh,
    the devices at position p along `axis` take columns from `p h` (one program per position, as `_head_split`'s
    `local` partitions heads). Rows past S are ignored. Returns `[F, H, 128, 128]` fp32 twice.

    Work: the units' rows in chunks of `chunk` row tiles, dealt to the cores in order (`_frame_stats_plan`). Without
    `spread`, whole units per core when there are at most as many units as cores; with it, all cores, a unit's rows
    then split over up to three cores with a reduction (the DRAM path is read-bound, and takes whole units by default).

    `l1_out`: A and B stay in the L1 of the cores that finish each unit (`StatsL1`, for `delta_solve`) instead of
    going to DRAM, where the writes would be the kernel's tail (all units finish together at the end)."""
    l1 = None
    if isinstance(key, ConvKVL1):
        # key and value in the conv cores' L1 (`conv_kv_features(..., l1=True)`): read over the NoC by
        # frame_stats_l1_reader.cpp, on all cores (spread) and one row tile per barrier by default.
        l1, key = key, key.buffer
        value = key
        frames, heads, rows = l1.frames, l1.heads, l1.rows
        assert beta.dtype == ttnn.bfloat16
        spread = os.environ.get("OPENVDN_STATS_L1_SPREAD", "1") == "1"
        read_batch = int(os.environ.get("OPENVDN_STATS_L1_BATCH", "1"))
    else:
        frames, heads, rows, d = key.shape
        assert d == 128 and list(value.shape) == list(key.shape), f"frame_statistics: key {key.shape}, {value.shape}"
        assert key.dtype == value.dtype == beta.dtype == ttnn.bfloat16
    device = key.device()
    rt = math.ceil(rows / TILE)
    # Buffers hold two chunks; each unit must fill them in whole chunks so its tiles never wrap.
    chunk = max(c for c in range(1, min(chunk, rt) + 1) if rt % c == 0)
    # The reader's row tiles per barrier.
    batch = max(b for b in (1, 2, 4) if chunk % b == 0 and b <= read_batch)
    if beta_rows is None:
        assert head_split is None and head0 == 0
        assert list(beta.shape) == [frames, heads, rows, 1], f"frame_statistics: beta {beta.shape}"
        # [F, H, S, 1] as F H frames of one column: (row_tile0, stride_tiles, width, units_per_frame, heads)
        beta_layout = (0, rt, 1, 1, 1)
    else:
        row0, stride = beta_rows
        assert row0 % TILE == 0 and stride % TILE == 0 and stride >= rows and list(beta.shape)[:2] == [1, 1]
        assert row0 + (frames - 1) * stride + rows <= beta.shape[-2], f"frame_statistics: beta {beta.shape} too short"
        beta_layout = (row0 // TILE, stride // TILE, math.ceil(beta.shape[-1] / TILE), heads, beta.shape[-1])
    if l1_out:
        # The owner table depends only on the plan (shapes and options): computed once.
        table_key = (id(device), frames * heads, rt // chunk, spread)
        if table_key not in _stats_tables:
            plan = _frame_stats_plan(device, frames * heads, rt // chunk, spread)
            _stats_tables[table_key] = (device, *_stats_owner_table(device, plan, frames * heads))
        table, slots = _stats_tables[table_key][1:]
        grid = device.compute_with_storage_grid_size()
        words = slots * 2 * 16 * FP32_TILE_BYTES // 4
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([grid.x * grid.y, words]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            device,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(
                    ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]),
                    [1, words],
                    ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
        )
        a = b = out
    else:
        a, b = _empty(device, [frames, heads, 128, 128]), _empty(device, [frames, heads, 128, 128])

    # The programs depend only on shapes and options; buffer addresses go in as common runtime args, set per call, so
    # an eager call does not rebuild one descriptor per head-split position.
    cache_key = (
        id(device),
        (frames, heads, rows, l1 is not None),
        tuple(beta.shape),
        beta_layout,
        head0,
        head_split,
        chunk,
        batch,
        spread,
        l1_out,
        tuple(_zone_defines()),
    )
    if cache_key not in _frame_stats_programs:
        _frame_stats_programs[cache_key] = (
            device,
            _frame_stats_mesh_program(
                key,
                value,
                beta,
                a,
                b,
                rt,
                rows,
                beta_layout,
                head0,
                head_split,
                chunk,
                batch,
                spread,
                (frames, heads),
                l1 is not None,
                l1_out,
            ),
        )
    mesh = _frame_stats_programs[cache_key][1]
    addresses = [key.buffer_address(), value.buffer_address(), beta.buffer_address()]
    writer_common = [a.buffer_address(), b.buffer_address()]
    for _, prog in mesh:
        if l1 is not None:
            prog.kernels[0].common_runtime_args = addresses + l1.layout.reader_args(rt)
        else:  # the reader's constants (after the addresses) were set with the program
            prog.kernels[0].common_runtime_args = addresses + list(prog.kernels[0].common_runtime_args)[3:]
        prog.kernels[1].common_runtime_args = writer_common
    io = [key, beta, a] if l1 is not None else [key, value, beta, a]
    io += [] if l1_out else [b]
    ttnn.generic_op(io, mesh)
    if l1_out:
        return StatsL1(a, table, [frames, heads, 128, 128])
    return a, b


#: `_stats_owner_table` results by plan; the device is held so its id is not reused.
_stats_tables: dict[tuple, tuple] = {}


class StatsL1(collections.namedtuple("StatsL1", "buffer table shape")):
    """A and B of `frame_statistics(..., l1_out=True)` in the L1 of the cores that finished each unit: unit u's 32
    fp32 tiles (A row-major, then B) at `buffer`'s shard + 4096 (32 slot + t) on core `table[u]` = x | y << 8 | slot <<
    16 (NoC coordinates). `shape` the statistics' `[F, H, 128, 128]`. Deallocate `buffer` once the solve ran."""


def _stats_owner_table(device, plan, units: int) -> tuple[list[int], int]:
    """Per unit, the core of `plan` that finishes it and its slot there (the core's finishing segments in order), as
    `StatsL1.table` entries; and the most slots a core needs."""
    table = [0] * units
    slots = 1
    for core, segments in plan:
        xy = device.worker_core_from_logical_core(core)
        slot = 0
        for unit, _, _, finisher, _, _ in segments:
            if finisher is None:
                table[unit] = xy.x | (xy.y << 8) | (slot << 16)
                slot += 1
        slots = max(slots, slot)
    return table, slots


def _zone_defines() -> list[tuple[str, str]]:
    """Kernel defines turning on the profiler zones of the statistics, alpha and solve kernels (`OPENVDN_KERNEL_ZONES=1`,
    kernels/vdn_zones.h); without them the streaming profiler's per-op times are the kernels' own."""
    return [("VDN_ZONES", "1")] if os.environ.get("OPENVDN_KERNEL_ZONES") == "1" else []


#: frame-statistics mesh programs by shape and options; the device is held so its id is not reused.
_frame_stats_programs: dict[tuple, tuple[ttnn.MeshDevice, ttnn.MeshProgramDescriptor]] = {}


def _frame_stats_mesh_program(
    key,
    value,
    beta,
    a,
    b,
    rt,
    rows,
    beta_layout,
    head0,
    head_split,
    chunk,
    batch,
    spread,
    shape,
    l1=False,
    l1_out=False,
) -> ttnn.MeshProgramDescriptor:
    """One program per head-split position (the whole mesh without `head_split`); `shape` (frames, heads)."""
    device = key.device()
    frames, heads = shape
    plan = _frame_stats_plan(device, frames * heads, rt // chunk, spread)
    _, cores = _cores(device, len(plan))
    row_tile0, stride_tiles, width, units_per_frame, beta_heads = beta_layout
    noc_xy = [device.worker_core_from_logical_core(core) for core, _ in plan]

    # Uniform: core i takes all of unit i and finishes it (whole units, no more units than cores), so the kernels find
    # their unit from their grid index and need no per-core args (in eager mode those are host dispatch time on every
    # device).
    unit_chunks = rt // chunk
    # The L1 reader (frame_stats_l1_reader.cpp) keeps its per-core args.
    uniform = not l1 and all(segs == [(i, 0, unit_chunks, None, 0, 0)] for i, (_, segs) in enumerate(plan))
    grid_x = device.compute_with_storage_grid_size().x

    def program(first_head: int) -> ttnn.ProgramDescriptor:
        reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        if not uniform:
            for core, segments in plan:
                reader = [rows, rt, row_tile0, stride_tiles, width, units_per_frame, first_head, beta_heads, batch] if l1 else []
                reader.append(len(segments))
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
        prog = _frame_stats_program(
            key, value, beta, a, b, cores, reader_rt, writer_rt, compute_rt, chunk, place, unit_chunks, l1, l1_out
        )
        if not l1:  # addresses (the first three) are set per call
            prog.kernels[0].common_runtime_args = [0, 0, 0] + [
                rows, rt, row_tile0, stride_tiles, width, units_per_frame, first_head, beta_heads, batch
            ]
        prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
        return prog

    shape = list(device.shape)
    mesh = ttnn.MeshProgramDescriptor()
    if head_split is None:
        whole = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(shape[0] - 1, shape[1] - 1))
        mesh[whole] = program(head0)
        return mesh
    axis, per_position = head_split
    for p in range(shape[axis]):
        lo, hi = [0, 0], [shape[0] - 1, shape[1] - 1]
        lo[axis] = hi[axis] = p
        where = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*lo), ttnn.MeshCoordinate(*hi))
        mesh[where] = program(head0 + p * per_position)
    return mesh


def _frame_stats_program(
    key, value, beta, a, b, cores, reader_rt, writer_rt, compute_rt, chunk, place, unit_chunks, l1=False, l1_out=False
):
    """The frame-statistics program for the given runtime args (see `frame_statistics`); `l1`: key and value in the
    conv cores' L1 (kernels/frame_stats_l1_reader.cpp)."""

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
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2)]
    # The reader on NoC 0 (DRAM reads from cores spread over the grid are much faster there), the writer on NoC 1.
    zones = _zone_defines()
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/{'frame_stats_l1_reader.cpp' if l1 else 'frame_stats_reader.cpp'}",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=_accessor_args(beta) if l1 else place + _accessor_args(key, value, beta),
            runtime_args=reader_rt,
            defines=zones,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/frame_stats_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=place
            + [int(l1_out)]
            # (with l1_out the writer does not use them: an fp32 DRAM tensor's, for the argument layout)
            + (_accessor_args(*[_empty(a.device(), [1, 1, TILE, TILE])] * 2) if l1_out else _accessor_args(a, b)),
            runtime_args=writer_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/frame_stats_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[chunk, place[0], unit_chunks],
            runtime_args=compute_rt,
            defines=zones,
            config=_compute_config([24, 26, 27]),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)


def _frame_stats_plan(device: ttnn.MeshDevice, units: int, chunks_per_unit: int, spread: bool = True) -> list[tuple]:
    """Deals the units' chunks (row-tile runs) evenly to the cores, in order. Per core `(core, segments)`, each segment
    `(unit, first chunk, chunks, finisher, slot, partials)`: `finisher` None when this core holds the unit's last
    chunk and writes A and B (`partials`: how many other cores send it partial sums), else the index into the plan of
    the core that does, which receives this core's sums in inbox `slot`. A core's sending segment (it can only be its
    last run) is moved first, so its sums are on their way early."""
    grid = device.compute_with_storage_grid_size()
    total = units * chunks_per_unit
    # At least (C - 1) / 2 chunks a core, so a unit of C chunks spans three cores at most (two inboxes).
    least = max(1, math.ceil((chunks_per_unit - 1) / 2))
    count = max(1, min(total // least, grid.x * grid.y))
    if not spread:  # whole units per core where there are enough of them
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


_alpha_programs: dict[tuple, tuple[ttnn.MeshDevice, ttnn.MeshProgramDescriptor]] = {}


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
    """`alpha_from_mean` + the head split's channel partition + `ops.rows_to_heads`, fused, for frames
    `first .. first + frames - 1` of the per-frame means `[1, 1, Fm, hidden]` fp32 (Fm <= 64). down `[hidden, 128]`,
    up `[128, C]` bf16; dt_bias, scale `[1, 1, 1, C]` fp32. With `axis`, the devices at position p along it take
    channels `p heads 128 ..` (as `_head_split`); channels past C (padded heads) get zero weights.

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
    alpha = ttnn.empty([frames, heads, 1, 128], ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    la = ttnn.empty([1, 3, 2 * TILE, heads * 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)

    key = (id(device), tuple(mean.shape), tuple(up.shape), first, frames, heads, axis, tuple(_zone_defines()))
    if key not in _alpha_programs:
        cores, core_set = _cores(device, senders + ALPHA_COLUMNS)
        xy = []
        for core in cores[senders:]:
            w = device.worker_core_from_logical_core(core)
            xy += [w.x, w.y]
        mesh = ttnn.MeshProgramDescriptor()
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        grid_x = device.compute_with_storage_grid_size().x
        # No per-core args (in eager mode those are host dispatch time on every device): the kernels take their role
        # from their grid index (`_cores` lays the cores out row-major); the rest is common args, the addresses (the
        # first five, two for the writer) set per call.
        for p, where in _mesh_positions(device, axis):
            reader_common = [0] * 5 + [math.ceil(rows / TILE), p * ALPHA_COLUMNS, math.ceil(channels / TILE)]
            writer_common = [0] * 2 + xy + [frames, first, heads]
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
                ttnn.KernelDescriptor(
                    kernel_source=f"{KERNEL_DIR}/frame_alpha_reader.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_set,
                    compile_time_args=[senders, kg, kt, grid_x] + _accessor_args(mean, down, up, dt_bias, scale),
                    runtime_args=ttnn.RuntimeArgs(),
                    common_runtime_args=reader_common,
                    defines=_zone_defines(),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{KERNEL_DIR}/frame_alpha_writer.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_set,
                    compile_time_args=[senders, grid_x] + _accessor_args(alpha, la),
                    runtime_args=ttnn.RuntimeArgs(),
                    common_runtime_args=writer_common,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{KERNEL_DIR}/frame_alpha_compute.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_set,
                    compile_time_args=[kg, senders, grid_x],
                    runtime_args=ttnn.RuntimeArgs(),
                    defines=_zone_defines(),
                    config=_compute_config([0, 5, 6, 17, 18, 24, 25], ttnn.MathFidelity.HiFi3),
                ),
            ]
            semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(2)]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
            prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
            mesh[where] = prog
        _alpha_programs[key] = (device, mesh)
    mesh = _alpha_programs[key][1]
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

    return ops._constant(device, ("bridge_sel", tuple(bounds), frames, first), make, ttnn.bfloat16)


_gather_programs: dict[tuple, tuple[ttnn.MeshDevice, ttnn.ProgramDescriptor]] = {}


def state_gather(
    prefix: ttnn.Tensor,
    suffix: ttnn.Tensor,
    la_parts: ttnn.Tensor,
    bounds,
    *,
    first: int,
    text_state: ttnn.Tensor | None = None,
    split: bool = False,
) -> ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]:
    """`ops.gather_linear_state` (bridge "alpha") fused: per query frame t and head, the prefix state just before t's
    window and the suffix state just after it (or the text state / zeros outside), each scaled along the key
    channels by its bridge `exp(sum of la over the bridge frames)`. prefix, suffix: `[F, h, 128, 128]` fp32;
    la_parts from `frame_alpha` (mean row u + first is frame u). Returns `[F, h, 128, 128]` fp32, or with `split`
    its bf16 hi and lo parts (hi = bf16(x), lo = bf16(x - hi)) as `readout_fused` takes them."""
    device = prefix.device()
    frames, heads = prefix.shape[0], prefix.shape[1]
    units = frames * heads
    grid = device.compute_with_storage_grid_size()
    assert units <= grid.x * grid.y and list(suffix.shape) == list(prefix.shape)
    sel = _bridge_selectors(device, bounds, frames, first)
    text = text_state if text_state is not None else prefix
    if split:
        state = ttnn.empty([frames, heads, 128, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        state_lo = ttnn.empty([frames, heads, 128, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    else:
        state = state_lo = _empty(device, [frames, heads, 128, 128])

    key = (id(device), tuple(prefix.shape), tuple(bounds), first, text_state is not None, split)
    if key not in _gather_programs:
        idx = ops.gather_indices(bounds, frames)
        outside = 1 if text_state is not None else 2
        cores, core_set = _cores(device, units)
        reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for u, core in enumerate(cores):
            t, h = divmod(u, heads)
            before = (0, idx["before_idx"][t]) if idx["has_before"][t] else (outside, 0)
            after = (0, idx["after_idx"][t]) if idx["has_after"][t] else (outside, 0)
            reader_rt[core.x][core.y] = [t, h, heads, *before, *after]
            writer_rt[core.x][core.y] = [u]
            compute_rt[core.x][core.y] = []
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            _cb(0, bf16, 4, core_set),  # bridge selectors
            _cb(1, bf16, 24, core_set),  # la parts
            _cb(2, f32, 4, core_set),  # state tiles, before and after
            _cb(3, f32, 8, core_set),  # bridges
            _cb(16, bf16 if split else f32, 4, core_set),  # out (hi with split)
        ]
        if split:
            cbs.append(_cb(17, bf16, 4, core_set))  # lo
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/state_gather_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=_accessor_args(sel, la_parts, prefix, suffix, text),
                runtime_args=reader_rt,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/state_gather_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(split)] + _accessor_args(state, state_lo),
                runtime_args=writer_rt,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/state_gather_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(split)],
                runtime_args=compute_rt,
                config=_compute_config([2, 3]),
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
        _gather_programs[key] = (device, prog)
    prog = _gather_programs[key][1]
    prog.kernels[0].common_runtime_args = [t.buffer_address() for t in (sel, la_parts, prefix, suffix, text)]
    prog.kernels[1].common_runtime_args = [state.buffer_address(), state_lo.buffer_address()]
    io = [sel, la_parts, prefix, suffix] + ([text_state] if text_state is not None else []) + [state]
    if split:
        io.append(state_lo)
    ttnn.generic_op(io, prog)
    return (state, state_lo) if split else state


# ---------------------------------------------------------------------------------------------- frame scan

_scan_programs: dict[tuple, tuple] = {}  # (device, program, geometry args, NoC table)


def frame_scan_split(
    transition: tuple[ttnn.Tensor, ttnn.Tensor],
    injection: ttnn.Tensor,
    *,
    text_state: ttnn.Tensor | None = None,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """`frame_scan` with one output tile per core: core (head, direction, row block, column tile) carries one tile of
    the state through the frames, the four cores of a row block exchanging their new tiles every step
    (`frame_scan2_*.cpp`). transition: the delta solve's `split_transition` parts `[F, H, 128, 128]` bf16 hi, lo;
    injection `[F, H, 128, 128]` fp32; text_state `[1, H, 128, 128]` fp32 or None. Returns the prefix and suffix
    banks, fp32. Same arithmetic as `frame_scan`."""
    t_hi, t_lo = transition
    device = injection.device()
    shape = list(injection.shape)
    frames, heads = shape[0], shape[1]
    assert shape[2:] == [128, 128] and list(t_hi.shape) == list(t_lo.shape) == shape
    assert t_hi.dtype == t_lo.dtype == ttnn.bfloat16 and injection.dtype == ttnn.float32
    has_start = text_state is not None
    updates = frames if has_start else frames - 1
    units = heads * 2 * 16
    grid = device.compute_with_storage_grid_size()
    assert units <= grid.x * grid.y, f"frame_scan_split: {units} cores needed"
    prefix, suffix = _empty(device, shape), _empty(device, shape)
    start = text_state if has_start else injection

    key = (id(device), tuple(shape), has_start)
    if key not in _scan_programs:
        # No per-core runtime args (in eager mode each core's args are host dispatch time on every device): the
        # kernels take their place from their grid index (`_cores` lays the cores out row-major).
        cores, core_set = _cores(device, units)
        noc_table = []
        for core in cores:
            w = device.worker_core_from_logical_core(core)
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
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/frame_scan2_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(has_start)] + _accessor_args(t_hi, t_lo, injection, start),
                runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/frame_scan2_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(has_start)] + _accessor_args(prefix),
                runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/frame_scan2_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(has_start), updates],
                runtime_args=ttnn.RuntimeArgs(),
                config=_compute_config([1, 2, 6]),
            ),
        ]
        semaphores = [ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
        prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
        _scan_programs[key] = (device, prog, geometry, noc_table)
    prog, geometry, noc_table = _scan_programs[key][1:]
    prog.kernels[0].common_runtime_args = [t.buffer_address() for t in (t_hi, t_lo, injection, start)] + geometry
    # The forward cores write the prefix bank, the reverse ones the suffix (the writer picks by its direction).
    prog.kernels[1].common_runtime_args = [prefix.buffer_address(), suffix.buffer_address()] + geometry + noc_table
    io = [t_hi, t_lo, injection] + ([text_state] if has_start else []) + [prefix, suffix]
    ttnn.generic_op(io, prog)
    return prefix, suffix


def frame_scan(
    transition: ttnn.Tensor, injection: ttnn.Tensor, *, text_state: ttnn.Tensor | None = None
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """`ops.bidirectional_scan` fused: `state <- state @ T[f] + J[f]` forward and in reverse over the frames from
    `text_state` `[1, H, 128, 128]` (or zero). transition, injection: `[F, H, 128, 128]` fp32 tiled. Returns the
    prefix and suffix banks, same shape. Work units are (head, direction, 32-row block of the state), spread over
    the cores."""
    device = transition.device()
    shape = list(transition.shape)
    frames, heads = shape[0], shape[1]
    assert shape[2:] == [128, 128] and list(injection.shape) == shape, f"frame_scan: {shape}, {list(injection.shape)}"
    has_start = text_state is not None
    if has_start:
        assert list(text_state.shape) == [1, heads, 128, 128] and text_state.dtype == ttnn.float32
    blocks = 128 // TILE
    prefix, suffix = _empty(device, shape), _empty(device, shape)
    start = text_state if has_start else injection

    work = _split_work(device, heads * 2 * blocks)  # unit u: head u // 8, reverse (u // 4) % 2, block u % 4
    _, core_set = _cores(device, len(work))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, first, n in work:
        reader_rt[core.x][core.y] = [
            transition.buffer_address(),
            injection.buffer_address(),
            start.buffer_address(),
            first,
            n,
            frames,
            heads,
        ]
        writer_rt[core.x][core.y] = [prefix.buffer_address(), suffix.buffer_address(), first, n, frames, heads]
        compute_rt[core.x][core.y] = [frames, n]

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(0, f32, 2, core_set),  # T
        _cb(1, f32, 2, core_set),  # J rows
        _cb(2, f32, 2, core_set),  # start rows
        _cb(6, f32, 16, core_set),  # T staging
        _cb(8, bf16, 16, core_set),  # T hi
        _cb(9, bf16, 16, core_set),  # T lo
        _cb(16, f32, 2, core_set),  # out
    ]
    for s32, s_hi, s_lo in ((7, 10, 11), (20, 21, 22)):  # state block, two sets
        cbs += [_cb(s32, f32, 4, core_set), _cb(s_hi, bf16, 4, core_set), _cb(s_lo, bf16, 4, core_set)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/frame_scan_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[int(has_start)] + _accessor_args(transition, injection, start),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/frame_scan_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=_accessor_args(prefix),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/frame_scan_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[int(has_start)],
            runtime_args=compute_rt,
            config=_compute_config([0, 1, 2, 6, 7, 20]),
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io = [transition, injection] + ([text_state] if has_start else []) + [prefix, suffix]
    ttnn.generic_op(io, program)
    return prefix, suffix


# ---------------------------------------------------------------------------------------------- features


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
    weights is an exact re-layout."""
    device = x.device()
    gh, gw = frame_size
    S, channels = gh * gw, x.shape[-1]
    rt, c_tiles, heads = math.ceil(S / TILE), channels // TILE, channels // 128
    taps = kernel * kernel
    stride = S if frame_stride is None else frame_stride
    assert stride >= S and row0 + (frames - 1) * stride + S <= x.shape[-2], "frames past the end of x"
    assert channels % 128 == 0 and x.dtype == ttnn.bfloat16 and list(weights.shape) == [taps, 1, TILE, channels]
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
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/conv_spatial_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[kernel, gh, gw, c_tiles] + _accessor_args(x, weights),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/conv_spatial_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[heads, rt] + _accessor_args(out),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/conv_spatial_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[taps],
            runtime_args=compute_rt,
            config=_compute_config([0]),
        ),
    ]
    ttnn.generic_op([x, weights, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def conv_kv_pages(sp: torch.Tensor, tm: torch.Tensor) -> torch.Tensor:
    """The fused k / v kernel's weight pages from the depthwise taps: sp `[C, 1, 5, 5]`, tm `[C, 1, 5]` ->
    `[1, 1, 32, C]` (bf16 on device), one 32 x 32 tile per 32-channel group g.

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
    12 wrapped tokens a tile row (the compute kernel's MAX_WRAP: 2 per image row start in 32 tokens)."""
    gw = frame_size[1]
    return 2 * gw + 2 <= 96 and 2 * (TILE // gw + 1) <= 12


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
    out: tuple[ttnn.Tensor, ttnn.Tensor] | None = None,
    l1: bool = False,
) -> tuple[ttnn.Tensor, ttnn.Tensor] | ConvKVL1:
    """k and v features in one launch: depthwise 5x5 spatial conv per frame (bf16 result), 5-tap temporal conv over
    the frames (both zero padded), SiLU, and for k the L2 norm over each head's 128 channels; bf16 out.

    k, v: `[1, 1, R, H 128]` bf16 tiled, frame f's S = gh gw tokens at rows `row0 + f frame_stride ..` (row0 and the
    stride multiples of 32, stride >= S). k_pages, v_pages: `conv_kv_pages` on device, `[1, 1, 32, H 128]` bf16.
    Returns `[frames, H, S, 128]` bf16 each, pad rows zero (the layout `conv_temporal_features` writes). With `l1`,
    the features stay in the L1 of the cores that computed them (`ConvKVL1`, for `frame_statistics`): no DRAM writes,
    and the statistics read them over the NoC.

    k cores: one per (head, tile row), the head's 4 channel groups (the L2 norm stays in the core). v cores: the
    rest, split over the (head, group) streams, each a run of consecutive tile rows of one group. See
    kernels/conv_kv_compute.cpp. OPENVDN_LOW_PRECISION "conv_fid3" / "conv_fid2": 3 / 2 fidelity phases a tap.
    Timing test knobs (results wrong): OPENVDN_CONVKV_DEBUG (the kernels' DEBUG bits), OPENVDN_CONVKV_ONLY=k / v (one
    kind of core alone); OPENVDN_CONVKV_PROFILE=1 builds the kernels' profiler zones."""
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
        grid = device.compute_with_storage_grid_size()
        words = frames * layout.tiles_per_frame * BF16_TILE_BYTES // 4
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        k_out = v_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([grid.x * grid.y, words]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            device,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(all_cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )
    elif out is None:
        k_out = ttnn.empty([frames, heads, S, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        v_out = ttnn.empty([frames, heads, S, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    else:
        k_out, v_out = out
        assert list(k_out.shape) == list(v_out.shape) == [frames, heads, S, 128]

    debug = int(os.environ.get("OPENVDN_CONVKV_DEBUG", "0"))
    only = os.environ.get("OPENVDN_CONVKV_ONLY", "")
    profile = os.environ.get("OPENVDN_CONVKV_PROFILE") == "1"
    phases = 2 if low_precision("conv_fid2") else 3 if low_precision("conv_fid3") else 4  # fidelity phases a tap
    # The program depends only on shapes and options; the buffer addresses are common runtime args set per call, so
    # an eager call does not rebuild the 120 cores' argument lists.
    cache_key = (id(device), tuple(k.shape), frames, frame_size, row0, frame_stride, debug, l1, only, phases, profile)
    if cache_key not in _conv_kv_programs:
        program = _conv_kv_program(
            (k, v, k_pages, v_pages, k_out, v_out),
            frames,
            frame_size,
            row0,
            frame_stride,
            layout,
            debug=debug,
            l1=l1,
            only=only,
            phases=phases,
            profile=profile,
        )
        _conv_kv_programs[cache_key] = (device, program)
    prog = _conv_kv_programs[cache_key][1]
    kinds = [kind for name, kind in (("k", (k, k_pages, k_out)), ("v", (v, v_pages, v_out))) if only in ("", name)]
    for t, (x, pages, out_t) in enumerate(kinds):
        prog.kernels[3 * t].common_runtime_args = [x.buffer_address(), pages.buffer_address()]
        prog.kernels[3 * t + 1].common_runtime_args = [out_t.buffer_address()]
    io = [k, v, k_pages, v_pages, k_out] + ([] if l1 else [v_out])
    ttnn.generic_op(io, prog)
    if l1:
        return ConvKVL1(k_out, layout, frames, heads, S)
    return k_out, v_out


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
    noc = [device.worker_core_from_logical_core(core) for core in cores]
    base, extra = divmod(rt, per_stream)
    max_rows = base + (1 if extra else 0)
    return ConvKVLayout(cores, noc, k_units, per_stream, base, extra, max_rows, max(4, max_rows))


#: conv_kv_features programs by shape and options; the device is held so its id is not reused.
_conv_kv_programs: dict[tuple, tuple[ttnn.MeshDevice, ttnn.ProgramDescriptor]] = {}


def _conv_kv_program(tensors, frames, frame_size, row0, frame_stride, layout, *, debug, l1, only, phases, profile):
    """The conv_kv_features program (runtime args without the buffer addresses, see `conv_kv_features`)."""
    k, v, k_pages, v_pages, k_out, v_out = tensors
    device = k.device()
    gh, gw = frame_size
    S = gh * gw
    channels = k.shape[-1]
    heads, rt = channels // 128, math.ceil(S / TILE)
    grid = device.compute_with_storage_grid_size()
    cores, noc, k_units = layout.cores, layout.noc, layout.k_units
    per_stream, base, extra, max_rows = layout.per_stream, layout.base, layout.extra, layout.max_rows
    n_used = len(cores)
    _, core_set = _cores(device, n_used)
    if n_used % grid.x:  # the last, partial grid row is filled right to left when it is odd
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
    # The reader (DRAM reads) runs on NoC 0, faster than NoC 1 for reads from cores spread over the grid; its halo
    # pushes use both NoCs (dynamic NoC mode), the writer NoC 1.
    read_noc, write_noc, noc_mode = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1, ttnn.NOC_MODE.DM_DYNAMIC_NOC
    defines = [("VDN_ZONES", "1")] if profile else []
    kernels = []
    for is_k, work, x, pages, out in ((True, k_work, k, k_pages, k_out), (False, v_work, v, v_pages, v_out)):
        if only and only != ("k" if is_k else "v"):
            continue
        ng = 4 if is_k else 1
        maxr = 1 if is_k else max_rows
        pu = maxr + 6  # 1 KB units per half plane: its window rows
        core_list = [cores[i] for i, *_ in work]
        kernel_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in core_list])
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
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/conv_kv_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=kernel_set,
                compile_time_args=[frames, channels // TILE, S, ng, pu, zero_unit, debug] + _accessor_args(x, pages),
                runtime_args=reader_rt,
                defines=defines,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=read_noc, noc_mode=noc_mode
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/conv_kv_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=kernel_set,
                compile_time_args=[frames, heads, rt, S, ng, debug, int(l1)] + _accessor_args(x if l1 else out),
                runtime_args=writer_rt,
                defines=defines,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=write_noc, noc_mode=noc_mode
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/conv_kv_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=kernel_set,
                compile_time_args=[frames, gw, S, int(is_k), ng, pu, maxr, zero_unit, debug, phases],
                runtime_args=compute_rt,
                defines=defines,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                ),
            ),
        ]

    def sync_cb(index: int, pages: int) -> ttnn.CBDescriptor:
        return ttnn.CBDescriptor(
            total_size=16 * pages,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=16)],
        )

    cbs = [
        _cb(1, ttnn.bfloat16, plane_tiles + 1, core_set),  # planes, ring, zero unit
        _cb(2, ttnn.bfloat16, 4, core_set),  # weight pages
        sync_cb(3, 3),  # frame slots
        sync_cb(4, 7),  # ring frames
        _cb(16, ttnn.bfloat16, 8, core_set),  # out
    ]
    # READY (0..5) and FREE (6..11) per neighbour offset, see kernels/conv_kv_reader.cpp.
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(12)]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
    return prog


def readout(
    query: ttnn.Tensor,
    state_t: list[ttnn.Tensor],
    weight_rows: ttnn.Tensor,
    out: ttnn.Tensor,
    *,
    row0: int,
    frame_stride: int,
) -> ttnn.Tensor:
    """The linear branch's readout fused: `RMSNorm(query @ state_t) * w` per (frame, head), written token-major into
    `out` `[1, 1, R, h 128]` fp32 (frame f's query rows at `row0 + f frame_stride ..`, head h's 128 columns); rows
    no frame covers are left untouched.

    query: `[F, h, Sq, 128]` bf16 tiled. state_t: the state's transpose `[F, h, 128, 128]` as bf16 hi, lo parts.
    weight_rows: `[1, 1, 32, 128]` fp32 tiled, every row the norm weight."""
    device = query.device()
    frames, heads, rows, _ = query.shape
    hi, lo = state_t
    assert rows % TILE == 0 and row0 % TILE == 0 and frame_stride % TILE == 0 and frame_stride >= rows
    assert list(hi.shape) == [frames, heads, 128, 128] and hi.dtype == lo.dtype == ttnn.bfloat16
    assert out.dtype == ttnn.float32 and out.shape[-1] == heads * 128
    assert row0 + (frames - 1) * frame_stride + rows <= out.shape[-2]
    rt = rows // TILE
    ones = _ones_tile(device)

    work = _split_work(device, frames * heads * rt)
    _, core_set = _cores(device, len(work))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, first, n in work:
        reader_rt[core.x][core.y] = [
            query.buffer_address(),
            hi.buffer_address(),
            lo.buffer_address(),
            weight_rows.buffer_address(),
            ones.buffer_address(),
            first,
            n,
            rt,
        ]
        writer_rt[core.x][core.y] = [out.buffer_address(), first, n, heads, rt, row0 // TILE, frame_stride // TILE]
        compute_rt[core.x][core.y] = [n, first, rt]

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(0, bf16, 8, core_set),  # q
        _cb(1, bf16, 16, core_set),  # state^T hi
        _cb(2, bf16, 16, core_set),  # state^T lo
        _cb(3, f32, 4, core_set),  # norm weight rows
        _cb(4, bf16, 1, core_set),  # ones
        _cb(6, f32, 4, core_set),  # q state^T
        _cb(7, f32, 1, core_set),  # row partial sums
        _cb(8, bf16, 1, core_set),  # sums hi
        _cb(9, bf16, 1, core_set),  # sums lo
        _cb(10, f32, 1, core_set),  # 1 / rms
        _cb(16, f32, 2, core_set),  # out
    ]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/readout_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=_accessor_args(query, hi, lo, weight_rows, ones),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/readout_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=_accessor_args(out),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/readout_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[],
            runtime_args=compute_rt,
            config=_compute_config([3, 6, 7, 10]),
        ),
    ]
    io = [query, hi, lo, weight_rows, ones, out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


class ReadoutPrep:
    """The readout's state-independent part (readout_prep_*.cpp): per unit (frame, head, 32 q rows) the q features
    `bf16(l2_normalize(silu(q)))` and, with `gate_rows`, the gate `bf16(sigmoid(bf16(gate_down @ Wg + b)))`, as
    `readout_fused` computes them, for `readout_fused(..., prep=...)`. Launched beside the delta solve on the cores
    it leaves free (`delta_solve(..., companion=prep)`), or alone (`launch()`).

    l1 (default): into the L1 of the cores that read each unit out (`readout_fused`'s split), slot by slot, 8 tiles a
    unit (features, gate), in one height-sharded L1 buffer on every grid core (`features` = `gate` = that buffer;
    `release()` frees it after the readout). Otherwise unit-major `[1, 1, 32 units, 128]` bf16 DRAM tensors.

    q_rows, row0, frame_stride: as `readout_fused`; frames x heads (q_rows' width / 128) groups."""

    def __init__(self, q_rows, *, frames: int, row0: int, frame_stride: int, gate_rows=None, l1: bool = True):
        assert q_rows.dtype == ttnn.bfloat16 and row0 % TILE == 0 and frame_stride % TILE == 0
        self.device = q_rows.device()
        self.q_rows, self.gate_rows = q_rows, gate_rows
        self.heads = q_rows.shape[-1] // 128
        self.rt = frame_stride // TILE
        self.row0, self.frame_stride = row0, frame_stride
        self.units = frames * self.heads * self.rt
        self.gated = gate_rows is not None
        self.l1 = l1
        if l1:
            grid = self.device.compute_with_storage_grid_size()
            total = grid.x * grid.y
            readout_cores = min(self.units, total)
            slots = -(-self.units // readout_cores)
            words = slots * 2 * 4 * BF16_TILE_BYTES // 4
            all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
            self.buffer = ttnn.allocate_tensor_on_device(
                ttnn.Shape([total, words]),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                self.device,
                ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(all_cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )
            cores, _ = _cores(self.device, readout_cores)
            table = []
            for c in cores:
                xy = self.device.worker_core_from_logical_core(c)
                table.append(xy.x | (xy.y << 8))
            self.features, self.gate = self.buffer, (self.buffer if self.gated else None)
            l1_common = [self.buffer.buffer_address(), self.units, readout_cores] + table
        else:
            shape = [1, 1, self.units * TILE, 128]
            self.features = ttnn.empty(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
            self.gate = (
                ttnn.empty(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
                if self.gated
                else None
            )
            l1_common = []
        self.key = (
            "readout_prep", self.units, self.heads, self.rt, self.gated, l1, VDN_SFPU_TAG, tuple(_zone_defines()),
        )  # fmt: skip
        down, wg, bg = gate_rows if self.gated else (q_rows, q_rows, q_rows)
        self.io = [q_rows] + ([down, wg, bg] if self.gated else []) + [self.features]
        if self.gated and not l1:
            self.io.append(self.gate)
        self._reader_common = [
            q_rows.buffer_address(), down.buffer_address(), wg.buffer_address(), bg.buffer_address(),
            self.heads, self.rt, row0 // TILE, frame_stride // TILE,
        ]  # fmt: skip
        self._writer_common = [self.features.buffer_address(), (self.gate or self.features).buffer_address()]
        self._writer_common += l1_common

    def program(self, device, first_core: int) -> tuple[list, list]:
        """Kernels and circular buffers on the grid's cores from `first_core` (row-major) to the last."""
        grid = device.compute_with_storage_grid_size()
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
        cbs = [_cb(0, bf16, 8, core_set), _cb(5, bf16, 8, core_set)]  # q, q features: 2 units each
        if self.gated:
            cbs += [
                _cb(7, bf16, 8, core_set),  # gate
                _cb(10, bf16, 8, core_set),  # gate_down rows
                _cb(11, bf16, 32, core_set),  # gate_up weight, both heads
                _cb(12, bf16, 8, core_set),  # gate_up bias tiles
            ]
        config = _compute_config([])
        config.dst_full_sync_en = True
        down, wg, bg = self.gate_rows if self.gated else (self.q_rows,) * 3
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/readout_prep_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(self.gated)] + _accessor_args(self.q_rows, down, wg, bg),
                runtime_args=dm_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/readout_prep_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(self.gated), int(self.l1)] + _accessor_args(self.features, self.gate or self.features),
                runtime_args=dm_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/readout_prep_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[int(self.gated), 0, VDN_SFPU_TAG],
                runtime_args=compute_rt,
                defines=_zone_defines(),
                config=config,
            ),
        ]
        kernels[0].common_runtime_args = list(self._reader_common)
        kernels[1].common_runtime_args = list(self._writer_common)
        return kernels, cbs

    def update(self, prog, first_kernel: int) -> None:
        """This call's buffer addresses into `program`'s kernels (reader, writer, compute from `first_kernel`)."""
        prog.kernels[first_kernel].common_runtime_args = list(self._reader_common)
        prog.kernels[first_kernel + 1].common_runtime_args = list(self._writer_common)

    def release(self) -> None:
        """Frees the L1 buffer (after the readout)."""
        if self.l1:
            ttnn.deallocate(self.buffer)

    def launch(self, first_core: int = 0) -> None:
        """Alone, on the grid's cores from `first_core` on."""
        kernels, cbs = self.program(self.device, first_core)
        ttnn.generic_op(self.io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def readout_fused(
    q_rows: ttnn.Tensor,
    state: ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor],
    weight_rows: ttnn.Tensor,
    out: ttnn.Tensor,
    *,
    row0: int,
    frame_stride: int,
    gate: ttnn.Tensor | None = None,
    gate_rows: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor] | None = None,
    prep: ReadoutPrep | None = None,
) -> ttnn.Tensor:
    """The readout from the raw q rows, one launch: per (frame, head) and 32-row block, the q features
    `bf16(l2_normalize(silu(q)))`, then `RMSNorm(q^ @ state^T) * w`, written token-major into `out` like `readout`.

    q_rows: `[1, 1, R, h 128]` bf16 tiled, frame f's `frame_stride` rows from `row0 + f frame_stride` (whole slots,
    read in place). state: `[F, h, 128, 128]` fp32 tiled (split into bf16 hi / lo in the kernel), or its
    `(hi, lo)` bf16 parts (`state_gather(split=True)`). weight_rows: `[1, 1, 32, 128]` fp32 tiled, every row the
    norm weight. out: `[1, 1, R, h 128]`, fp32, or bf16 when gated.
    gate: the output gate `[1, 1, R, h 128]` bf16 (q's rows and columns); `out` holds `bf16(readout * gate)`.
    gate_rows: `(gate_down rows [1, 1, R, 128], gate_up weight [128, h 128], bias [1, h 128])` bf16, instead of
    `gate`: the kernel computes the gate `sigmoid(gate_up(gate_down))` itself, rounded as the reference's bf16 ops.
    SiLU and sigmoid are vdn_sfpu.h's (errors below 1/100 bf16 ulp before the bf16 roundings, test_sfpu_exhaustive).
    prep: the q features and gate already computed (`ReadoutPrep`, for these q rows and gate_rows): only
    q^ . state^T, the RMSNorm and the gate multiply are left; same results bit for bit."""
    device = q_rows.device()
    pre_split = isinstance(state, (tuple, list))
    state, state_lo = state if pre_split else (state, state)
    frames, heads = state.shape[0], state.shape[1]
    assert list(state.shape)[2:] == [128, 128] and state.dtype == (ttnn.bfloat16 if pre_split else ttnn.float32)
    assert q_rows.dtype == ttnn.bfloat16 and q_rows.shape[-1] == heads * 128
    assert gate is None or gate_rows is None
    gate_kind = 0 if gate is None and gate_rows is None else 1 if gate is not None else 2
    if gate_rows is not None:
        gate = gate_rows[0]
        assert list(gate_rows[1].shape) == [128, heads * 128] and gate.shape[-1] == 128
    assert out.dtype == (ttnn.float32 if gate is None else ttnn.bfloat16)
    assert list(out.shape)[-2:] == list(q_rows.shape)[-2:]
    if gate is not None:
        assert gate.dtype == ttnn.bfloat16 and gate.shape[-2] == q_rows.shape[-2]
        assert gate_kind == 2 or gate.shape[-1] == q_rows.shape[-1]
    assert row0 % TILE == 0 and frame_stride % TILE == 0
    assert row0 + frames * frame_stride <= q_rows.shape[-2], "frames past the end of q"
    rt = frame_stride // TILE
    features = 0 if prep is None else 2 if prep.l1 else 1
    if features:
        assert (prep.units, prep.gated) == (frames * heads * rt, gate_kind == 2), "prep for other rows"
        q_src, gate, gate_rows, gate_kind = prep.features, prep.gate, None, 1 if prep.gated else 0
    else:
        q_src = q_rows

    work = _split_work(device, frames * heads * rt)
    _, core_set = _cores(device, len(work))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, first, n in work:
        reader_rt[core.x][core.y] = [
            q_src.buffer_address(),
            state.buffer_address(),
            weight_rows.buffer_address(),
            first,
            n,
            heads,
            rt,
            row0 // TILE,
            frame_stride // TILE,
            0 if gate is None else gate.buffer_address(),
            0 if gate_rows is None else gate_rows[1].buffer_address(),
            0 if gate_rows is None else gate_rows[2].buffer_address(),
            state_lo.buffer_address(),
        ]
        writer_rt[core.x][core.y] = [out.buffer_address(), first, n, heads, rt, row0 // TILE, frame_stride // TILE]
        compute_rt[core.x][core.y] = [n, first, rt, heads]

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(2, f32, 1, core_set),  # w face
        _cb(3, bf16, 16, core_set),  # state hi
        _cb(4, bf16, 16, core_set),  # state lo
        _cb(5, bf16, 8 if features else 4, core_set),  # q features (read: 2 units)
        _cb(6, f32, 4, core_set),  # norm weight rows (reader scratch)
        _cb(16, out.dtype, 8, core_set),  # out, 2 units
    ]
    if not features:
        cbs.append(_cb(0, bf16, 8, core_set))  # raw q, 2 units
    if not pre_split:
        cbs.append(_cb(1, f32, 16, core_set))  # state, fp32
    if gate_kind == 1:
        cbs.append(_cb(7, bf16, 8, core_set))  # gate, with q
    if gate_kind == 2:
        cbs += [
            _cb(7, bf16, 4, core_set),  # gate
            _cb(10, bf16, 8, core_set),  # gate_down rows
            _cb(11, bf16, 32, core_set),  # gate_up weight, both heads
            _cb(12, bf16, 8, core_set),  # gate_up bias tiles
        ]
    config = _compute_config([1, 2])  # fp32 state and w face unpacked to DST
    config.dst_full_sync_en = True
    zone_defines = _zone_defines()
    gate_args = q_rows if gate is None else gate
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/readout_fused_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[gate_kind, int(pre_split), features]
            + _accessor_args(q_src, state, weight_rows, gate_args)
            + _accessor_args(*((q_rows, q_rows) if gate_rows is None else gate_rows[1:]))
            + _accessor_args(state_lo),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/readout_fused_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=_accessor_args(out),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/readout_fused_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[gate_kind, int(pre_split), VDN_SFPU_TAG, int(features != 0)],
            runtime_args=compute_rt,
            defines=zone_defines,
            config=config,
        ),
    ]
    io = [q_src, state] + ([state_lo] if pre_split else []) + [weight_rows] + ([] if gate is None else [gate])
    io += list((gate_rows or ())[1:]) + [out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def copy_rows(src: ttnn.Tensor, dst: ttnn.Tensor, row0: int = 0, *, row_tiles: ttnn.Tensor | None = None) -> ttnn.Tensor:
    """Writes src `[1, H, R, W]` into rows `[row0, row0 + R)` of dst `[1, H, Rd, W]` in place (tiled, same dtype,
    row0 and R multiples of 32). Returns dst. `row_tiles`: instead of row0, a uint32 row-major `[1, 1, 1, 8]` tensor
    whose first word is `row0 / 32`, read on device (it may differ per device of a mesh; the caller checks it is in
    range)."""
    device = src.device()
    _, heads, rows, width = src.shape
    assert dst.shape[1] == heads and dst.shape[3] == width and src.dtype == dst.dtype
    assert rows % TILE == 0 and row0 % TILE == 0 and row0 + rows <= dst.shape[2]
    offset = src if row_tiles is None else row_tiles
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
            row0 // TILE,
            offset.buffer_address(),
        ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=f"{KERNEL_DIR}/copy_rows.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=[int(row_tiles is not None)] + _accessor_args(src, dst, offset),
        runtime_args=runtime,
        config=ttnn.ReaderConfigDescriptor(),
    )
    cbs = [_cb(0, src.dtype, 8, core_set)]
    io = [src, dst]
    if row_tiles is not None:
        page = 32  # [1, 1, 1, 8] uint32, one row-major page
        cbs.append(
            ttnn.CBDescriptor(
                total_size=page,
                core_ranges=core_set,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=page)],
            )
        )
        io = [src, row_tiles, dst]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs))
    return dst


def _ones_tile(device: ttnn.MeshDevice) -> ttnn.Tensor:
    return ops._constant(device, ("ones_tile",), lambda: torch.ones(1, 1, TILE, TILE), ttnn.bfloat16)


def conv_temporal_features(
    y: ttnn.Tensor,
    weights: ttnn.Tensor | None,
    *,
    l2: bool,
    rows: tuple[int, int, int, int] | None = None,
) -> ttnn.Tensor:
    """`prepare_linear_features` after the spatial conv, in the head layout: the 5-tap temporal conv over frames
    (zero padded; skipped when `weights` is None), SiLU, the L2 norm over each head's 128 channels when `l2`, bf16.

    y: `[F, H, S, 128]` fp32 tiled (`conv_spatial`). weights: `[5, 1, 32, H 128]` fp32 tiled, rows the channel
    weights. Returns `[F, H, S, 128]` bf16 tiled.

    `rows = (frames, S, row0, frame_stride)` (no temporal taps): y is instead token-major `[1, 1, R, H 128]` (bf16 or
    fp32) with frame f's S rows from `row0 + f frame_stride`, all multiples of 32, read in place."""
    device = y.device()
    if rows is not None:
        assert weights is None
        frames, S, row0, stride = rows
        heads = y.shape[-1] // 128
        assert S % TILE == 0 and row0 % TILE == 0 and stride % TILE == 0
        assert row0 + (frames - 1) * stride + S <= y.shape[-2], "frames past the end of y"
    else:
        frames, heads, S, _ = y.shape
        row0 = stride = 0
    rt, c_tiles = math.ceil(S / TILE), heads * 128 // TILE
    temporal = weights is not None
    if temporal:
        assert list(weights.shape) == [5, 1, TILE, heads * 128]
    ones = _ones_tile(device)
    w = weights if temporal else ones
    out = ttnn.empty([frames, heads, S, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)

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
            row0 // TILE,
            stride // TILE,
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
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/conv_temporal_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=flags + [int(rows is not None)] + _accessor_args(y, w, ones),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/conv_temporal_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=_accessor_args(out),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/conv_temporal_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=flags,
            runtime_args=compute_rt,
            config=_compute_config(([0] if y.dtype == f32 else []) + [1, 3, 6, 7]),
        ),
    ]
    ttnn.generic_op([y, w, ones, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


def sfpu_probe(a: ttnn.Tensor, b: ttnn.Tensor | None, mode: int) -> ttnn.Tensor:
    """Test hook for the SFPU routines of vdn_sfpu.h (sfpu_probe_compute.cpp), one core: per fp32 tile of `a` (and
    `b`), mode 0 library SiLU, 1 vdn SiLU, 2 library sigmoid (bf16 arithmetic), 3 vdn sigmoid (bf16), 4 vdn bf16(a b),
    5 library mul_binary_tile + typecast_tile, 6 vdn sigmoid unrounded. Returns fp32 tiles like `a`."""
    device = a.device()
    tiles = math.prod(list(a.shape)) // (TILE * TILE)
    b = a if b is None else b
    out = _empty(device, list(a.shape))
    _, core_set = _cores(device, 1)
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    reader_rt[0][0] = [a.buffer_address(), b.buffer_address(), tiles]
    writer_rt[0][0] = [out.buffer_address(), tiles]
    compute_rt[0][0] = [tiles]
    binary = int(mode in (4, 5))
    f32 = ttnn.float32
    cbs = [_cb(0, f32, 2, core_set), _cb(1, f32, 2, core_set), _cb(16, f32, 2, core_set)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/sfpu_probe_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[1, binary] + _accessor_args(a, b),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/sfpu_probe_dm.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[0, binary] + _accessor_args(out, out),  # one file: both branches compile
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/sfpu_probe_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[mode, VDN_SFPU_TAG],
            runtime_args=compute_rt,
            config=_compute_config([0, 1]),
        ),
    ]
    ttnn.generic_op([a, b, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out
