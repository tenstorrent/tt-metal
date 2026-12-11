# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN fused device kernels for the linear branch (stage 4), run through `ttnn.generic_op`. The kernel sources are
in `kernels/` and compile at first use like any ttnn kernel; nothing in ttnn is rebuilt.

`delta_solve`: `vdn_factor_apply` (`linear_ops_openvdn`) as one kernel, one 128x128 matrix pair per core.

Precision is that of the composites they replace: fp32 operands split into bf16 hi/lo parts for every matmul,
accumulated in fp32 DST at HiFi4; sums and scalings in fp32 on the SFPU; fp32 tiles enter DST unpacked (exact).
"""

from __future__ import annotations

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


def enabled(name: str) -> bool:
    """`OPENVDN_KERNELS` (comma list, default all) selects which fused kernels replace their composites."""
    selected = os.environ.get("OPENVDN_KERNELS", "solve,scan,conv,convkv,readout")
    return name in {s.strip() for s in selected.split(",")}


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


def _compute_config(unpack_to_dest: list[int]) -> ttnn.ComputeConfigDescriptor:
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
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
) -> tuple[ttnn.Tensor | None, ttnn.Tensor]:
    """`vdn_factor_apply(alpha, a, b)` fused: `inv = (I + a)^-1`, returns `(Diag(alpha) inv, b inv)`.

    a, b: `[..., 128, 128]` fp32 tiled, interleaved. alpha_rows: `[..., 1, 128]` fp32 tiled (`ops.rows_to_heads`), or
    None (no transition). Eigenvalues of `I + a` must lie in `[1, max_eig]`. `iterations` overrides the
    Newton-Schulz count (tests)."""
    device = a.device()
    shape = list(a.shape)
    assert shape[-2:] == [128, 128] and list(b.shape) == shape, f"delta_solve: a {shape}, b {list(b.shape)}"
    assert a.dtype == ttnn.float32 and b.dtype == ttnn.float32
    units = math.prod(shape[:-2])
    has_alpha = alpha_rows is not None
    if has_alpha:
        assert list(alpha_rows.shape) == shape[:-2] + [1, 128] and alpha_rows.dtype == ttnn.float32

    c, default_iterations = solve_start(max_eig)
    iterations = default_iterations if iterations is None else iterations
    constants = _solve_constants(device, c)
    injection = _empty(device, shape)
    transition = _empty(device, shape) if has_alpha else injection
    alpha = alpha_rows if has_alpha else constants

    work = _split_work(device, units)
    _, cores = _cores(device, len(work))
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, first, n in work:
        reader_rt[core.x][core.y] = [
            a.buffer_address(),
            b.buffer_address(),
            alpha.buffer_address(),
            constants.buffer_address(),
            first,
            n,
        ]
        writer_rt[core.x][core.y] = [transition.buffer_address(), injection.buffer_address(), first, n]
        compute_rt[core.x][core.y] = [n]

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(0, f32, 2, cores),  # a
        _cb(1, f32, 2, cores),  # b
        _cb(2, f32, 4, cores),  # alpha, column broadcast
        _cb(3, f32, 3, cores),  # constants
        _cb(4, f32, 1, cores),  # reader scratch
        _cb(6, f32, 16, cores),  # fp32 staging
        _cb(8, bf16, 16, cores),  # M hi
        _cb(9, bf16, 16, cores),  # M lo
        _cb(12, bf16, 16, cores),  # E hi
        _cb(13, bf16, 16, cores),  # E lo
        _cb(14, bf16, 16, cores),  # B hi
        _cb(15, bf16, 16, cores),  # B lo
        _cb(16, f32, 2, cores),  # transition out
        _cb(17, f32, 2, cores),  # injection out
    ]
    for x32, x_hi, x_lo in ((7, 10, 11), (20, 21, 22)):  # X, two sets
        cbs += [_cb(x32, f32, 16, cores), _cb(x_hi, bf16, 16, cores), _cb(x_lo, bf16, 16, cores)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/delta_solve_reader.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(has_alpha)] + _accessor_args(a, b, alpha, constants),
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/delta_solve_writer.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[int(has_alpha)] + _accessor_args(transition, injection),
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KERNEL_DIR}/delta_solve_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[iterations, int(has_alpha)],
            runtime_args=compute_rt,
            config=_compute_config([0, 1, 2, 3, 6, 7, 20]),
        ),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io = [a, b, alpha, constants] + ([transition] if has_alpha else []) + [injection]
    ttnn.generic_op(io, program)
    return (transition if has_alpha else None), injection


# ---------------------------------------------------------------------------------------------- frame scan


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
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """k and v features in one launch: depthwise 5x5 spatial conv per frame (bf16 result), 5-tap temporal conv over
    the frames (both zero padded), SiLU, and for k the L2 norm over each head's 128 channels; bf16 out.

    k, v: `[1, 1, R, H 128]` bf16 tiled, frame f's S = gh gw tokens at rows `row0 + f frame_stride ..` (row0 and the
    stride multiples of 32, stride >= S). k_pages, v_pages: `conv_kv_pages` on device, `[1, 1, 32, H 128]` bf16.
    Returns `[frames, H, S, 128]` bf16 each, pad rows zero (the layout `conv_temporal_features` writes).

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
    assert list(k_pages.shape) == [1, 1, TILE, channels] and 2 * gw + 2 <= 96, "the window reaches 96 tokens"
    grid = device.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    k_units = heads * rt
    streams = heads * 4
    per_stream = (n_cores - k_units) // streams
    assert per_stream >= 1 and math.ceil(rt / per_stream) <= 5, f"{n_cores} cores are too few for {heads} heads"
    # Cores in snake order (rows alternately left to right and right to left), so a stream's consecutive cores, which
    # exchange halos, are next to each other on the NoC, also across grid rows.
    n_used = k_units + streams * per_stream
    cores = [ttnn.CoreCoord(x if y % 2 == 0 else grid.x - 1 - x, y) for y in range(grid.y) for x in range(grid.x)]
    cores = cores[:n_used]
    _, core_set = _cores(device, n_used)
    if n_used % grid.x:  # the last, partial grid row is filled right to left when it is odd
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in cores])
    noc = [device.worker_core_from_logical_core(core) for core in cores]
    if out is None:
        k_out = ttnn.empty([frames, heads, S, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        v_out = ttnn.empty([frames, heads, S, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    else:
        k_out, v_out = out
        assert list(k_out.shape) == list(v_out.shape) == [frames, heads, S, 128]

    # (core index, head, first group, first row, rows) per core, by stream in core order.
    k_work = [(h * rt + c, h, 0, c, 1) for h in range(heads) for c in range(rt)]
    v_work = []
    base, extra = divmod(rt, per_stream)
    for s in range(streams):
        first = 0
        for j in range(per_stream):
            n = base + (1 if j < extra else 0)
            v_work.append((k_units + s * per_stream + j, s // 4, s % 4, first, n))
            first += n
    max_rows = base + (1 if extra else 0)
    # OPENVDN_CONVKV=1: SFPU and packs on the FPU's thread (conv_kv_compute.cpp); 2 (default): on TRISC2
    # (conv_kv2_compute.cpp), overlapped with the FPU.
    compute_source = "conv_kv_compute.cpp" if os.environ.get("OPENVDN_CONVKV", "2") == "1" else "conv_kv2_compute.cpp"
    # Wrapped rows: 0 left as read (debug), 1 ZeroWrite UNPACR, 2 a row of the zero unit.
    mask = int(os.environ.get("OPENVDN_CONVKV_MASK", "2"))
    debug = int(os.environ.get("OPENVDN_CONVKV_DEBUG", "0"))  # timing experiments, see the kernels
    # Planes CB: planes (3 slots x NG groups x 2 halves x PU units of 4 KB) + the ring (6 frames x MAXR x NG tiles of
    # 2 KB), sized for the larger of the two kinds of core, + the k stage of v2 (2 x 4 tiles), + one zero unit.
    plane_tiles = max(
        3 * ng * 2 * pu * 2 + 7 * maxr * ng for ng, pu, maxr in ((4, 2, 1), (1, math.ceil((max_rows + 6) / 4), max_rows))
    )
    zero_unit = (plane_tiles + 8) // 2
    cb_units = zero_unit + 1

    kernels = []
    for is_k, work, x, pages, out in ((True, k_work, k, k_pages, k_out), (False, v_work, v, v_pages, v_out)):
        ng = 4 if is_k else 1
        maxr = 1 if is_k else max_rows
        pu = math.ceil((maxr + 6) / 4)  # 4 KB units per half plane: maxr + 6 tile rows of 1 KB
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
            args = [x.buffer_address(), pages.buffer_address(), h, g0, a, n, row0 // TILE, frame_stride // TILE]
            args.append(len(nbs))
            for d, j, aj, nj in nbs:
                args += [d & 0xFFFFFFFF, noc[j].x, noc[j].y, aj, nj]
            reader_rt[core.x][core.y] = args
            writer_rt[core.x][core.y] = [out.buffer_address(), h, g0, a, n]
            compute_rt[core.x][core.y] = [a, n]
        kernels += [
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/conv_kv_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=kernel_set,
                compile_time_args=[frames, channels // TILE, S, ng, pu, cb_units, debug] + _accessor_args(x, pages),
                runtime_args=reader_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/conv_kv_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=kernel_set,
                compile_time_args=[frames, heads, rt, S, ng, debug] + _accessor_args(out),
                runtime_args=writer_rt,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/{compute_source}",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=kernel_set,
                compile_time_args=[frames, gw, S, int(is_k), ng, pu, maxr, mask, zero_unit, debug],
                runtime_args=compute_rt,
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
        _cb(1, ttnn.bfloat16, 2 * cb_units, core_set),
        _cb(2, ttnn.bfloat16, 6, core_set),  # weight pages + v2's two 1 / norm tiles
        sync_cb(3, 3),  # frame slots
        sync_cb(4, 7),  # ring frames (v1 uses 6)
        sync_cb(5, 2),  # v2: k stage
        _cb(16, ttnn.bfloat16, 8, core_set),  # out
    ]
    # Ready (0..5) and done (6..11) per neighbour offset, see kernels/conv_kv_reader.cpp.
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(12)]
    io = [k, v, k_pages, v_pages, k_out, v_out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs))
    return k_out, v_out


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
