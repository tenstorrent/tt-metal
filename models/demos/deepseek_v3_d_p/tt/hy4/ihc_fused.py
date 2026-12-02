# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""An iHC site of the Hy4 prefill stack in fewer programs (the switch ``HY4_PF_FUSE``, off by default).

A site today (``models/experimental/hy4_preview/tt/ihc.py`` ``TtIHCWrap`` through ``tt_prefill_block.py`` ``_ihc_pre`` /
``_ihc_post``) is 48 programs a chip, 19 of them slices: the projection and its hidden-axis reduce (18), the
parametrization (5), the mix ``y = sum_i pre_i * x_i`` (13) and its cast to bf16 (1), the cast of the sublayer's output
back (1) and ``new_j = x_j + post_j * h`` (10). With ``ihc`` in the switch the last four are THREE chip-local programs:

    broadcast(g)   [1, 1, T, 2n] fp32 -> G [1, 1, T, 2n * 32] fp32: every coefficient in all 32 columns of a tile of
                   its own. It is the software column broadcast the stock fp32 multiply and addcmul do in their readers
                   on Blackhole (a tile filled from its first column), once for the site instead of once a program.
    mix(x, G)      [1, 1, T, n C] fp32 -> [1, 1, T, C] bf16                   (13 + 1 programs -> 1)
    post(x, h, G)  [1, 1, T, n C] fp32, [1, 1, T, C] bf16 -> [1, 1, T, n C] fp32   (1 + 10 programs -> 1; the slice of
                                                                                    g's post columns goes)

and with ``coef`` everything between the hidden-axis all-gather and the coefficients is ONE:

    coefficients(wrap, x)   the projection's matmul, sum of squares, concat and all-gather as they are (4 programs and
                            the fabric round), then the sum over the gathered copies, the RMS scaling and the
                            parametrization in one program ([1, tp, T, 2n + 1] -> g [1, 1, T, 2n]: 17 programs -> 1)

So a site is 9 programs with both (4 + the all-gather + coefficients + broadcast + mix + post) instead of 48.

Kernels (``kernels/``): ``ihc_bcast.cpp`` (one data-movement processor a core); ``ihc_site_reader.cpp`` ->
``ihc_mix_compute.cpp`` | ``ihc_post_compute.cpp`` -> ``ihc_site_writer.cpp``; ``ihc_coef_reader.cpp`` ->
``ihc_coef_compute.cpp`` <-> ``ihc_coef_writer.cpp``. No fabric, no semaphore, nothing a core waits for from another
core. The compute kernels run the op chain's own tile operations on the chain's operands in the chain's order
(``mul_binary_tile``, ``addcmul_tile``, ``typecast_tile``, ``add_binary_tile``, ``rsqrt_tile``, ``sigmoid_tile``; fp32
operands unpacked to DEST), and every broadcast is a copy of 32-bit words, so the values are the chain's bit for bit
(``tests/hy4/test_hy4_ihc_fused.py`` compares them). ``unary_bcast`` is NOT used: binary_ng does not use it for fp32
on Blackhole either, and its bf16-into-fp32 form is the one that tree says hangs there.

The mix and the write-back are cut in UNITS (tile row, tile column of a stream); core k of the grid takes the units
``[k U / N, (k + 1) U / N)``. The broadcast's unit is (tile row, coefficient), the coefficient program's a tile row.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
F32_TILE_BYTES, BF16_TILE_BYTES = 4096, 2048
CB_X, CB_COEF, CB_H, CB_SCRATCH, CB_OUT = 0, 1, 2, 3, 16  # (mix, post, broadcast)
CB_PARTS, CB_SS, CB_CONST, CB_MID, CB_RSQ, CB_BC = 0, 1, 2, 24, 25, 26  # (the coefficient program's; CB_OUT as above)
CONST_TILES = 6  # c1 | norm_eps | scale | base | gain | eps (kernels/ihc_coef_compute.cpp K_*)
NAMES = frozenset({"ihc", "coef"})

_override = None  # (a test's: the set in force whatever the environment says)


def fuse() -> frozenset:
    """The fusions in force: the names of ``HY4_PF_FUSE`` joined by commas (empty = the stack as it was).

    ``ihc``: an iHC site's mix and its write-back as one program each behind one broadcast of the coefficients;
    ``coef``: its coefficients behind the hidden-axis all-gather as one program. Each works without the other.
    """
    if _override is not None:
        return _override
    names = frozenset(v for v in os.environ.get("HY4_PF_FUSE", "").split(",") if v)
    assert names <= NAMES, f"HY4_PF_FUSE: {sorted(names - NAMES)} not in {sorted(NAMES)}"
    return names


def set_override(names) -> None:
    global _override
    _override = None if names is None else frozenset(names)


def _run(io, program):
    if MOCK:
        ttnn.experimental.prepare_generic_op(io, program)
    else:
        ttnn.generic_op(io, program)


def _dram_tiles(*tensors):
    """The kernels address pages as DRAM-interleaved tiles: (bank page % 8, offset (page / 8) * tile)."""
    for t in tensors:
        mc = t.memory_config()
        assert t.layout == ttnn.TILE_LAYOUT, t.layout
        assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, mc


def _cores(device, units: int):
    """A contiguous block of cores from the grid's corner for ``units`` units and its runtime arguments: core k of the
    block takes the units ``[k U / N, (k + 1) U / N)`` (one a core where the block holds that many; the whole grid
    when there are more units than cores)."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    if units <= gx:
        nx, ny = units, 1
    else:
        nx, ny = gx, min(gy, -(-units // gx))
    cores_n = nx * ny
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    rt = ttnn.RuntimeArgs()
    for y in range(ny):
        for x in range(nx):
            k = y * nx + x
            rt[x][y] = [k * units // cores_n, (k + 1) * units // cores_n]
    return cores, rt


def _cb(cores, index, fmt, page, pages):
    return ttnn.CBDescriptor(
        total_size=page * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
    )


def _compute_config(fp32_buffers):
    """HiFi4, a Float32 DEST, every fp32 input buffer unpacked straight to DEST: the stock fp32 element-wise ops'."""
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in fp32_buffers:
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    return config


_DM = ttnn.DataMovementConfigDescriptor


def _reader_config():
    return _DM(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)


def _writer_config():
    return _DM(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)


# ------------------------------------------------------------------------------------------------- broadcast
def broadcast(g):
    """g ``[1, 1, T, K]`` fp32 (K <= 16 columns in one tile a tile row) -> G ``[1, 1, T, K * 32]`` fp32: tile (r, q)
    holds column q of g's tile row r in every column."""
    T, K = int(g.shape[-2]), int(g.shape[-1])
    assert g.dtype == ttnn.float32 and T % ttnn.TILE_SIZE == 0 and K <= 16, (g.dtype, g.shape)
    _dram_tiles(g)
    device = g.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, K * ttnn.TILE_SIZE]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    cores, rt = _cores(device, (T // ttnn.TILE_SIZE) * K)
    # one kernel a data-movement processor: half 0 = rows 0 .. 15 of every tile, half 1 = rows 16 .. 31
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "ihc_bcast.cpp"),
            core_ranges=cores,
            compile_time_args=[CB_SCRATCH, K, half],
            runtime_args=rt,
            common_runtime_args=[g.buffer_address(), out.buffer_address()],
            config=_DM(processor=processor, noc=noc),
        )
        for half, processor, noc in (
            (0, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            (1, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
        )
    ]
    scratch = 2 * F32_TILE_BYTES + 64  # per half: g's face of the row, the face being filled (1 KB each)
    cbs = [_cb(cores, CB_SCRATCH, ttnn.uint32, scratch, 1)]
    _run([g, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out


# ------------------------------------------------------------------------------------------------- mix, post
def _site_program(x, G, h, out, n: int, col0: int, compute_source: str):
    """reader | compute | writer for the units of x: ``h`` None = the mix (one bf16 tile a unit out), else the
    write-back (n fp32 tiles a unit out). G: the broadcast coefficients; the program takes its tiles col0 .. col0 + n.
    """
    T, width = int(x.shape[-2]), int(x.shape[-1])
    K = int(G.shape[-1]) // ttnn.TILE_SIZE
    assert x.dtype == ttnn.float32 and G.dtype == ttnn.float32, (x.dtype, G.dtype)
    assert int(G.shape[-2]) == T and int(G.shape[-1]) % ttnn.TILE_SIZE == 0 and col0 + n <= K, (G.shape, x.shape, col0)
    assert T % ttnn.TILE_SIZE == 0 and width % (n * ttnn.TILE_SIZE) == 0, (T, width, n)
    post = h is not None
    if post:
        assert h.dtype == ttnn.bfloat16 and int(h.shape[-2]) == T and int(h.shape[-1]) == width // n, (h.dtype, h.shape)
    _dram_tiles(x, G, *([h] if post else []))
    ct = width // n // ttnn.TILE_SIZE  # tiles of a stream in a tile row
    cores, rt = _cores(x.device(), (T // ttnn.TILE_SIZE) * ct)
    m = n if post else 1  # output tiles a unit
    out_tile = F32_TILE_BYTES if post else BF16_TILE_BYTES
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ihc_site_reader.cpp"),
        core_ranges=cores,
        compile_time_args=[CB_X, CB_COEF, CB_H, n, ct, col0, K, int(post)],
        runtime_args=rt,
        common_runtime_args=[x.buffer_address(), G.buffer_address(), h.buffer_address() if post else 0],
        config=_reader_config(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / compute_source),
        core_ranges=cores,
        compile_time_args=[CB_X, CB_COEF, CB_OUT, n, ct] + ([CB_H] if post else []),
        runtime_args=rt,
        config=_compute_config((CB_X, CB_COEF)),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ihc_site_writer.cpp"),
        core_ranges=cores,
        compile_time_args=[CB_OUT, out_tile, m, ct],
        runtime_args=rt,
        common_runtime_args=[out.buffer_address()],
        config=_writer_config(),
    )
    cbs = [
        _cb(cores, CB_X, ttnn.float32, F32_TILE_BYTES, 4 * n),  # four units of stream tiles (pushes and pops of n)
        _cb(cores, CB_COEF, ttnn.float32, F32_TILE_BYTES, 2 * n),  # two tile rows' coefficient tiles
        _cb(cores, CB_OUT, ttnn.float32 if post else ttnn.bfloat16, out_tile, 4 * m if post else 8),
    ]
    if post:
        cbs.append(_cb(cores, CB_H, ttnn.bfloat16, BF16_TILE_BYTES, 4))
    io = [x, G] + ([h] if post else []) + [out]
    _run(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return out


def mix(x, G, n: int):
    """hc_pre's mix and its cast in one program: ``sum_i g[:, i] * x_i`` as bf16 ``[1, 1, T, C]``.
    x: the packed streams ``[1, 1, T, n C]`` fp32; G: ``broadcast`` of the site's coefficients (pre | post)."""
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, int(x.shape[-2]), int(x.shape[-1]) // n]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        x.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    return _site_program(x, G, None, out, n, 0, "ihc_mix_compute.cpp")


def post(x, h, G, n: int):
    """hc_post with the cast of the sublayer's output in one program: stream j of the result is
    ``x_j + g[:, n + j] * h`` (fp32). x: the packed streams; h: the sublayer's output ``[1, 1, T, C]`` bf16."""
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG
    )
    return _site_program(x, G, h, out, n, n, "ihc_post_compute.cpp")


# ------------------------------------------------------------------------------------------------- coefficients
def _consts(wrap, width: int):
    """The site's constant tiles ``[1, 1, 32, 6 * 32]`` fp32, the same on every chip, made once a site (outside any
    capture: the stack's warm pass): what binary_ng makes of a scalar (a tile filled with it) and of a ``[1, 1, 1, 2n]``
    row (a tile with that row in every row). ``width``: a chip's n C / tp columns of the streams."""
    consts = getattr(wrap, "_pf_consts", None)
    if consts is None:
        n, tp, tile = wrap.n, wrap.plan.hidden_tp, ttnn.TILE_SIZE
        host = torch.zeros(CONST_TILES, tile, tile, dtype=torch.float32)
        host[0] = torch.tensor(1.0 / (width * tp), dtype=torch.float32)  # project: ms = ss * (1 / (n C))
        host[1] = torch.tensor(wrap.norm_eps, dtype=torch.float32)
        for k, name in ((2, "scale"), (3, "base"), (4, "gain")):
            host[k, :, : 2 * n] = wrap.host_rows[name].reshape(1, 2 * n)
        host[5] = torch.tensor(wrap.eps, dtype=torch.float32)
        consts = ttnn.from_torch(
            host.permute(1, 0, 2).reshape(1, 1, tile, CONST_TILES * tile).contiguous(),
            layout=ttnn.TILE_LAYOUT,
            device=wrap.plan.mesh_device,
            dtype=ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        wrap._pf_consts = consts
    return consts


def coefficients(wrap, x):
    """The site's ``g = [pre | post]`` ``[1, 1, T, 2n]`` fp32 from the packed streams: ``wrap.parametrize(wrap.project(x))``
    with everything behind the hidden-axis all-gather in one program. ``wrap``: the site's TtIHCWrap on a plan with
    ``gather`` (tt/hy4/ihc.py PrefillMeshPlan) and a hidden split."""
    plan, n = wrap.plan, wrap.n
    tp = plan.hidden_tp
    assert tp > 1 and hasattr(plan, "gather"), "the coefficient program sums the copies of a hidden-axis all-gather"
    consts = _consts(wrap, int(x.shape[-1]))
    # project()'s first four programs and its fabric round, as they are
    mixes_un = ttnn.matmul(x, wrap.fn_T, compute_kernel_config=wrap.ckc)
    ss = ttnn.sum(ttnn.multiply(x, x), dim=-1, keepdim=True)
    gathered = plan.gather(ttnn.concat([mixes_un, ss], dim=-1), plan.hidden_axis)  # [1, tp, T, 2n + 1]
    out = coefficient_program(gathered, consts, n, tp)
    ttnn.deallocate(gathered)
    return out


def coefficient_program(gathered, consts, n: int, tp: int):
    """The one program behind the all-gather: ``gathered`` ``[1, tp, T, 2n + 1]`` fp32 (per hidden-axis chip its
    partial mixes and, in the last column, its partial sum of squares), ``consts`` the site's constant tiles
    (``_consts``) -> g ``[1, 1, T, 2n]`` fp32."""
    T, k = int(gathered.shape[-2]), 2 * n
    assert tuple(gathered.shape) == (1, tp, T, k + 1) and gathered.dtype == ttnn.float32, (
        gathered.shape,
        gathered.dtype,
    )
    assert T % ttnn.TILE_SIZE == 0 and k + 1 <= 16, (T, k)
    _dram_tiles(gathered, consts)
    device = gathered.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, k]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    R = T // ttnn.TILE_SIZE
    cores, rt = _cores(device, R)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ihc_coef_reader.cpp"),
        core_ranges=cores,
        compile_time_args=[CB_PARTS, CB_SS, CB_CONST, tp, R, k, CONST_TILES],
        runtime_args=rt,
        common_runtime_args=[gathered.buffer_address(), consts.buffer_address()],
        config=_reader_config(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ihc_coef_compute.cpp"),
        core_ranges=cores,
        compile_time_args=[CB_PARTS, CB_SS, CB_CONST, CB_MID, CB_RSQ, CB_BC, CB_OUT, tp],
        runtime_args=rt,
        config=_compute_config((CB_PARTS, CB_SS, CB_CONST, CB_MID, CB_BC)),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "ihc_coef_writer.cpp"),
        core_ranges=cores,
        compile_time_args=[CB_RSQ, CB_BC, CB_OUT],
        runtime_args=rt,
        common_runtime_args=[out.buffer_address()],
        config=_writer_config(),
    )
    f32 = lambda index, pages: _cb(cores, index, ttnn.float32, F32_TILE_BYTES, pages)  # noqa: E731
    cbs = [f32(CB_PARTS, 2 * tp), f32(CB_SS, 2 * tp), f32(CB_CONST, CONST_TILES)]
    cbs += [f32(index, 2) for index in (CB_MID, CB_RSQ, CB_BC, CB_OUT)]
    _run([gathered, consts, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return out
