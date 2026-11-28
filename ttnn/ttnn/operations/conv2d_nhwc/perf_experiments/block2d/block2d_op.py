# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""block2d bench: the tt-metal 2D block-sharded matmul split for the conv2d_nhwc tile-direct regime.

Core (r, c) of the input's BLOCK shard grid computes the M-tiles of shard row r x the N-slice c
(NB = ceil(N_tiles / nx) N-tiles per column) over the full K, in one K-block.

Options (all at the same compute config):
  a_mcast   0 = each core gathers its row's K-slices from the row peers' shards; 1 = row multicast
  w_mcast   0 = each core reads its weight slice from DRAM; 1 = one injector per column + column mcast
  out_local 0 = DRAM-interleaved output (what the golden runner allocates); 1 = BLOCK-sharded output on
            the same grid, cb_out backed on the shard (zero output NoC traffic)
"""

import os
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
CB_A, CB_W, CB_OUT, CB_TOK = 0, 1, 2, 3
SEM_A, SEM_W = 0, 1


def _cdiv(a, b):
    return -(-a // b)


def _subblock(mr, nbc, fp32):
    limit = 4 if fp32 else 8
    best = (1, 1)
    for h in range(1, limit + 1):
        for w in range(1, limit + 1):
            if h * w > limit or mr % h or nbc % w:
                continue
            if (h * w, w) > (best[0] * best[1], best[1]):
                best = (h, w)
    return best


def grid_info(input_tensor, c_out):
    spec = input_tensor.memory_config().shard_spec
    bb = spec.grid.bounding_box()
    nx, ny = bb.end.x - bb.start.x + 1, bb.end.y - bb.start.y + 1
    N, H, W, C = input_tensor.shape
    sm, sk = spec.shape[0] // 32, spec.shape[1] // 32
    m_tiles = N * H * W // 32
    kt = _cdiv(C, 32)
    n_tiles = _cdiv(c_out, 32)
    nb = _cdiv(n_tiles, nx)
    return dict(start=bb.start, nx=nx, ny=ny, sm=sm, sk=sk, m_tiles=m_tiles, kt=kt, n_tiles=n_tiles, nb=nb)


def out_shard_config(input_tensor, c_out):
    gi = grid_info(input_tensor, c_out)
    st = gi["start"]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(st, ttnn.CoreCoord(st.x + gi["nx"] - 1, st.y + gi["ny"] - 1))])
    spec = ttnn.ShardSpec(grid, [gi["sm"] * 32, gi["nb"] * 32], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


def block2d_conv1x1(
    input_tensor,
    weight_tensor,
    c_out,
    *,
    out_dtype,
    compute_cfg,
    fuse_relu,
    a_mcast,
    w_mcast,
    out_local,
    a_staged=False,
    a_split=False,
):
    assert not a_split or (a_staged and not a_mcast)
    out_on_reader = bool(not a_mcast and not out_local and int(os.environ.get("B2D_OUT_ON_READER", "1")))
    w_noc = int(os.environ.get("B2D_WNOC", "0"))  # NoC of the writer RISC (weight side); reader takes the other
    assert input_tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    device = input_tensor.device()
    gi = grid_info(input_tensor, c_out)
    nx, ny, sm, sk, kt, nb, n_tiles = (gi[k] for k in ("nx", "ny", "sm", "sk", "kt", "nb", "n_tiles"))
    assert sk * nx >= kt and sm * ny >= gi["m_tiles"]
    # Row-group split: a shard row's nx cores = m_parts x n_parts (n_parts = nx: pure N split, the tt-metal
    # 2D split). n_parts is the smallest-per-core-receive choice unless B2D_NPARTS pins it.
    n_parts = int(os.environ.get("B2D_NPARTS", "0")) or None
    if n_parts is None:

        def recv(np_):
            mp = nx // np_
            return _cdiv(sm, mp) * kt + kt * _cdiv(n_tiles, np_)

        n_parts = min(range(1, nx + 1), key=lambda np_: (recv(np_), np_))
    assert not (a_mcast or out_local) or n_parts == nx
    m_parts = nx // n_parts
    nbp = _cdiv(n_tiles, n_parts)
    if os.environ.get("B2D_LOG"):
        print(
            f"block2d grid {nx}x{ny} sm={sm} sk={sk} kt={kt} N={n_tiles} n_parts={n_parts} m_parts={m_parts} nb={nbp}"
        )
    N, H, W, C = input_tensor.shape
    out_mem = out_shard_config(input_tensor, c_out) if out_local else ttnn.DRAM_MEMORY_CONFIG
    if out_local:
        assert nb * nx == n_tiles, "output shard grid needs N tiles divisible over the columns"
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([N, H, W, c_out]), out_dtype, ttnn.TILE_LAYOUT, device, out_mem)

    st = gi["start"]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(st, ttnn.CoreCoord(st.x + nx - 1, st.y + ny - 1))])
    t_in = ttnn.tile_size(input_tensor.dtype)
    t_w = ttnn.tile_size(weight_tensor.dtype)
    t_o = ttnn.tile_size(out_dtype)
    fp32 = bool(compute_cfg.fp32_dest_acc_en)

    cbs = [
        ttnn.CBDescriptor(
            total_size=sm * (sk * nx if a_staged else kt) * t_in,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_A, data_format=input_tensor.dtype, page_size=t_in)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=kt * nbp * t_w,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_W, data_format=weight_tensor.dtype, page_size=t_w)
            ],
        ),
    ]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=32,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_TOK, data_format=ttnn.bfloat16, page_size=32)],
        )
    )
    if out_local:
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, out))
    else:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=sm * nbp * t_o,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_OUT, data_format=out_dtype, page_size=t_o)],
            )
        )

    named = dict(
        cb_a=CB_A,
        cb_w=CB_W,
        cb_out=CB_OUT,
        kt=kt,
        sk=sk,
        sm=sm,
        nx=nx,
        in_tile_bytes=t_in,
        a_mcast=int(a_mcast),
        sem_a=SEM_A,
        n_tiles=n_tiles,
        out_ct=n_tiles,
        w_tile_bytes=t_w,
        out_tile_bytes=t_o,
        w_mcast=int(w_mcast),
        out_local=int(out_local),
        sem_w=SEM_W,
        fuse_relu=int(fuse_relu),
        a_direct_addr=int(os.environ.get("B2D_A_DIRECT", "1")),
        a_staged=int(a_staged),
        a_split=int(a_split),
        cb_tok=CB_TOK,
        out_on_reader=int(out_on_reader),
    )
    named = list(named.items())
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    in_addr, w_addr, o_addr = input_tensor.buffer_address(), weight_tensor.buffer_address(), out.buffer_address()

    def v(x, y):
        return device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))

    for r in range(ny):
        mr_row = min(sm, gi["m_tiles"] - r * sm)
        mchunk = _cdiv(mr_row, m_parts)
        rv0, rv1 = v(st.x, st.y + r), v(st.x + nx - 1, st.y + r)
        for c in range(nx):
            x, y = st.x + c, st.y + r
            n_part, m_part = c % n_parts, c // n_parts
            m_lo = m_part * mchunk
            mr = max(0, min(mchunk, mr_row - m_lo)) if m_part < m_parts else 0
            n0 = n_part * nbp
            nbc_w = max(0, min(nbp, n_tiles - n0)) if m_part < m_parts else 0  # the column's weight slice
            nbc = nbc_w if mr > 0 else 0
            sb_h, sb_w = _subblock(mr, nbc, fp32) if nbc else (1, 1)
            # injector at the column end the writer's NoC multicasts away from (NoC0: +y from the top row,
            # NoC1: -y from the bottom row), so the column multicast never wraps the torus
            inj_row = 0 if w_noc == 0 else ny - 1
            if w_noc == 0:
                cv0, cv1 = v(x, st.y + 1), v(x, st.y + ny - 1)
            else:
                cv0, cv1 = v(x, st.y), v(x, st.y + ny - 2)
            peers = []
            for cc in range(nx):
                pv = v(st.x + cc, y)
                peers += [pv.x, pv.y]
            reader_rt[x][y] = (
                [in_addr, r, c, mr, int(nbc > 0), rv0.x, rv0.y, rv1.x, rv1.y] + peers + [o_addr, n0, nbc, m_lo]
            )
            writer_rt[x][y] = (
                [w_addr, o_addr, r, mr, n0, nbc_w, int(r == inj_row), ny - 1, cv0.x, cv0.y, cv1.x, cv1.y, in_addr, c]
                + peers
                + [m_lo]
            )
            compute_rt[x][y] = [mr, nbc, sb_h, sb_w]

    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = compute_cfg.math_fidelity
    cfg.fp32_dest_acc_en = fp32
    cfg.math_approx_mode = bool(compute_cfg.math_approx_mode)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "b2d_reader.cpp"),
        core_ranges=cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=reader_rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1 if w_noc == 0 else ttnn.NOC.NOC_0
        ),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "b2d_writer.cpp"),
        core_ranges=cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(weight_tensor).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        named_compile_time_args=named,
        runtime_args=writer_rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0 if w_noc == 0 else ttnn.NOC.NOC_1
        ),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "b2d_compute.cpp"),
        core_ranges=cores,
        compile_time_args=[],
        named_compile_time_args=named,
        runtime_args=compute_rt,
        config=cfg,
    )
    sems = [
        ttnn.SemaphoreDescriptor(id=SEM_A, core_ranges=cores, initial_value=0),
        ttnn.SemaphoreDescriptor(id=SEM_W, core_ranges=cores, initial_value=0),
    ]
    desc = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    return ttnn.generic_op([input_tensor, weight_tensor, out], desc)
