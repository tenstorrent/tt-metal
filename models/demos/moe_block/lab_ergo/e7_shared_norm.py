# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E7: a fused RMS norm for the shared expert's output, y = x * rsqrt(mean_H(x^2) + eps) * g, as a ttnn.generic_op.

x: [..., R, H] bf16 TILE, interleaved DRAM (R, H multiples of 32; H 8192 here).
g: [1, 1, 1, H] bf16 TILE (row 0 of each tile holds g; only row 0 is read: 2 x 64 B a tile).
y: caller-owned, same shape / layout as x, or x itself (in place); shared_rms_norm(y=None) allocates one.

Default design (results/E7.md): the 11 x 10 grid is cut into groups of 11 x 2 = 22 cores; group k owns row tiles
[k Rt / 5, (k + 1) Rt / 5) and splits the 256 column tiles over its 22 cores (11-12 each). A core keeps all its x
tiles in L1. Per row tile:
  movers (both DM RISCs, e7_dm2.cpp): x pages in (NOC 0, which reads faster), partial out, y pages out (2/3 on NOC 1,
          which writes faster), all event driven so a row tile's exchange and writes overlap the next one's reads
  compute (e7_compute.cpp): S = sum_j x_j^2 element-wise in one fp32 DEST tile (ELWMUL accumulates);
          V = J x S^T (every row of V = the 32 partial row sums); x_j * g_j -> L1
  exchange: row c of V (2 x 64 B) -> row c of the gather tile on the group's core 0 + a count semaphore; core 0
          multicasts the gather tile (4 KB) and a ready semaphore to the group
  compute: transpose the gather tile, REDUCE_ROW (scaler 1/H), + eps, rsqrt -> y_j = (x_j g_j) * scale (col bcast)
No DRAM scratch, no per-call values but buffer addresses (trace-safe). On a MeshDevice the same program runs on every
device (generic_op's SPMD form): tensors are lock-step allocated and the NoC coordinates are the virtual ones every
chip shares.
"""
import struct

import ttnn

KDIR = "models/demos/moe_block/lab_ergo/kernels/"
CB_X, CB_G, CB_SCALER, CB_PART, CB_GATH, CB_SCALE, CB_XG, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 16
CB_ONES, CB_S, CB_TMP = 8, 9, 10
TB, PB = 2048, 4096


def _fbits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def plan(Rt, grid, gw=None, gh=None):
    """Groups: a list of (cores [(x, y) logical, row-major in the rectangle], rect (x0, y0, x1, y1), row0, nrow)."""
    gx, gy = grid
    if gw is None:
        gw = gx
    if gh is None:
        # full-width groups two grid rows tall (C = 22 on 11 x 10): E7's fastest layout at R 160 / 320 / 640
        gh = max(1, min(32 // gw, gy)) if gw == gx else 1
    rects = []
    for by in range(gy // gh):
        for bx in range(gx // gw):
            rects.append((bx * gw, by * gh, bx * gw + gw - 1, by * gh + gh - 1))
    G = min(len(rects), Rt)
    groups = []
    for k in range(G):
        r0, r1 = k * Rt // G, (k + 1) * Rt // G
        x0, y0, x1, y1 = rects[k]
        cores = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        groups.append((cores, rects[k], r0, r1 - r0))
    return groups


def _crs(coords):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in coords])


def _cb(idx, cores, fmt, page, pages):
    return ttnn.CBDescriptor(
        total_size=page * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(idx, fmt, page)]
    )


def build(x, g, y, eps=1e-6, gw=None, gh=None, xb=None, wb=4, fidelity=ttnn.MathFidelity.HiFi4, dbg=0, rnoc=1, v0=0, split=8, xch=3, pipe=1, dm2=1, rsplit=3):
    device = x.device()
    R, H = x.shape[-2], x.shape[-1]
    assert R % 32 == 0 and H % 32 == 0
    Rt, Ht = R // 32, H // 32
    grid = device.compute_with_storage_grid_size()
    groups = plan(Rt, (grid.x, grid.y), gw, gh)
    C = len(groups[0][0])
    assert all(len(gr[0]) == C for gr in groups)
    assert C <= Ht
    rmax = max(gr[3] for gr in groups)
    if xb is None:
        xb = 4 if rmax == 1 else 8
    tmax = -(-Ht // C)
    all_cores = [c for gr in groups for c in gr[0]]
    crs = _crs(all_cores)

    cbs = [
        _cb(CB_X, crs, ttnn.bfloat16, TB, rmax * tmax),
        _cb(CB_G, crs, ttnn.bfloat16, TB, tmax),
        _cb(CB_SCALER, crs, ttnn.bfloat16, TB, 1),
        _cb(CB_PART, crs, ttnn.float32, PB, 2),
        _cb(CB_GATH, crs, ttnn.float32, PB, rmax * (C if xch == 0 else 1)),
        _cb(CB_ONES, crs, ttnn.bfloat16, TB, 1),
        _cb(CB_S, crs, ttnn.float32, PB, 1),
        _cb(CB_TMP, crs, ttnn.float32, PB, 1),
        _cb(CB_SCALE, crs, ttnn.float32, PB, 2),
        _cb(CB_XG, crs, ttnn.bfloat16, TB, rmax * tmax),
        _cb(CB_OUT, crs, ttnn.bfloat16, TB, rmax * tmax),  # resident: odd chunk tails must not wrap a ring
    ]
    # semaphores 0..rmax-1: partials landed for local row tile r; rmax: the NOC 1 mover's read progress
    # rmax + 1 .. 2 rmax: gather tile r ready (XCH 3); 2 rmax + 1: constant 1 (the multicast source of "ready")
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(2 * rmax + 1)]
    sems.append(ttnn.SemaphoreDescriptor(id=2 * rmax + 1, core_ranges=crs, initial_value=1))

    scaler = _fbits(1.0 / H) >> 16
    rd_ct = [CB_X, CB_G, CB_SCALER, CB_GATH, Ht, scaler, xb]
    rd_ct += list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    rd_ct += list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
    wr_ct = [CB_PART, CB_GATH, CB_OUT, Ht, wb] + list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
    cp_ct = [CB_X, CB_G, CB_SCALER, CB_PART, CB_GATH, CB_SCALE, CB_XG, CB_OUT, _fbits(eps), dbg, xch, CB_ONES, CB_S, CB_TMP, pipe]

    dm_ct = [CB_X, CB_G, CB_SCALER, CB_PART, CB_GATH, CB_OUT, Ht, scaler, xb, rsplit if dm2 else wb]
    acc = (list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
           + list(ttnn.TensorAccessorArgs(y).get_compile_time_args()))
    dm_ct0 = dm_ct + [0, rmax, split, xch, CB_ONES] + acc
    dm_ct1 = dm_ct + [1, rmax, split, xch, CB_ONES] + acc
    dm_rt = ttnn.RuntimeArgs()
    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    xa, ga, ya = x.buffer_address(), g.buffer_address(), y.buffer_address()
    for cores, (x0, y0, x1, y1), row0, nrow in groups:
        n0 = device.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
        n1 = device.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
        peers = []
        for cx, cy in cores:
            v = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
            peers += [v.x, v.y]
        for ci, (cx, cy) in enumerate(cores):
            col0, col1 = ci * Ht // C, (ci + 1) * Ht // C
            ncol = col1 - col0
            rd_rt[cx][cy] = [xa, ga, row0, nrow, col0, ncol, C]
            wr_rt[cx][cy] = [ya, row0, nrow, col0, ncol, ci, C, n0.x, n0.y, n1.x, n1.y] + peers
            cp_rt[cx][cy] = [nrow, ncol, C]
            left = int(device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy)).x <= 8)
            if dm2:
                left |= int(cy < grid.y // 2) << 1
            dm_rt[cx][cy] = [xa, ga, ya, row0, nrow, col0, ncol, ci, C, left, n0.x, n0.y, n1.x, n1.y] + (peers[:2] if dm2 else peers)

    def dm(src, ct, rt, proc, noc):
        return ttnn.KernelDescriptor(
            kernel_source=KDIR + src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=ct,
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
        )

    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=False, math_approx_mode=False
    )
    if xch >= 1:  # the gather tile is transposed from DEST: unpack it to DEST in fp32 (exact)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_GATH] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
    assert not dm2 or xch == 3, "e7_dm2.cpp implements the coordinator exchange (xch 3) only"
    assert dm2 or not pipe, "pipe needs the event-driven movers (dm2)"
    src_dm = "e7_dm2.cpp" if dm2 else "e7_dm.cpp"
    if v0:  # first version: one reader (NOC 1), one writer (NOC 0)
        dms = [
            dm("e7_reader.cpp", rd_ct, rd_rt, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1 if rnoc else ttnn.NOC.NOC_0),
            dm("e7_writer.cpp", wr_ct, wr_rt, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
        ]
    else:
        dms = [
            dm(src_dm, dm_ct0, dm_rt, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            dm(src_dm, dm_ct1, dm_rt, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
        ]
    kernels = dms + [
        ttnn.KernelDescriptor(
            kernel_source=KDIR + "e7_compute.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=cp_ct,
            runtime_args=cp_rt,
            config=ccfg,
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)


def shared_rms_norm(x, g, eps=1e-6, y=None, **kw):
    """y = x * rsqrt(mean over the last dim of x^2 + eps) * g.
    x: [1, 1, R, H] bf16 TILE interleaved DRAM; g: [1, 1, 1, H] bf16 TILE (row 0 of each tile = g).
    y: a caller-owned [1, 1, R, H] bf16 TILE interleaved DRAM tensor, or x itself (in place); None allocates one.
    Nothing else is allocated (all scratch is L1 CBs of the program). Single device or MeshDevice (SPMD)."""
    if y is None:
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(x.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, x.device(), ttnn.DRAM_MEMORY_CONFIG
        )
    ttnn.generic_op([x, g, y], build(x, g, y, eps, **kw))
    return y
