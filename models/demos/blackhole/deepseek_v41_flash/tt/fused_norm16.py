# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The norm core of the bit-exact forms of the owner_cmp and key_chain programs (DSV41_FUSE_OWNER_CMP_EXACT=1, DSV41_FUSE_KEY_CHAIN_EXACT=1).

The stock ``ttnn.rms_norm`` runs with fp32_dest_acc_en=False (rmsnorm.cpp ``rmsnorm_default_compute_config``): x^2, the row sum (one
reduce_tile per tile, accumulated in a 16-bit DST), E[x^2] and x * rstd are bf16, and rsqrt runs with math_approx_mode=True. DST width is a
per-kernel compile-time setting, so a fused fp32-DST kernel cannot reproduce those roundings. The exact forms add one core that runs the stock
op sequence with the stock compute config (decfuse_kernels/nrm16_{reader,compute,writer}.cpp, the ttsim case kernels of variant ok_x): the
source cores write their bf16 tile into slot j of its N_X CB (+ SEM_X), it writes normalized tile j back into source core j's lat CB (+ SEM_LAT).
Every CB of such a program spans all of its cores, so a CB has one L1 address everywhere.
"""

import os
import struct

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decfuse_kernels")
NUM_CBS = 64
T2 = 2048
# CB indices and semaphore ids of nrm16_*.cpp (the source kernels use the same numbers)
N_X, N_SC, N_EPS, N_G, N_SQ, N_E2, N_EP, N_F, N_O = range(20, 29)
SEM_X, SEM_LAT = 1, 2
NORM_CORE = (4, 0)  # logical; next to the 4 x 4 (owner_cmp) / 4 x 1 (key_chain) block at (0, 0)


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def cb_plan(wt):
    """[(CB index, pages)] of the norm core, bf16 pages (placed on every core of the program)."""
    return [(N_X, wt), (N_SC, 1), (N_EPS, 1), (N_G, wt), (N_SQ, wt), (N_E2, 1), (N_EP, 1), (N_F, 1), (N_O, 2)]


def cb_bytes(wt):
    return sum(p for _, p in cb_plan(wt)) * T2


def grid_reason(mesh):
    """None when the norm core exists next to the block, else why not."""
    try:
        g = mesh.compute_with_storage_grid_size()
        if g.x <= NORM_CORE[0] or g.y <= NORM_CORE[1]:
            return f"worker grid {g.x} x {g.y} has no norm core {NORM_CORE}"
    except Exception as e:  # noqa: BLE001
        return f"grid query failed ({type(e).__name__})"
    return None


def core_set(block_end):
    """the CB / semaphore core set: the block (0, 0) .. block_end plus the norm core."""
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*block_end)),
            ttnn.CoreRange(ttnn.CoreCoord(*NORM_CORE), ttnn.CoreCoord(*NORM_CORE)),
        ]
    )


def parts(cbcores, src_phys, gamma, width, eps, dst_cb):
    """-> (kernels, cbs, semaphores, compile-time args) of the norm core for a row of ``width`` columns (one source core per tile)."""
    wt = width // 32
    nx, ny = NORM_CORE
    ncore = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(nx, ny), ttnn.CoreCoord(nx, ny))])
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rd[nx][ny] = [gamma.buffer_address()]
    wr[nx][ny] = [v for p in src_phys for v in (p.x, p.y)]
    cp[nx][ny] = [0]
    ct_rd = [wt, f32_bits(eps)] + list(ttnn.TensorAccessorArgs(gamma).get_compile_time_args())
    ct_wr = [wt, dst_cb]
    ct_cp = [wt, f32_bits(1.0 / width)]
    cfg = ttnn.ComputeConfigDescriptor()  # rmsnorm_default_compute_config
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = False
    cfg.math_approx_mode = True
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CBS

    def k(name, ct, rt, c):
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ncore,
            compile_time_args=ct,
            defines=[],
            runtime_args=rt,
            config=c,
        )

    kernels = [
        k("nrm16_reader.cpp", ct_rd, rd, ttnn.ReaderConfigDescriptor()),
        k("nrm16_writer.cpp", ct_wr, wr, ttnn.WriterConfigDescriptor()),
        k("nrm16_compute.cpp", ct_cp, cp, cfg),
    ]
    cbs = [
        ttnn.CBDescriptor(
            total_size=p * T2,
            core_ranges=cbcores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=T2)],
        )
        for i, p in cb_plan(wt)
    ]
    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=cbcores, initial_value=0)
        for i in (SEM_X, SEM_LAT)
    ]
    return kernels, cbs, sems, ct_rd + ct_wr + ct_cp
