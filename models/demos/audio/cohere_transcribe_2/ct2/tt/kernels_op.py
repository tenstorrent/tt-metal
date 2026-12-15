# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Python wrappers for the custom Blackhole TT-Metal kernels in kernels/, invoked via ttnn.generic_op.
Each *Op class builds a ttnn.ProgramDescriptor from a reader/compute/writer kernel set; the encoder uses
Sub012FusedOp, QKNormRoPEOp, DW1DOp and AddRMSNormOp, the decoder uses DecEmbedNormOp, DecSelfPrepOp,
DecCrossPrepOp, DecAddRMSNormOp, CrossKVFillOp and LMArgmaxOp (and FusedGLUOp when SwiGLU is not fused
into the matmul).
"""
import os
import struct
import torch
import ttnn

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


def _make_cb(idx, n_pages, core_grid, page_bytes=2048, dtype=ttnn.bfloat16):
    return ttnn.CBDescriptor(
        total_size=n_pages * page_bytes,
        core_ranges=core_grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_bytes)],
    )


def _all_cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


_L1_BANK_CACHE = {}

_PROBE_L1_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t in_addr  = get_arg_val<uint32_t>(0);
    uint32_t out_addr = get_arg_val<uint32_t>(1);
    uint32_t idx      = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(in_addr);
    uint16_t v = p[0];
    cb_reserve_back(0, 1);
    uint32_t cb_addr = get_write_ptr(0);
    volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_addr);
    o[0] = v;
    noc_async_write_page(idx, out_acc, cb_addr);
    noc_async_write_barrier();
}
"""

_PROBE_L1_COMPUTE_SRC = r"""
#include <cstdint>
void kernel_main() {}
"""


def _l1_bank_to_xy(mesh):
    """Return list of (x, y) logical core coords indexed by interleaved L1 bank_id 0..N-1."""
    key = id(mesh)
    if key in _L1_BANK_CACHE:
        return _L1_BANK_CACHE[key]
    g = mesh.compute_with_storage_grid_size()
    num_banks = g.x * g.y
    t = (
        torch.arange(num_banks, dtype=torch.bfloat16)
        .view(1, 1, 1, num_banks, 1)
        .expand(1, 1, 32, num_banks, 32)
        .reshape(1, 1, 32, num_banks * 32)
        .contiguous()
    )
    t_tt = ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out_tt = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, num_banks * 32)), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
    )
    all_cores = _all_cores(mesh)
    r_rt = ttnn.RuntimeArgs()
    xy_list = []
    idx = 0
    for y in range(g.y):
        for x in range(g.x):
            r_rt[x][y] = [t_tt.buffer_address(), out_tt.buffer_address(), idx]
            xy_list.append((x, y))
            idx += 1
    pdesc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=_PROBE_L1_READER_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=ttnn.TensorAccessorArgs(out_tt).get_compile_time_args(),
                runtime_args=r_rt,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_PROBE_L1_COMPUTE_SRC,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=all_cores,
                compile_time_args=[],
                runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.ComputeConfigDescriptor(),
            ),
        ],
        semaphores=[],
        cbs=[_make_cb(0, 1, all_cores, 2048, ttnn.bfloat16)],
    )
    ttnn.generic_op([t_tt, out_tt], pdesc)
    ttnn.synchronize_device(mesh)
    bids = ttnn.to_torch(out_tt)[0, 0, 0, ::32].int().tolist()
    ttnn.deallocate(t_tt)
    ttnn.deallocate(out_tt)
    bank_to_xy = [None] * num_banks
    for (x, y), b in zip(xy_list, bids):
        bank_to_xy[b] = (x, y)
    assert all(v is not None for v in bank_to_xy)
    _L1_BANK_CACHE[key] = bank_to_xy
    return bank_to_xy


def _core_list(g1, w1, g2, w2):
    out = []
    cur = 0
    for grp, work in ((g1, w1), (g2, w2)):
        if work == 0:
            continue
        for cr in grp.ranges():
            for x in range(cr.start.x, cr.end.x + 1):
                for y in range(cr.start.y, cr.end.y + 1):
                    out.append((x, y, cur, work))
                    cur += work
    return out


class DW2DPWOp:
    """Cached launcher for fused dw2d_pw_reader/compute/writer (DW 3x3 s=2 + PW 1x1 + SiLU + mask -> RM)."""

    def __init__(self, mesh):
        self.mesh = mesh
        self._split_cache = {}

    def __call__(self, x_rm, wbp_rm, wp_tile, L_rm, B, Hi, Wi, rows_per_unit, output_mem_config=ttnn.DRAM_MEMORY_CONFIG):
        Ho, Wo, C = Hi // 2, Wi // 2, 256
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, B * Ho, Wo * C)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        key = (B, Ho, Wi, rows_per_unit)
        if key not in self._split_cache:
            g = self.mesh.compute_with_storage_grid_size()
            all_xy = [(x, y) for y in range(g.y) for x in range(g.x)]
            total_u = B * (Ho // rows_per_unit)
            n_cores = min(len(all_xy), total_u)
            coords = [(all_xy[ci][0], all_xy[ci][1], ci) for ci in range(n_cores)]
            core_grid = ttnn.num_cores_to_corerangeset(n_cores, g, row_wise=True)
            stage_bytes = (2 * rows_per_unit + 1) * Wi * 512 + 512 + 128 + 5632
            cbs = [
                _make_cb(0, 16, core_grid, 2048),
                _make_cb(1, 72, core_grid, 2048),
                _make_cb(2, 8, core_grid, 2048),
                _make_cb(4, 1, core_grid, stage_bytes),
                _make_cb(5, 72, core_grid, 2048),
                _make_cb(7, 8, core_grid, 4096, ttnn.float32),
                _make_cb(8, 8, core_grid, 2048),
                _make_cb(9, 64, core_grid, 2048),
                _make_cb(10, 8, core_grid, 2048),
                _make_cb(11, 8, core_grid, 2048),
                _make_cb(15, 1, core_grid, 128, ttnn.int32),
                _make_cb(16, 16, core_grid, 2048),
                _make_cb(17, 1, core_grid, 2048 + 128),
            ]
            c_rt = ttnn.RuntimeArgs()
            for x, y, ci in coords:
                c_rt[x][y] = [ci, n_cores]
            self._split_cache[key] = (core_grid, coords, n_cores, cbs, c_rt)
        core_grid, coords, n_cores, cbs, c_rt = self._split_cache[key]

        x_addr = x_rm.buffer_address()
        wbp_addr = wbp_rm.buffer_address()
        wp_addr = wp_tile.buffer_address()
        L_addr = L_rm.buffer_address()
        out_addr = out_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, ci in coords:
            r_rt[x][y] = [x_addr, wbp_addr, wp_addr, L_addr, ci, n_cores]
            w_rt[x][y] = [out_addr, L_addr, ci, n_cores]

        r_ct = [Hi, Wi, Ho, Wo, rows_per_unit, B]
        r_ct.extend(ttnn.TensorAccessorArgs(x_rm).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(wbp_rm).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(wp_tile).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(L_rm).get_compile_time_args())
        w_ct = [Ho, Wo, rows_per_unit, B]
        w_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(L_rm).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dw2d_pw_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dw2d_pw_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dw2d_pw_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=[Ho, rows_per_unit, B], runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        return ttnn.generic_op([x_rm, wbp_rm, wp_tile, L_rm, out_tt], pdesc)


class DW1DOp:
    """Cached launcher for 6-cg partitioned dw1d_reader/compute/writer (k=9, pad=4, C=768 + bias + SiLU -> TILE)."""

    def __init__(self, mesh):
        self.mesh = mesh
        self._split_cache = {}

    def __call__(self, x_rm, wb_rm, L_rm, B, Tp, C=768, out_bfp8=False, output_mem_config=ttnn.DRAM_MEMORY_CONFIG):
        out_dt = ttnn.bfloat8_b if out_bfp8 else ttnn.bfloat16
        out_tb = 1088 if out_bfp8 else 2048
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, B * Tp, C)), out_dt, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        t_tiles = Tp // 32
        key = (B, Tp, bool(out_bfp8))
        if key not in self._split_cache:
            g = self.mesh.compute_with_storage_grid_size()
            # Enumerate up to 108 cores = 6 channel groups x 18 cores per cg
            all_xy = [(x, y) for y in range(g.y) for x in range(g.x)]
            n_cg = 6
            cores_per_cg = min(len(all_xy) // n_cg, B * t_tiles)
            total_u = B * t_tiles
            coords = []  # (x, y, cg, start_u, work)
            used_cores = []
            idx = 0
            for cg in range(n_cg):
                for ci in range(cores_per_cg):
                    x, y = all_xy[idx]
                    idx += 1
                    coords.append((x, y, cg, ci))
                    used_cores.append(ttnn.CoreCoord(x, y))
            core_grid = ttnn.num_cores_to_corerangeset(len(used_cores), g, row_wise=True)
            cbs = [
                _make_cb(0, 72, core_grid, 2048),
                _make_cb(1, 36, core_grid, 2048),
                _make_cb(2, 4, core_grid, 2048),
                _make_cb(3, 1, core_grid, 8 * 40 * 32 + 512 + 2560),
                _make_cb(4, 1, core_grid, 128, ttnn.int32),
                _make_cb(16, 8, core_grid, out_tb, out_dt),
                _make_cb(17, 1, core_grid, 2048 + 128),
            ]
            c_rt = ttnn.RuntimeArgs()
            for x, y, _cg, ci in coords:
                c_rt[x][y] = [ci, cores_per_cg]
            self._split_cache[key] = (core_grid, coords, cores_per_cg, cbs, c_rt)
        core_grid, coords, cores_per_cg, cbs, c_rt = self._split_cache[key]

        x_addr = x_rm.buffer_address()
        wb_addr = wb_rm.buffer_address()
        L_addr = L_rm.buffer_address()
        out_addr = out_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, cg, ci in coords:
            r_rt[x][y] = [x_addr, wb_addr, L_addr, cg, ci, cores_per_cg]
            w_rt[x][y] = [out_addr, L_addr, cg, ci, cores_per_cg]

        r_ct = [Tp, t_tiles, B]
        r_ct.extend(ttnn.TensorAccessorArgs(x_rm).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(wb_rm).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(L_rm).get_compile_time_args())
        w_ct = [Tp, t_tiles, B, out_tb]
        w_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(L_rm).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dw1d_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dw1d_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dw1d_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=[Tp, B], runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        return ttnn.generic_op([x_rm, wb_rm, L_rm, out_tt], pdesc)


class ArgmaxOp:
    """110-core FPU-Accelerated 2-Stage Tiled Argmax over [1, 1, B, V] bf16 TILE -> [B, 16] uint32 RM.
    Each tile_row (Mt=4) uses 27-28 cores (18-19 full 2KB tiles/core). TRISC FPU runs
    reduce_tile<MAX, REDUCE_ROW> across all tiles, then NCRISC (rows 0..15) + BRISC (rows 16..31)
    scan only 19 tile-maxes + 1 winning tile (51 comps/row vs 16,384!), and 4 root cores reduce 28 partials!
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self._split_cache = {}

    def __call__(self, logits_tile, B, V):
        Nt = -(-V // 32)
        Mt = -(-B // 32)
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((B, 16)), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        key = (B, V)
        if key not in self._split_cache:
            g = self.mesh.compute_with_storage_grid_size()
            all_xy = [(x, y) for y in range(g.y) for x in range(g.x)]
            n_cores = min(len(all_xy), Mt * Nt)
            # Distribute cores across the Mt tile rows (e.g. 110 cores / 4 = [28, 28, 27, 27])
            base_g = n_cores // Mt
            rem_g = n_cores % Mt
            coords = []  # (x, y, tr, start_nt, num_nt, n_valid_rows, g_idx, n_group, root_nx, root_ny)
            ci = 0
            max_nt = 0
            max_group = 0
            for tr in range(Mt):
                n_group = base_g + (1 if tr < rem_g else 0)
                max_group = max(max_group, n_group)
                n_valid_rows = min(32, B - tr * 32)
                rx, ry = all_xy[ci]
                root_phys = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(rx, ry))
                rnx, rny = int(root_phys.x), int(root_phys.y)
                base_nt = Nt // n_group
                rem_nt = Nt % n_group
                cur_nt = 0
                for g_idx in range(n_group):
                    num_nt = base_nt + (1 if g_idx < rem_nt else 0)
                    max_nt = max(max_nt, num_nt)
                    x, y = all_xy[ci]
                    ci += 1
                    coords.append((x, y, tr, cur_nt, num_nt, n_valid_rows, g_idx, n_group, rnx, rny))
                    cur_nt += num_nt
                assert cur_nt == Nt
            core_grid = ttnn.num_cores_to_corerangeset(ci, g, row_wise=True)
            gather_bytes = -(-(max_group * 256) // 64) * 64
            cbs = [
                _make_cb(0, max_nt, core_grid, 2048),       # cb_in
                _make_cb(1, 1, core_grid, 2048),            # cb_scaler (1.0f)
                _make_cb(2, max_nt, core_grid, 2048),       # cb_max
                _make_cb(3, 1, core_grid, 256),             # cb_part (32 x 8B)
                _make_cb(4, 1, core_grid, gather_bytes),    # cb_gather (n_group x 256B)
                _make_cb(5, 1, core_grid, 64),              # cb_done
            ]
            sems = [ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=core_grid, initial_value=0)]
            c_rt = ttnn.RuntimeArgs()
            for x, y, _tr, _snt, num_nt, _nvr, _gi, _ng, _rnx, _rny in coords:
                c_rt[x][y] = [num_nt]
            self._split_cache[key] = (core_grid, coords, cbs, sems, c_rt)
        core_grid, coords, cbs, sems, c_rt = self._split_cache[key]

        x_addr = logits_tile.buffer_address()
        out_addr = out_tt.buffer_address()
        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, tr, start_nt, num_nt, n_valid_rows, g_idx, n_group, rnx, rny in coords:
            r_rt[x][y] = [x_addr, tr, start_nt, num_nt, n_valid_rows]
            w_rt[x][y] = [out_addr, tr, start_nt, num_nt, n_valid_rows, g_idx, n_group, rnx, rny]

        r_ct = [Nt, V]
        r_ct.extend(ttnn.TensorAccessorArgs(logits_tile).get_compile_time_args())
        w_ct = [V, 0]  # V, sem_id=0
        w_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "argmax_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "argmax_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "argmax_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=[], runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        return ttnn.generic_op([logits_tile, out_tt], pdesc)


class Sub01FusedOp:
    """Fused Subsampler Stage 0 (1->256 s=2) + Stage 1 (DW 3x3 s=2 + PW 1x1 + SiLU) with zero DRAM x0 traffic!"""

    def __init__(self, mesh):
        self.mesh = mesh
        self._split_cache = {}

    def __call__(self, mel_rm, w0_tile, wbp1_rm, wp1_tile, L1_pair_rm, B, Hin=3584, Wi0=128):
        Wo0 = Wi0 // 2      # 64
        Ho1 = Hin // 4      # 896
        Wo1 = Wo0 // 2      # 32
        C = 256
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((B, Ho1, Wo1, C)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        key = (B, Hin, Wi0)
        if key not in self._split_cache:
            g = self.mesh.compute_with_storage_grid_size()
            all_xy = [(x, y) for y in range(g.y) for x in range(g.x)]
            n_cores = min(len(all_xy), B * Ho1)
            coords = [(all_xy[ci][0], all_xy[ci][1], ci) for ci in range(n_cores)]
            core_grid = ttnn.num_cores_to_corerangeset(n_cores, g, row_wise=True)
            ring_bytes = 3 * Wo0 * 512 + 512 + 128
            cbs = [
                _make_cb(0, 4, core_grid, 2048),               # cb_patch
                _make_cb(1, 8, core_grid, 2048),               # cb_w0
                _make_cb(2, 1, core_grid, 1024 + 5632),        # cb_mscr (+ 5632B compact RM wbp1)
                _make_cb(3, 6, core_grid, 2048),               # cb_til0 (up to 3 rows = 6 tiles)
                _make_cb(4, 32, core_grid, 2048),              # cb_x0 (2 rows)
                _make_cb(5, 16, core_grid, 2048),              # cb_tap (2 taps)
                _make_cb(6, 72, core_grid, 2048),              # cb_wd1
                _make_cb(7, 8, core_grid, 2048),               # cb_bd1
                _make_cb(8, 64, core_grid, 2048),              # cb_wp1
                _make_cb(9, 8, core_grid, 2048),               # cb_bp1
                _make_cb(10, 1, core_grid, ring_bytes),        # cb_ring
                _make_cb(11, 72, core_grid, 2048),             # cb_til1 (all 9 taps!)
                _make_cb(12, 8, core_grid, 4096, ttnn.float32),# cb_acc
                _make_cb(13, 8, core_grid, 2048),              # cb_dw
                _make_cb(14, 8, core_grid, 2048),              # cb_pw_out
                _make_cb(15, 1, core_grid, 128, ttnn.int32),   # cb_L (128B L1_pair)
                _make_cb(16, 16, core_grid, 2048),             # cb_out
            ]
            c_rt = ttnn.RuntimeArgs()
            for x, y, ci in coords:
                c_rt[x][y] = [ci, n_cores]
            self._split_cache[key] = (core_grid, coords, n_cores, cbs, c_rt)
        core_grid, coords, n_cores, cbs, c_rt = self._split_cache[key]

        mel_addr = mel_rm.buffer_address()
        w0_addr = w0_tile.buffer_address()
        wbp1_addr = wbp1_rm.buffer_address()
        wp1_addr = wp1_tile.buffer_address()
        L1_addr = L1_pair_rm.buffer_address()
        out_addr = out_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, ci in coords:
            r_rt[x][y] = [mel_addr, w0_addr, wbp1_addr, wp1_addr, L1_addr, ci, n_cores]
            w_rt[x][y] = [out_addr, L1_addr, ci, n_cores]

        r_ct = [Hin, Wi0, Wo0, Ho1, B]
        r_ct.extend(ttnn.TensorAccessorArgs(mel_rm).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(w0_tile).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(wbp1_rm).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(wp1_tile).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(L1_pair_rm).get_compile_time_args())

        w_ct = [Wo0, Ho1, Wo1, B]
        w_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(L1_pair_rm).get_compile_time_args())

        c_ct = [Ho1, B]

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "sub01_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "sub01_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "sub01_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=c_ct, runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        return ttnn.generic_op([mel_rm, w0_tile, wbp1_rm, wp1_tile, L1_pair_rm, out_tt], pdesc)


class Sub012FusedOp:
    """Fully Fused Subsampler Stage 0 + Stage 1 + Stage 2 -> direct L1 TILE [1, 1, B*Ho2, 4096].
    Eliminates ALL intermediate DRAM traffic for Stage 0 (587 MB) AND Stage 1 (270 MB) via dual L1 rings!
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self._split_cache = {}

    def __call__(self, mel_rm, w0_tile, wbp1_rm, wp1_tile, wbp2_rm, wp2_tile, L1_pair_rm, L2_pair_rm, B, Hin=3584, Wi0=128, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        Wo0 = Wi0 // 2      # 64
        Wo1 = Wo0 // 2      # 32
        Ho2 = Hin // 8      # 448 or 416
        Wo2 = Wo1 // 2      # 16
        C = 256
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, B * Ho2, Wo2 * C)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        key = (B, Hin, Wi0)
        if key not in self._split_cache:
            g = self.mesh.compute_with_storage_grid_size()
            all_xy = [(x, y) for y in range(g.y) for x in range(g.x)]
            n_cores = min(len(all_xy), B * (Ho2 // 2))
            coords = [(all_xy[ci][0], all_xy[ci][1], ci) for ci in range(n_cores)]
            core_grid = ttnn.num_cores_to_corerangeset(n_cores, g, row_wise=True)
            ring_bytes = 3 * Wo0 * 512 + 5 * Wo1 * 512 + 2048 + 256
            cbs = [
                _make_cb(0, 8, core_grid, 2048),                 # cb_patch (double-buffered!)
                _make_cb(1, 8, core_grid, 2048),                 # cb_w0
                _make_cb(2, 1, core_grid, 1024 + 2 * 5632),      # cb_mscr (mel + wbp1 + wbp2)
                _make_cb(3, 6, core_grid, 2048),                 # cb_til0 (hoisted Stage-0 tilize!)
                _make_cb(4, 16, core_grid, 2048),                # cb_x0 (double-buffered 8-tile Stage-0 halves!)
                _make_cb(5, 16, core_grid, 2048),                # cb_tap2 (Stage 2 TILED taps: 2 rows x 8 tiles!)
                _make_cb(6, 72, core_grid, 2048),                # cb_wd1
                _make_cb(7, 8, core_grid, 2048),                 # cb_bd1
                _make_cb(8, 64, core_grid, 2048),                 # cb_wp1 (BF16: zero reconfig_data_format flushes!)
                _make_cb(9, 8, core_grid, 2048),                 # cb_bp1
                _make_cb(10, 1, core_grid, ring_bytes),          # cb_ring (ring0 + ring1 + zero + L)
                _make_cb(11, 24, core_grid, 2048),               # cb_til (S@ODD / Stage2 3 taps)
                _make_cb(12, 8, core_grid, 2048, ttnn.bfloat16), # cb_acc (BF16 DW+bias acc -> direct PW input)
                _make_cb(13, 6, core_grid, 2048),                # cb_S2 (6 Stage-2 stride-2 gather matrices: top/bot x kw=0..2)
                _make_cb(15, 1, core_grid, 256, ttnn.int32),     # cb_L (L2_pair + L1_pair)
                _make_cb(16, 8, core_grid, 2048),                # cb_out (Stage 1 & 2!)
                _make_cb(17, 72, core_grid, 2048),               # cb_wd2
                _make_cb(18, 8, core_grid, 2048),                # cb_bd2
                _make_cb(19, 64, core_grid, 2048),                # cb_wp2 (BF16: zero reconfig_data_format flushes!)
                _make_cb(20, 8, core_grid, 2048),                # cb_bp2
                _make_cb(21, 1, core_grid, 2048),                # cb_S (exact 32x32 shift-down-1 matrix)
                _make_cb(22, 16, core_grid, 2048),               # cb_tap1 (16 tiles = 1 kh row)
                _make_cb(23, 1, core_grid, 2048),                # cb_ones (1.0f tile for fused DW/PW bias init)
            ]
            c_rt = ttnn.RuntimeArgs()
            for x, y, ci in coords:
                c_rt[x][y] = [ci, n_cores]
            self._split_cache[key] = (core_grid, coords, n_cores, cbs, c_rt)
        core_grid, coords, n_cores, cbs, c_rt = self._split_cache[key]

        mel_addr = mel_rm.buffer_address()
        w0_addr = w0_tile.buffer_address()
        wbp1_addr = wbp1_rm.buffer_address()
        wp1_addr = wp1_tile.buffer_address()
        wbp2_addr = wbp2_rm.buffer_address()
        wp2_addr = wp2_tile.buffer_address()
        L1_addr = L1_pair_rm.buffer_address()
        L2_addr = L2_pair_rm.buffer_address()
        out_addr = out_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, ci in coords:
            r_rt[x][y] = [mel_addr, w0_addr, wbp1_addr, wp1_addr, wbp2_addr, wp2_addr, L1_addr, L2_addr, ci, n_cores]
            w_rt[x][y] = [out_addr, L1_addr, L2_addr, ci, n_cores]

        r_ct = [Hin, Wi0, Wo0, Ho2, B]
        for t in (mel_rm, w0_tile, wbp1_rm, wp1_tile, wbp2_rm, wp2_tile, L1_pair_rm, L2_pair_rm):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        w_ct = [Wo0, Wo1, Ho2, Wo2, B]
        for t in (out_tt, L1_pair_rm, L2_pair_rm):
            w_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "sub012_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "sub012_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "sub012_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=[Ho2, B], runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        return ttnn.generic_op(
            [mel_rm, w0_tile, wbp1_rm, wp1_tile, wbp2_rm, wp2_tile, L1_pair_rm, L2_pair_rm, out_tt],
            pdesc,
        )


class QKNormRoPEOp:
    """Fused QKV Head Split + Q/K RMSNorm + Llama Interleaved RoPE over packed qkv_2d [1, 1, B*Tp, 3*H*96] L1.
    Replaces 5 separate ops (nlp_create_qkv_heads, rmsnorm(q), rmsnorm(k), rope(q), rope(k)) with 1 fused op!
    """

    def __init__(self, mesh, hd=96):
        self.mesh = mesh
        self.hd = hd
        assert hd == 96, f"expected hd=96, got {hd}"
        self._split_cache = {}
        sc_f32 = struct.unpack("<I", struct.pack("<f", 1.0 / float(hd)))[0]
        sc_bf16 = (sc_f32 + 0x7FFF + ((sc_f32 >> 16) & 1)) >> 16
        self.scaler_pack = (sc_bf16 << 16) | sc_bf16

    def __call__(self, qkv_tt, qkn_rm, cos_tt, sin_tt, tm_tt, L_rm, B, H, Tp, eps, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        t_tiles = Tp // 32
        d_tiles = self.hd // 32
        qk_tiles = 2 * d_tiles
        max_batch = 4
        batch_qk = max_batch * qk_tiles
        batch_v = max_batch * d_tiles
        bfp8_io = (qkv_tt.dtype == ttnn.bfloat8_b)
        io_dt = ttnn.bfloat8_b if bfp8_io else ttnn.bfloat16
        io_tb = 1088 if bfp8_io else 2048
        qr_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((B, H, Tp, self.hd)), io_dt, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        kr_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((B, H, Tp, self.hd)), io_dt, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        v_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((B, H, Tp, self.hd)), io_dt, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        key = (B, H, Tp, eps_bits, int(bfp8_io))
        if key not in self._split_cache:
            g = self.mesh.compute_with_storage_grid_size()
            all_xy = [(x, y) for y in range(g.y) for x in range(g.x)]
            n_cores = min(len(all_xy), B * H * t_tiles)
            coords = [(all_xy[ci][0], all_xy[ci][1], ci) for ci in range(n_cores)]
            core_grid = ttnn.num_cores_to_corerangeset(n_cores, g, row_wise=True)
            cbs = [
                _make_cb(0, 2 * batch_qk, core_grid, io_tb, io_dt),  # cb_x (2 * 24 tiles)
                _make_cb(1, qk_tiles, core_grid, 2048),              # cb_w (qn + kn)
                _make_cb(2, 2 * qk_tiles, core_grid, 2048),          # cb_cs (double-buffered cos + sin)
                _make_cb(3, 1, core_grid, 2048),                     # cb_tm
                _make_cb(4, 1, core_grid, 2048),                     # cb_scaler
                _make_cb(5, 2 * batch_v, core_grid, io_tb, io_dt),   # cb_v (2 * 12 tiles)
                _make_cb(6, batch_qk, core_grid, 2048),              # cb_sq (24 tiles)
                _make_cb(7, max_batch * 2, core_grid, 2048),         # cb_rstd (8 tiles)
                _make_cb(9, batch_qk, core_grid, 2048),              # cb_norm (24 tiles)
                _make_cb(10, batch_qk, core_grid, 2048),             # cb_rot (24 tiles)
                _make_cb(11, 1, core_grid, 512),                     # cb_qkn_rm
                _make_cb(12, 1, core_grid, 128, ttnn.int32),         # cb_L (128B L_valid)
                _make_cb(16, 2 * batch_qk, core_grid, io_tb, io_dt), # cb_out (2 * 24 tiles)
                _make_cb(17, 1, core_grid, 2048 + 128),              # cb_wscr (zero tile + L_valid)
            ]
            c_rt = ttnn.RuntimeArgs()
            for x, y, ci in coords:
                c_rt[x][y] = [ci, n_cores]
            self._split_cache[key] = (core_grid, coords, n_cores, cbs, c_rt)
        core_grid, coords, n_cores, cbs, c_rt = self._split_cache[key]

        qkv_addr = qkv_tt.buffer_address()
        qkn_addr = qkn_rm.buffer_address()
        cos_addr = cos_tt.buffer_address()
        sin_addr = sin_tt.buffer_address()
        tm_addr = tm_tt.buffer_address()
        L_addr = L_rm.buffer_address()
        qr_addr = qr_out.buffer_address()
        kr_addr = kr_out.buffer_address()
        v_addr = v_out.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, ci in coords:
            r_rt[x][y] = [qkv_addr, qkn_addr, cos_addr, sin_addr, tm_addr, L_addr, ci, n_cores]
            w_rt[x][y] = [qr_addr, kr_addr, v_addr, L_addr, ci, n_cores]

        r_ct = [t_tiles, B, H, d_tiles, io_tb, self.scaler_pack]
        for t in (qkv_tt, qkn_rm, cos_tt, sin_tt, tm_tt, L_rm):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        w_ct = [t_tiles, B, H, d_tiles, io_tb]
        for t in (qr_out, kr_out, v_out, L_rm):
            w_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        c_ct = [t_tiles, B, H, d_tiles, eps_bits, int(bfp8_io)]

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "qknorm_rope_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "qknorm_rope_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "qknorm_rope_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=c_ct, runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=True
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op(
            [qkv_tt, qkn_rm, cos_tt, sin_tt, tm_tt, L_rm, qr_out, kr_out, v_out],
            pdesc,
        )
        return qr_out, kr_out, v_out


class DecCrossPrepOp:
    """Fused Decoder Cross-Q Reshape + RMSNorm -> Sharded L1 [1, B, H=8, hd=128].
    Replaces 5 ops (to_RM, reshape, to_TILE, rmsnorm, interleaved_to_sharded) with 1 zero-writer kernel!
    """

    def __init__(self, mesh, B=96, hd=128):
        self.mesh = mesh
        self.B = B
        self.hd = hd
        assert hd == 128
        g = mesh.compute_with_storage_grid_size()
        n_avail = g.x * g.y
        self.n_cores = min(B, n_avail)
        assert B % self.n_cores == 0
        self.bpc = B // self.n_cores
        self.core_grid = ttnn.num_cores_to_corerangeset(self.n_cores, g, row_wise=True)
        # row_wise=True order matches HEIGHT shard assignment of sh_q_cfg!
        self.coords = [(x, y, b) for b, (x, y) in enumerate([(x, y) for y in range(g.y) for x in range(g.x)][:self.n_cores])]
        bf16_u16 = struct.unpack("<H", struct.pack("<f", 1.0 / float(hd))[2:4])[0]
        self.scaler_pack = bf16_u16 | (bf16_u16 << 16)
        self._static_cbs = [
            _make_cb(0, 8, self.core_grid, 2048),  # cb_x (double-buffered 2x4 tiles -> zero padding only on bi<2!)
            _make_cb(1, 4, self.core_grid, 2048),             # cb_w
            _make_cb(2, 1, self.core_grid, 2048),             # cb_scaler
            _make_cb(3, 4, self.core_grid, 2048),             # cb_sq
            _make_cb(4, 1, self.core_grid, 2048),             # cb_rstd
            _make_cb(5, 4, self.core_grid, 2048),             # cb_xn
            _make_cb(6, 1, self.core_grid, 2 * hd),           # cb_w_rm (256B compact RM cqn)
        ]

    def __call__(self, cq_tt, w_rm_tt, eps, sh_q_cfg):
        out_sh = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, self.B, 8, self.hd)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, sh_q_cfg
        )
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        cq_addr = cq_tt.buffer_address()
        w_addr = w_rm_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        for x, y, b in self.coords:
            r_rt[x][y] = [cq_addr, w_addr, b]

        r_ct = [self.scaler_pack, self.bpc, self.n_cores]
        for t in (cq_tt, w_rm_tt):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        cbs = list(self._static_cbs)
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(16, out_sh))

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_cross_prep_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_noop_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[], runtime_args=[],
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_cross_prep_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[eps_bits, self.bpc], runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([cq_tt, w_rm_tt, out_sh], pdesc)
        return out_sh


class DecSelfPrepOp:
    """Fused Decoder Self-Attn QKV Split + Q/K RMSNorm + Llama RoPE + Direct Self-KV Cache Write!
    B must be a multiple of the core count (BPC = B / cores rows per core).
    """

    def __init__(self, mesh, B=96, hd=128, Lmax=512):
        self.mesh = mesh
        self.B = B
        self.hd = hd
        self.Lmax_t = Lmax // 32
        assert hd == 128 and Lmax % 32 == 0
        g = mesh.compute_with_storage_grid_size()
        n_avail = g.x * g.y
        self.n_cores = min(B, n_avail)
        assert B % self.n_cores == 0
        self.bpc = B // self.n_cores
        self.core_grid = ttnn.num_cores_to_corerangeset(self.n_cores, g, row_wise=True)
        self.coords = [(x, y, b) for b, (x, y) in enumerate([(x, y) for y in range(g.y) for x in range(g.x)][:self.n_cores])]
        bf16_u16 = struct.unpack("<H", struct.pack("<f", 1.0 / float(hd))[2:4])[0]
        self.scaler_pack = bf16_u16 | (bf16_u16 << 16)
        rscr_bytes = 512 + 512 * self.bpc + 4096 + self.bpc * 8 * 192  # qkn(512) + cossin[BPC] + pos(4096) + K h=2,3 scratch[BPC]
        wscr_bytes = 4096 + 64 + self.bpc * 24 * 192  # pos(4096) + align + V(16) & K h=0,1(8) pack scratch[BPC]
        self._static_cbs_base = [
            _make_cb(0, 16, self.core_grid, 2048), # cb_x (2x8 double-buffered Q[0..3], K[4..7])
            _make_cb(1, 8, self.core_grid, 2048),  # cb_w (sqn[0..3], skn[4..7])
            _make_cb(2, 8, self.core_grid, 2048),  # cb_cos (2x4 double-buffered cos[pos] row-0)
            _make_cb(3, 8, self.core_grid, 2048),  # cb_sin (2x4 double-buffered sin[pos] row-0)
            _make_cb(5, 1, self.core_grid, 2048),  # cb_scaler
            _make_cb(6, 2, self.core_grid, 2048),  # cb_sq (2 tiles: Q sum-sq, K sum-sq)
            _make_cb(7, 2, self.core_grid, 2048),  # cb_rstd
            _make_cb(9, 8, self.core_grid, 2048),  # cb_norm
            _make_cb(10, 8, self.core_grid, 2048), # cb_rot
            _make_cb(11, 1, self.core_grid, wscr_bytes),  # cb_pos + writer scratch
            _make_cb(12, 1, self.core_grid, rscr_bytes),  # cb_rscr reader scratch
            _make_cb(19, 8, self.core_grid, 2048),        # cb_vin (2x4 double-buffered BF16 V)
        ]
        self._cb_cache = {}

    def _get_cbs(self, k_fmt, v_fmt):
        key = (k_fmt, v_fmt)
        if key not in self._cb_cache:
            if k_fmt == 1:
                k_dt, k_tb = ttnn.bfloat8_b, 1088
            elif k_fmt == 2:
                k_dt, k_tb = ttnn.bfloat4_b, 576
            else:
                k_dt, k_tb = ttnn.bfloat16, 2048
            if v_fmt == 1:
                v_dt, v_tb = ttnn.bfloat8_b, 1088
            elif v_fmt == 2:
                v_dt, v_tb = ttnn.bfloat4_b, 576
            else:
                v_dt, v_tb = ttnn.bfloat16, 2048
            cbs = list(self._static_cbs_base)
            cbs.append(_make_cb(17, 4 * self.bpc, self.core_grid, k_tb, k_dt))  # 4*BPC tiles (shared NCRISC/BRISC!)
            cbs.append(_make_cb(18, 8, self.core_grid, v_tb, v_dt))             # 2x4 double-buffered V
            self._cb_cache[key] = cbs
        return self._cb_cache[key]

    def __call__(self, qkv_tt, qkn_rm_tt, cossin_rm_tt, tm_sh, self_k_tt, self_v_tt, self_pos_tt, eps, sh_q_cfg):
        q_rot = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, self.B, 8, self.hd)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, sh_q_cfg
        )
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        qkv_addr = qkv_tt.buffer_address()
        qkn_addr = qkn_rm_tt.buffer_address()
        cs_addr = cossin_rm_tt.buffer_address()
        k_addr = self_k_tt.buffer_address()
        v_addr = self_v_tt.buffer_address()
        pos_addr = self_pos_tt.buffer_address()

        def _fmt_code(dt):
            if dt == ttnn.bfloat8_b:
                return 1
            if dt == ttnn.bfloat4_b:
                return 2
            return 0
        k_fmt = _fmt_code(self_k_tt.dtype)
        v_fmt = _fmt_code(self_v_tt.dtype)

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, b in self.coords:
            r_rt[x][y] = [qkv_addr, qkn_addr, cs_addr, pos_addr, k_addr, b]
            w_rt[x][y] = [k_addr, v_addr, pos_addr, b]

        r_ct = [self.scaler_pack, self.Lmax_t, k_fmt, v_fmt, self.bpc, self.n_cores]
        for t in (qkv_tt, qkn_rm_tt, cossin_rm_tt, self_pos_tt, self_k_tt):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        w_ct = [self.Lmax_t, k_fmt, v_fmt, self.bpc, self.n_cores]
        for t in (self_k_tt, self_v_tt, self_pos_tt):
            w_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        cbs = list(self._get_cbs(k_fmt, v_fmt))
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(4, tm_sh))
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(16, q_rot))

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_self_prep_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_self_prep_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_self_prep_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[eps_bits, k_fmt, v_fmt, self.bpc], runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op(
            [qkv_tt, qkn_rm_tt, cossin_rm_tt, tm_sh, self_k_tt, self_v_tt, self_pos_tt, q_rot],
            pdesc,
        )
        return q_rot


class DecConcatHeadsOp:
    """Zero-compute fused decoder transpose(1,2) + concatenate_heads over o [1, B, 8, 128] L1 -> [1, 1, B, 1024] L1.
    Replaces 2 ops x 8 = 16 ops/step with dual-RISC overlapped L1 gathers.
    """

    def __init__(self, mesh, B=96, H=8, hd=128):
        self.mesh = mesh
        self.B = B
        self.H = H
        self.hd = hd
        assert H == 8 and hd == 128
        Mt = -(-B // 32)
        total_u = Mt * 32
        all_cores = _all_cores(mesh)
        _, self.core_grid, g1, g2, w1, w2 = ttnn.split_work_to_cores(all_cores, total_u)
        self.coords = _core_list(g1, w1, g2, w2)
        self.cbs = [
            _make_cb(0, 2, self.core_grid, 1024),  # cb_top (double-buffered 1024B)
            _make_cb(1, 1, self.core_grid, 1024),  # cb_bot (local 1024B)
        ]

    def __call__(self, o_tt, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, self.B, self.H * self.hd)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        o_addr = o_tt.buffer_address()
        out_addr = out_tt.buffer_address()
        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, cur_u, work in self.coords:
            r_rt[x][y] = [o_addr, cur_u, work]
            w_rt[x][y] = [o_addr, out_addr, cur_u, work]
        r_ct = [self.B]
        r_ct.extend(ttnn.TensorAccessorArgs(o_tt).get_compile_time_args())
        w_ct = [self.B]
        w_ct.extend(ttnn.TensorAccessorArgs(o_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_concat_heads_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_concat_heads_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "argmax_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[], runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=self.cbs,
        )
        return ttnn.generic_op([o_tt, out_tt], pdesc)


class AddRMSNormOp:
    """Fused in-place residual add + FP32-accumulated RMSNorm over [1, 1, M, D] BF16 TILE in L1.
    Replaces `ttnn.add_(x, h)` + `ttnn.rms_norm(x, w, eps)` (96 pairs/encoder = 192 ops -> 96 ops!).
    Dual-NOC streaming: NCRISC reads x on NOC0 while BRISC reads h on NOC1, then BRISC writes
    updated x (if write_x=True) and normalized output nx in parallel with TRISC compute.
    """

    def __init__(self, mesh, Mt=140, Wt=24, fp32_acc=True):
        self.mesh = mesh
        self.Mt = Mt
        self.Wt = Wt
        self.fp32_acc = bool(fp32_acc)
        self.blk = 4 if self.fp32_acc else 8
        assert Wt % self.blk == 0
        all_cores = _all_cores(mesh)
        _, self.core_grid, g1, g2, w1, w2 = ttnn.split_work_to_cores(all_cores, Mt)
        self.coords = _core_list(g1, w1, g2, w2)
        # Packed 2x bf16(1.0 / (Wt * 32))
        sc_f32 = struct.unpack("<I", struct.pack("<f", 1.0 / float(Wt * 32)))[0]
        sc_bf16 = (sc_f32 + 0x7FFF + ((sc_f32 >> 16) & 1)) >> 16
        self.scaler_pack = (sc_bf16 << 16) | sc_bf16
        n_sync = 2 * (Wt // self.blk)
        self.cbs_write_x = [
            _make_cb(0, Wt, self.core_grid, 2048),    # cb_x (full row so row r+1 prefetches!)
            _make_cb(1, Wt, self.core_grid, 2048),    # cb_h (full row so row r+1 prefetches!)
            _make_cb(2, Wt, self.core_grid, 2048),    # cb_w (gamma tiles scattered from RM)
            _make_cb(3, 1, self.core_grid, 2048),     # cb_scaler
            _make_cb(4, Wt, self.core_grid, 2048),    # cb_sum (s = x + h; NCRISC reads directly for x_out!)
            _make_cb(5, 1, self.core_grid, 2048),     # cb_tmp (1 tile sq_sum accumulated in FP32 DST!)
            _make_cb(6, 1, self.core_grid, 2048),     # cb_rstd
            _make_cb(7, n_sync, self.core_grid, 32, ttnn.uint32),  # cb_x_done (tiny sync tokens)
            _make_cb(8, 1, self.core_grid, Wt * 64),  # cb_w_rm (compact RM gamma)
            _make_cb(16, Wt, self.core_grid, 2048),   # cb_nx_out (full row -> zero mid-row flushed stalls!)
        ]
        self.cbs_no_write_x = [cb for cb in self.cbs_write_x if cb.format_descriptors[0].buffer_index != 7]
        self.cbs_write_x_bfp8 = [
            cb if cb.format_descriptors[0].buffer_index != 16 else _make_cb(16, Wt, self.core_grid, 1088, ttnn.bfloat8_b)
            for cb in self.cbs_write_x
        ]
        self.cbs_no_write_x_bfp8 = [cb for cb in self.cbs_write_x_bfp8 if cb.format_descriptors[0].buffer_index != 7]

    def __call__(self, x_tt, h_tt, w_tt, eps, write_x=True, out_bfp8=False, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        nx_dt = ttnn.bfloat8_b if out_bfp8 else ttnn.bfloat16
        nx_tb = 1088 if out_bfp8 else 2048
        nx_tt = ttnn.allocate_tensor_on_device(
            x_tt.shape, nx_dt, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        x_addr = x_tt.buffer_address()
        h_addr = h_tt.buffer_address()
        w_addr = w_tt.buffer_address()
        nx_addr = nx_tt.buffer_address()
        wx = 1 if write_x else 0
        ob8 = 1 if out_bfp8 else 0

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        c_rt = ttnn.RuntimeArgs()
        for x, y, start_r, n_r in self.coords:
            r_rt[x][y] = [x_addr, w_addr, start_r, n_r]
            w_rt[x][y] = [h_addr, nx_addr, start_r, n_r]
            c_rt[x][y] = [n_r]

        r_ct = [self.Wt, self.scaler_pack, wx, self.blk]
        r_ct.extend(ttnn.TensorAccessorArgs(x_tt).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(w_tt).get_compile_time_args())

        w_ct = [self.Wt, nx_tb, self.blk]
        w_ct.extend(ttnn.TensorAccessorArgs(h_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(nx_tt).get_compile_time_args())

        if out_bfp8:
            cbs = self.cbs_write_x_bfp8 if write_x else self.cbs_no_write_x_bfp8
        else:
            cbs = self.cbs_write_x if write_x else self.cbs_no_write_x

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "add_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "add_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "add_rmsnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[self.Wt, eps_bits, wx, ob8, self.blk], runtime_args=c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=self.fp32_acc, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        return ttnn.generic_op([x_tt, h_tt, w_tt, nx_tt], pdesc)


class FusedGLUOp:
    """110-core Dual-NOC L1 Fused SwiGLU / GLU op: [1, 1, H, 2*D] -> [1, 1, H, D].
    Applies act(first_half) * second_half directly in DST registers (zero L1 spill):
    - is_silu=True:  silu(a) * b   (FastConformer FFN SwiGLU)
    - is_silu=False: sigmoid(a) * b (FastConformer Conv GLU with swapped [b, a] weights)
    """

    def __init__(self, mesh, Mt, Wt, is_silu=True, in_bfp8=True, out_bfp8=True, two_pass=False):
        self.mesh = mesh
        self.Mt = Mt
        self.Wt = Wt
        self.is_silu = 1 if is_silu else 0
        self.in_dt = ttnn.bfloat8_b if in_bfp8 else ttnn.bfloat16
        self.out_dt = ttnn.bfloat8_b if out_bfp8 else ttnn.bfloat16
        self.in_tb = 1088 if in_bfp8 else 2048
        self.out_tb = 1088 if out_bfp8 else 2048

        all_cores = _all_cores(mesh)
        self.core_grid = all_cores
        bank_to_xy = _l1_bank_to_xy(mesh)
        self.num_banks = len(bank_to_xy)
        total_tiles = Mt * Wt
        self.bank_work = []
        self.c_rt = ttnn.RuntimeArgs()
        for bid, (cx, cy) in enumerate(bank_to_xy):
            nt = (total_tiles - bid + self.num_banks - 1) // self.num_banks if bid < total_tiles else 0
            self.bank_work.append((bid, cx, cy, nt))
            self.c_rt[cx][cy] = [nt]

        self.cbs = [
            _make_cb(0, 24, all_cores, self.in_tb, self.in_dt),   # cb_a (3x BLK=8)
            _make_cb(1, 24, all_cores, self.in_tb, self.in_dt),   # cb_b (3x BLK=8, 2 blocks pre-primed)
            _make_cb(16, 16, all_cores, self.out_tb, self.out_dt), # cb_out (2x BLK=8)
        ]

    def __call__(self, x_ab_tt, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        assert output_mem_config == ttnn.L1_MEMORY_CONFIG, "FusedGLUOp requires L1 interleaved output"
        s = x_ab_tt.shape
        out_shape = ttnn.Shape((s[0], s[1], s[2], s[3] // 2))
        out_tt = ttnn.allocate_tensor_on_device(
            out_shape, self.out_dt, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        in_addr = x_ab_tt.buffer_address()
        out_addr = out_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for bid, cx, cy, nt in self.bank_work:
            r_rt[cx][cy] = [in_addr, bid, nt]
            w_rt[cx][cy] = [in_addr, out_addr, bid, nt]

        r_ct = [self.Wt, self.in_tb, self.num_banks]
        r_ct.extend(ttnn.TensorAccessorArgs(x_ab_tt).get_compile_time_args())

        w_ct = [self.Wt, self.in_tb, self.out_tb, self.num_banks]
        w_ct.extend(ttnn.TensorAccessorArgs(x_ab_tt).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "fused_glu_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "fused_glu_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "fused_glu_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[self.is_silu], runtime_args=self.c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.LoFi if (self.in_tb == 1088 and self.out_tb == 1088) else ttnn.MathFidelity.HiFi2,
                        fp32_dest_acc_en=False, math_approx_mode=True
                    ),
                ),
            ],
            semaphores=[],
            cbs=self.cbs,
        )
        return ttnn.generic_op([x_ab_tt, out_tt], pdesc)


class DecEmbedNormOp:
    """110-core Fused Decoder Token Embedding + Layer-0 RMSNorm -> [1, 1, B, D=1024] L1 TILE (x, h).
    Replaces ttnn.embedding (40.5us) + ttnn.rms_norm (15.0us) = 55.5us with ONE ~15us kernel!
    """

    def __init__(self, mesh, B=110, D=1024):
        assert D == 1024
        self.mesh = mesh
        self.B = B
        self.D = D
        self.B_pad = -(-B // 32) * 32
        g = mesh.compute_with_storage_grid_size()
        n_avail = g.x * g.y
        self.n_cores = min(B, n_avail)
        assert B % self.n_cores == 0
        self.bpc = B // self.n_cores
        self.core_grid = ttnn.num_cores_to_corerangeset(self.n_cores, g, row_wise=True)
        self.coords = [(x, y, b) for b, (x, y) in enumerate([(x, y) for y in range(g.y) for x in range(g.x)][:self.n_cores])]
        # REDUCE_SCALAR multiplies by scaler twice (row + col) -> 1/sqrt(1024) = 1/32!
        bf16_u16 = struct.unpack("<H", struct.pack("<f", 1.0 / 32.0)[2:4])[0]
        self.scaler_pack = bf16_u16 | (bf16_u16 << 16)
        self._static_cbs = [
            _make_cb(0, max(2, self.bpc), self.core_grid, 2048),  # cb_x (double-buffered)
            _make_cb(1, 1, self.core_grid, 2048),                 # cb_w (1024 bf16 = 1 tile)
            _make_cb(2, 1, self.core_grid, 2048),                 # cb_scaler (1/32)
            _make_cb(3, 1, self.core_grid, 2048),                 # cb_sq
            _make_cb(4, 1, self.core_grid, 2048),                 # cb_rstd
            _make_cb(5, 1, self.core_grid, 2048),                 # cb_xn
            _make_cb(6, 1, self.core_grid, 4160),                 # cb_rscr ([0..4095]=tok, [4096..4127]=zeros)
            _make_cb(16, max(2, self.bpc), self.core_grid, 2048), # cb_h -> BRISC scatter
            _make_cb(17, 1, self.core_grid, 64),                  # cb_wscr (32B zeros)
        ]

    def __call__(self, tok_tt, emb_tt, w0_rm_tt, eps, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        x_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, self.B, self.D)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        h_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape((1, 1, self.B, self.D)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        tok_addr = tok_tt.buffer_address()
        emb_addr = emb_tt.buffer_address()
        w0_addr = w0_rm_tt.buffer_address()
        x_addr = x_out.buffer_address()
        h_addr = h_out.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, b in self.coords:
            r_rt[x][y] = [tok_addr, emb_addr, w0_addr, x_addr, b]
            w_rt[x][y] = [h_addr, b]

        r_ct = [self.scaler_pack, self.B, self.B_pad, self.bpc, self.n_cores]
        for t in (tok_tt, emb_tt, w0_rm_tt, x_out):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        w_ct = [self.B, self.B_pad, self.bpc, self.n_cores]
        w_ct.extend(ttnn.TensorAccessorArgs(h_out).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_embed_norm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_embed_norm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_embed_norm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[eps_bits, self.bpc], runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=[],
            cbs=self._static_cbs,
        )
        ttnn.generic_op([tok_tt, emb_tt, w0_rm_tt, x_out, h_out], pdesc)
        return x_out, h_out


class CrossKVFillOp:
    """110-core Dual-NOC Fused Cross-KV Head Split + K-RMSNorm (BFP8_B) + V Quantize (BFP4_B) + Paged Pool Fill.
    Replaces 6 TT-NN ops per layer (24 ops total: nlp_create_qkv_heads, rmsnorm, 2x typecast, 2x paged_fill_cache)
    by reading L1 TILE ckv [1, 1, B_enc*Tp, 2*D] directly and writing into DRAM cross_k_pool/cross_v_pool.
    """

    def __init__(self, mesh, B_enc=10, Tp=448, H=8, hd=128):
        assert Tp % 32 == 0 and Tp <= 448 and H == 8 and hd == 128
        self.mesh = mesh
        self.B_enc = B_enc
        self.Tp = Tp
        self.t_tiles = Tp // 32
        self.H = H
        total_units = B_enc * self.t_tiles * H  # 10 * 14 * 8 = 1120 (or 1040 for Tp=416)
        all_cores = _all_cores(mesh)
        _, core_grid, g1, g2, w1, w2 = ttnn.split_work_to_cores(all_cores, total_units)
        self.core_grid = core_grid
        self.coords = _core_list(g1, w1, g2, w2)
        bf16_u16 = struct.unpack("<H", struct.pack("<f", 1.0 / float(hd))[2:4])[0]
        self.scaler_pack = bf16_u16 | (bf16_u16 << 16)
        ps_bytes = max(64, ((B_enc * 4 + 63) // 64) * 64)
        max_u = max(w1, w2)
        self._static_cbs = [
            _make_cb(0, max_u * 4, core_grid, 2048, ttnn.bfloat16),   # cb_k_in (all num_u*4 K tiles)
            _make_cb(1, max_u * 4, core_grid, 2048, ttnn.bfloat16),   # cb_v_in (all num_u*4 V tiles)
            _make_cb(2, 4, core_grid, 2048, ttnn.bfloat16),           # cb_w (ckn row-0)
            _make_cb(3, 1, core_grid, 2048, ttnn.bfloat16),           # cb_scaler (1/128)
            _make_cb(4, 1, core_grid, 256, ttnn.bfloat16),            # cb_w_rm (compact 256B ckn)
            _make_cb(5, max_u * 4, core_grid, 2048, ttnn.bfloat16),   # cb_sq
            _make_cb(6, max_u, core_grid, 2048, ttnn.bfloat16),       # cb_rstd
            _make_cb(7, max_u * 4, core_grid, 2048, ttnn.bfloat16),   # cb_kn
            _make_cb(16, 16, core_grid, 1088, ttnn.bfloat8_b),        # cb_k_out (pipelined BFP8)
            _make_cb(17, 16, core_grid, 576, ttnn.bfloat4_b),         # cb_v_out (pipelined BFP4)
            _make_cb(18, 1, core_grid, ps_bytes, ttnn.int32),         # cb_ps (pool_slots)
        ]
        self._static_cbs_k4 = [
            cb if cb.format_descriptors[0].buffer_index != 16 else _make_cb(16, 16, core_grid, 576, ttnn.bfloat4_b)
            for cb in self._static_cbs
        ]
        self.c_rt = ttnn.RuntimeArgs()
        for x, y, _st, nu in self.coords:
            self.c_rt[x][y] = [nu]

    def __call__(self, ckv_tt, ckn_rm_tt, pool_slots_tt, cross_k_pool_tt, cross_v_pool_tt, eps):
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        ckv_addr = ckv_tt.buffer_address()
        ckn_addr = ckn_rm_tt.buffer_address()
        ps_addr = pool_slots_tt.buffer_address()
        kp_addr = cross_k_pool_tt.buffer_address()
        vp_addr = cross_v_pool_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, start_u, num_u in self.coords:
            r_rt[x][y] = [ckv_addr, ckn_addr, start_u, num_u]
            w_rt[x][y] = [kp_addr, vp_addr, ps_addr, start_u, num_u]

        r_ct = [self.scaler_pack]
        r_ct.extend(ttnn.TensorAccessorArgs(ckv_tt).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(ckn_rm_tt).get_compile_time_args())

        k_is_bfp4 = (cross_k_pool_tt.dtype == ttnn.bfloat4_b)
        w_ct = [576 if k_is_bfp4 else 1088, self.t_tiles]
        w_ct.extend(ttnn.TensorAccessorArgs(cross_k_pool_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(cross_v_pool_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(pool_slots_tt).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "cross_kv_fill_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "cross_kv_fill_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "cross_kv_fill_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[eps_bits], runtime_args=self.c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=[],
            cbs=self._static_cbs_k4 if k_is_bfp4 else self._static_cbs,
        )
        ttnn.generic_op([ckv_tt, ckn_rm_tt, pool_slots_tt, cross_k_pool_tt, cross_v_pool_tt], pdesc)


class DecAddRMSNormOp:
    """110-core Dual-NOC Bank-Staggered Decoder Fused Add + RMSNorm -> [1, 1, B, D=1024] L1 TILE.
    Uses all 110 cores (1 batch row = 1 32x32 tile with REDUCE_SCALAR) instead of 4 cores!
    """

    def __init__(self, mesh, B=110, D=1024):
        assert D == 1024
        self.mesh = mesh
        self.B = B
        self.D = D
        self.B_pad = -(-B // 32) * 32
        g = mesh.compute_with_storage_grid_size()
        n_avail = g.x * g.y
        self.n_cores = min(B, n_avail)
        assert B % self.n_cores == 0
        self.bpc = B // self.n_cores
        self.core_grid = ttnn.num_cores_to_corerangeset(self.n_cores, g, row_wise=True)
        self.coords = [(x, y, b) for b, (x, y) in enumerate([(x, y) for y in range(g.y) for x in range(g.x)][:self.n_cores])]
        bf16_u16 = struct.unpack("<H", struct.pack("<f", 1.0 / 32.0)[2:4])[0]
        self.scaler_pack = bf16_u16 | (bf16_u16 << 16)
        nb4 = min(4, self.bpc)
        self._static_cbs = [
            _make_cb(0, self.bpc, self.core_grid, 2048),               # cb_x (pipelined BPC tiles)
            _make_cb(1, self.bpc, self.core_grid, 2048),               # cb_h (pipelined BPC tiles)
            _make_cb(2, 1, self.core_grid, 2048),                      # cb_w
            _make_cb(3, 1, self.core_grid, 2048),                      # cb_scaler (1/32)
            _make_cb(4, self.bpc, self.core_grid, 2048),               # cb_sum (NCRISC reads directly!)
            _make_cb(5, nb4, self.core_grid, 2048),                    # cb_sq (4-tile batch)
            _make_cb(6, nb4, self.core_grid, 2048),                    # cb_rstd (4-tile batch)
            _make_cb(16, self.bpc, self.core_grid, 32, ttnn.uint32),   # cb_x_done -> NCRISC sync
            _make_cb(17, self.bpc, self.core_grid, 2048),              # cb_nx   -> BRISC
            _make_cb(18, 1, self.core_grid, 64),                       # cb_wscr (32B zeros)
        ]

    def __call__(self, x_tt, h_tt, w_rm_tt, eps, write_x=True, output_mem_config=ttnn.L1_MEMORY_CONFIG):
        nx_tt = ttnn.allocate_tensor_on_device(
            x_tt.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, output_mem_config
        )
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        wx = 1 if write_x else 0
        x_addr = x_tt.buffer_address()
        h_addr = h_tt.buffer_address()
        w_addr = w_rm_tt.buffer_address()
        nx_addr = nx_tt.buffer_address()

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, b in self.coords:
            r_rt[x][y] = [x_addr, w_addr, b]
            w_rt[x][y] = [h_addr, nx_addr, b]

        r_ct = [self.scaler_pack, wx, self.bpc, self.n_cores]
        r_ct.extend(ttnn.TensorAccessorArgs(x_tt).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(w_rm_tt).get_compile_time_args())

        w_ct = [self.B, self.B_pad, self.bpc, self.n_cores]
        w_ct.extend(ttnn.TensorAccessorArgs(h_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(nx_tt).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_add_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_add_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "dec_add_rmsnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[eps_bits, wx, self.bpc], runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ],
            semaphores=[],
            cbs=self._static_cbs,
        )
        ttnn.generic_op([x_tt, h_tt, w_rm_tt, nx_tt], pdesc)
        return nx_tt


class LMArgmaxOp:
    """110-core Fused Dual-NOC LM Head + Argmax over h [1, 1, B, 1024] BF16 L1 (B = 110, 220, 330, 440 or 550)
    @ lm_nk [1, 1, 16384, 1024] (BF16 or BFP8_B, contiguous [Nt=512, Kt=32] tile-grid) DRAM
    -> [B, 16] uint32 RM DRAM.
    Zero extra DRAM reads of self.lm at B=220 (reuses L1 cb_w0/cb_w1 across m=0..3 and m=4..6)!
    """

    def __init__(self, mesh, B=110, D=1024, V=16384, bfp8=True, h_bfp8=False, fidelity=None):
        assert B in (110, 220, 330, 440, 550) and D == 1024 and V == 16384
        self.mesh = mesh
        self.B = B
        self.D = D
        self.V = V
        self.Mt = (B + 31) // 32
        self.rows_per_root = B // 10
        self.stride_u32 = ((self.rows_per_root + 15) // 16) * 16
        self.bfp8 = bfp8
        self.h_bfp8 = bool(h_bfp8)
        self.h_dtype = ttnn.bfloat8_b if self.h_bfp8 else ttnn.bfloat16
        self.h_tile_b = 1088 if self.h_bfp8 else 2048
        self.w_dtype = ttnn.bfloat8_b if bfp8 else ttnn.bfloat16
        self.w_tile_b = 1088 if bfp8 else 2048
        self.fidelity = fidelity if fidelity is not None else (
            ttnn.MathFidelity.LoFi if bfp8 else ttnn.MathFidelity.HiFi4
        )
        g = mesh.compute_with_storage_grid_size()
        assert g.x == 11 and g.y == 10
        self.core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))})
        p0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        p1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(10, 9))
        self.mcast_box = (int(p0.x), int(p0.y), int(p1.x), int(p1.y))

        roots = []
        for rx in range(10):
            rp = mesh.worker_core_from_logical_core(ttnn.CoreCoord(rx, 0))
            roots.append(int(rp.x) | (int(rp.y) << 16))
        self.roots = roots

        # Assign n_cols=4 to cid 0..37 (including Core 0 + all 10 roots!) and n_cols=5 to cid 38..109
        self.cores = []
        col = 0
        for cid in range(110):
            x, y = cid % 11, cid // 11
            n_cols = 4 if cid < 38 else 5
            self.cores.append((x, y, cid, col, n_cols))
            col += n_cols
        assert col == 512

        self.c_rt = ttnn.RuntimeArgs()
        for x, y, _cid, _cs, n_cols in self.cores:
            self.c_rt[x][y] = [n_cols]

        stride_b = self.stride_u32 * 4
        self.cbs = [
            _make_cb(0, self.Mt * 32, self.core_grid, self.h_tile_b, self.h_dtype), # cb_h (Mt*32 tiles)
            _make_cb(1, 32 if self.B < 550 else 16, self.core_grid, self.w_tile_b, self.w_dtype),  # cb_w0
            _make_cb(2, 32 if self.B < 550 else 16, self.core_grid, self.w_tile_b, self.w_dtype),  # cb_w1
            _make_cb(3, 1,   self.core_grid, 2048, ttnn.bfloat16),          # cb_scaler (1.0f)
            _make_cb(4, 5 * self.Mt, self.core_grid, 2048, ttnn.bfloat16),  # cb_logits ([5, Mt] BF16)
            _make_cb(5, 1,   self.core_grid, 2048, ttnn.bfloat16),          # cb_rowmax_done (rowmax written into cb_h!)
            _make_cb(6, 1,   self.core_grid, 10 * stride_b),                # cb_part (cb_gather aliased at logits+4*Mt*2048!)
        ]
        self.sems = [
            ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=self.core_grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_type=ttnn.CoreType.WORKER, core_ranges=self.core_grid, initial_value=0),
        ]

    def __call__(self, h_tt, lm_tt):
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape((self.B, 16)), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        h_addr = h_tt.buffer_address()
        lm_addr = lm_tt.buffer_address()
        out_addr = out_tt.buffer_address()
        mx0, my0, mx1, my1 = self.mcast_box
        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9 = self.roots

        r_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for x, y, cid, col_start, n_cols in self.cores:
            r_rt[x][y] = [h_addr, lm_addr, out_addr, cid, col_start, n_cols, mx0, my0, mx1, my1, r0, r1, r2, r3, r4]
            w_rt[x][y] = [lm_addr, out_addr, cid, col_start, n_cols, r5, r6, r7, r8, r9]

        r_ct = [self.B, self.V, 0, 1, self.w_tile_b, self.Mt, self.rows_per_root, self.stride_u32, self.h_tile_b]
        r_ct.extend(ttnn.TensorAccessorArgs(h_tt).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(lm_tt).get_compile_time_args())
        r_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())

        w_ct = [self.B, self.V, 1, self.w_tile_b, self.Mt, self.rows_per_root, self.stride_u32]
        w_ct.extend(ttnn.TensorAccessorArgs(lm_tt).get_compile_time_args())
        w_ct.extend(ttnn.TensorAccessorArgs(out_tt).get_compile_time_args())

        pdesc = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "lm_argmax_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=r_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "lm_argmax_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=w_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(_KDIR, "lm_argmax_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.core_grid, compile_time_args=[self.Mt], runtime_args=self.c_rt,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=self.fidelity,
                        fp32_dest_acc_en=True,
                        math_approx_mode=False,
                    ),
                ),
            ],
            semaphores=self.sems,
            cbs=self.cbs,
        )
        return ttnn.generic_op([h_tt, lm_tt, out_tt], pdesc)



