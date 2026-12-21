// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute (matmul cores). Per ring step t = 0 .. G-1, over the whole K (nkb K-windows of kb):
//   the main block m_c x wc (columns 0 .. wc-1 of the core's m_c x n_c block, row stride n_c) and, on a core that
//   holds a strip of a leftover owner-block column (grid balance, host planner), the strip erh x 1 (rows
//   er0 .. er0+erh-1, block column wc). Both accumulate in fp32 into the step's interm block (reserved once before the
//   K-loop, pushed once after): per K-window and subblock one matmul_block_k call (all kb inner steps, Blackhole row
//   MOP), packed with packer L1 accumulation (plain for the first window). Then:
//   t == 0     (chain start): copy interm -> cb_send (bf16), the partial to forward.
//   t >= 1     (relay / own block): add the arrival (the upstream chip's running sum for the same tiles, bf16) in fp32
//              DEST and pack bf16 into cb_send.
// Every cross-device addition accumulates in fp32 DEST (fp32_dest_acc_en forced on by the host).
// Tile order everywhere is row-major within the block (row stride n_c), as the ports and the writer address it. Pad
// positions (columns >= wc outside the strip rows) are never computed, sent or written.
//
// Output tail (Perf 2, perf_experiments/output_tail_v2): at the last step (the chip's own block, written to the output)
// the last tail_lag K-windows run part by part instead of all rows at once: part 1 (row groups [0, tail_h / sb_h) and
// the strip chunks whose first row is < tail_h) finishes its K first, gets the arrival added and is pushed into
// cb_send, where the writer (BRISC / NoC1) and the reader (NCRISC / NoC0) stream its rows to the output while part 2
// (the other rows) still runs those windows. No re-feed: the trailing windows stay in the act / W CBs (the host enables
// the split only when they sit there contiguously and the block has >= 2 row groups; the read pointer stays on the
// first of them, part 2 re-reads them at offsets) and are popped after part 2. Per tile the arithmetic and its order
// are unchanged (window 0 plain, windows 1.. L1-accumulated, then the fp32 add): bit-identical to the one-part step.
// Measured (perf case, fastest chip, with the streamed write over both NoCs): 1085.7 -> 1071.4 us; the write tail
// after the last compute (BRISC / NCRISC end - TRISC end) 20.5-22.4 -> 7.4-9.2 us.
//
// RAW LLK — measured helper bypass (do NOT "fix" back to compute_kernel_lib::matmul_block). The helper is
// K-block-outer / subblock-inner and issues one ckernel::matmul_block LLK call per inner-dim step (8 per K-window and
// subblock), has no row-MOP mode, and computes one rectangle of equal subblocks per call (the strip is a second,
// differently shaped rectangle that must run inside the same K-window: the windows are popped per K-block).
// Measured (perf_experiments/mm_compute_inner_loop, single core, HiFi2 fp32 DEST, per ring step): 8x6 block: helper
// 340.2 us, this loop with 2x2 313.0, with 4x1 308.5 (SOL 300.4); 8x5 + 2x1 strip block: 272.8 (SOL 262.8; the helper
// cannot express it, 8x5 alone 283.5). Whole op (fastest chip): helper 1399.7 us, this loop on the 8x6 split 1275.2.
// The strip (sh x 1 subblocks) runs inside every K-window with NO matmul re-init (Blackhole row MOP): its unpack is
// the !reuse_a path of _llk_unpack_AB_matmul_ forced (one in1 tile to SrcA, the main init's unpack MOP streams sh in0
// row tiles; for sh == 1 the LLK would pick the other path, whose unpack replay the main's init did not load), and its
// math issues the main init's row MOP by hand for sh rows (per tile and fidelity phase the MOP's 15-MVMUL replay + the
// tile's last MVMUL): same MVMULs, same DEST rows, same order — bit-identical. matmul_block_init / matmul_block_k
// cannot do this: the row MOP's tile count is fixed at init (every call must pass the init's ct_dim / rt_dim), so a
// strip through them needs two full unpack + math re-inits per K-window (mop_sync, replay and MOP reprogram), and the
// public unpack picks its path from ct_dim >= rt_dim. The FW matmul throttle (odd MEM_L1_ARC_FW_SCRATCH) is handled
// like matmul_block_k does: the strip runs the throttled per-tile MOP for its own dims and the next main call re-inits.
// Measured (perf_experiments/strip_compute/bench, single core, per ring step, matmul only): 8x5 alone 253.84 us;
// 8x5 + 2x1 strip with the two re-inits 270.65 -> 267.63 here (strip SOL 12.5); 8x5 + 1x1 strip 264.42 -> 261.37
// (strip SOL 6.26); bit-identical, also under a forced throttle pattern. Non-Blackhole keeps the re-init path.
// Whole op (perf case, fastest chip): flat on the NCRISC A + W feed (1126.89 -> 1129.14 us: the feed paced the grid);
// with the W feed on BRISC (Perf 2) the strip cores pace it and this path measured 1114.58 -> 1103.16 us.
// Also raw: `llk_pack_reconfig_l1_acc` (per-window accumulate switch; reset before the copy / add, which do not).

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

// Stage zones (permanent): compiled in when the host sets MRS_STAGE_ZONES (env TT_MRS_ZONES=1). Off by default:
// with them every call logs ~10 zones per RISC and the 600-call perf protocol overflows the profiler buffer.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif
// Per-step wait accounting (Perf 2): a per-K-window zone would exhaust the 250-marker budget (132 windows per call),
// so the waits are summed in cycles over a step and emitted once per step as timestamped data. Only the UNPACK
// thread's wait sums are waits (cb_wait_front is compiled into unpack only); CMP-THR counts, on the MATH thread, the
// K-windows run with the firmware's matmul throttle flag set (MEM_L1_ARC_FW_SCRATCH odd).
#if defined(MRS_STAGE_ZONES)
#define MRS_CLK() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define MRS_TIMED(acc, stmt)               \
    {                                      \
        const uint32_t mrs_t0_ = MRS_CLK(); \
        stmt;                              \
        acc += MRS_CLK() - mrs_t0_;        \
    }
#define MRS_EMIT(name, value) DeviceTimestampedData(name, static_cast<uint64_t>(value))
#else
#define MRS_TIMED(acc, stmt) stmt
#define MRS_EMIT(name, value)
#endif

#if defined(ARCH_BLACKHOLE)
// The strip (sh x 1 subblocks at one block column) on the main init's matmul state, without a re-init. main_reuse_a
// is the main subblock's orientation (ct_dim >= rt_dim: the unpack MOP streams in1 tiles across a row and one in0
// tile is unpacked per row; else one in1 tile per column and the MOP streams in0 row tiles), which fixed the unpack
// replay the main's init loaded; the strip follows it.
#ifdef TRISC_UNPACK
// Per inner step k: (!main_reuse_a) one in1 (W) tile to SrcA, then the unpack MOP streams the sh in0 (A) row tiles
// (row stride kt_dim) to SrcB — the !reuse_a path of _llk_unpack_AB_matmul_, also for sh == 1, where the LLK would
// pick the other path; (main_reuse_a) per strip row one in0 tile to SrcB, then the MOP streams the one in1 tile — the
// reuse_a path for (ct_dim 1, rt_dim sh), where the LLK would pick the !reuse_a path for sh > 1.
template <bool main_reuse_a, uint32_t sh, uint32_t kt_dim, uint32_t k_steps, uint32_t in1_k_stride>
inline void mrs_strip_unpack(uint32_t cb_in0, uint32_t cb_in1, uint32_t idx0, uint32_t idx1) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t id0 = get_operand_id(cb_in0);  // in0 -> SrcB
    const uint32_t id1 = get_operand_id(cb_in1);  // in1 -> SrcA
    const uint32_t base0 = get_local_cb_interface(id0).fifo_rd_ptr - 1;
    const uint32_t base1 = get_local_cb_interface(id1).fifo_rd_ptr - 1;
    const uint32_t ts0 = get_local_cb_interface(id0).fifo_page_size;
    const uint32_t ts1 = get_local_cb_interface(id1).fifo_page_size;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    if constexpr (!main_reuse_a) {
        TTI_MULDMAREG(0, p_gpr_unpack::TMP_LO, p_gpr_unpack::TILE_SIZE_B, p_gpr_unpack::KT_DIM);  // in0 row step
    }
    for (uint32_t k = 0; k < k_steps; ++k) {
        const uint32_t addr1 = base1 + ts1 * (idx1 + k * in1_k_stride);
        for (uint32_t t = 0; t < (main_reuse_a ? sh : 1); ++t) {
            const uint32_t addr0 = base0 + ts0 * (idx0 + k + t * kt_dim);
            wait_for_next_context(2);
            _llk_unpack_configure_addresses_(addr1, addr0, cfg);
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            if constexpr (main_reuse_a) {
                TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE,
                           0, 0, 0, 0, 1);
                TT_MOP(0, 0, unp_cfg_context == 0 ? 0 : 0xff);  // the one in1 tile of the strip row
            } else {
                TTI_UNPACR(p_srcs::SrcA, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE,
                           0, 0, 0, 0, 1);
                TT_MOP(0, sh - 1, unp_cfg_context == 0 ? 0 : 0xff);  // the sh in0 row tiles
            }
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }
    }
}
#endif
#ifdef TRISC_MATH
// The strip's math: the main init's row MOP (outer loop = the reuse row's tiles, inner = fidelity phases, ops = the
// 15-MVMUL replay + the tile's last MVMUL) issued by hand for the strip's tiles — no MOP reprogram, no mop_sync.
// !main_reuse_a: one reuse column of sh tiles (SrcB released per tile, DEST steps one tile through ADDR_MOD_6);
// main_reuse_a: sh reuse rows of one tile each (both sources released per tile, DEST offset per row).
// Under the FW throttle: the throttled per-tile MOP, as matmul_block_k would, initialised for dims whose source
// release order matches the unpack above ((1, sh): SrcA held down the column; (1, 1) per row and step: both released
// per tile); status 2 makes the next main call re-init.
template <bool main_reuse_a, uint32_t sh, uint32_t k_steps, uint32_t sb_w, uint32_t sb_h>
inline void mrs_strip_math(uint32_t cb_in0, uint32_t cb_in1) {
    using namespace ckernel;
    if (*throttle_ptr % 2) {
        if constexpr (main_reuse_a) {
            llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE_MAX>(cb_in0, cb_in1, 0, 1, 1);
            for (uint32_t k = 0; k < k_steps; ++k) {
                for (uint32_t t = 0; t < sh; ++t) {
                    llk_math_matmul<MATH_FIDELITY, MM_THROTTLE_MAX>(t, 1, 1, 1);
                }
            }
        } else {
            llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE_MAX>(cb_in0, cb_in1, 0, 1, sh);
            llk_math_matmul<MATH_FIDELITY, MM_THROTTLE_MAX>(0, 1, sh, k_steps);
        }
        throttled_mop_status = 2;
        return;
    }
    if (throttled_mop_status != 0) {  // a throttled call left its MOP: back to the main's row MOP
        llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, true>(cb_in0, cb_in1, 0, sb_w, sb_h);
        throttled_mop_status = 0;
    }
    constexpr uint32_t phases = math::is_high_fidelity(MATH_FIDELITY) ? static_cast<uint32_t>(MATH_FIDELITY) : 1;
    constexpr uint32_t replay_len = 16 - 1;  // full 32x32 tiles; the row MOP issues the tile's last MVMUL itself
    if constexpr (!main_reuse_a) {
        matmul_row_mop_set_next_tile_addrmod(1, sh);  // ADDR_MOD_6: DEST to the next row tile (ct_dim 1)
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
    for (uint32_t k = 0; k < k_steps; ++k) {
        for (uint32_t t = 0; t < sh; ++t) {
            if constexpr (main_reuse_a) {
                math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(t);
            }
            for (uint32_t p = 0; p < phases; ++p) {
                TTI_REPLAY(math::replay_buf_offset, replay_len, 0, 0);
                if (p + 1 < phases) {
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);  // next phase, DEST back to the tile base
                } else if (!main_reuse_a && t + 1 < sh) {
                    TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_6, 0);  // release this row's SrcB, DEST to the next tile
                } else {
                    TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);  // release both, counters to the block base
                }
            }
        }
    }
    if constexpr (!main_reuse_a) {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);  // the invariant
    }
}
#endif
#endif

void kernel_main() {
    using namespace compute_kernel_lib;
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_interm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(4);
    constexpr uint32_t m_c = get_compile_time_arg_val(5);
    constexpr uint32_t n_c = get_compile_time_arg_val(6);  // block row stride (and W window width)
    constexpr uint32_t kb = get_compile_time_arg_val(7);
    constexpr uint32_t nkb = get_compile_time_arg_val(8);
    constexpr uint32_t sb_h = get_compile_time_arg_val(9);
    constexpr uint32_t sb_w = get_compile_time_arg_val(10);
    constexpr uint32_t steps = get_compile_time_arg_val(11);
    constexpr uint32_t wc = get_compile_time_arg_val(12);   // main block columns computed
    constexpr uint32_t erh = get_compile_time_arg_val(13);  // strip rows (0: no strip)
    constexpr uint32_t sh = get_compile_time_arg_val(14);   // strip subblock rows (divides erh, fits DEST)
    constexpr bool row_mop = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t tail_lag = get_compile_time_arg_val(16);  // trailing K-windows of the last step run per part
    constexpr uint32_t tail_h = get_compile_time_arg_val(17);    // rows of part 1 (whole row groups; m_c: one part)
    constexpr uint32_t block = m_c * n_c;
    constexpr uint32_t a_win = m_c * kb;
    constexpr uint32_t w_win = kb * n_c;
    constexpr uint32_t n_rg = m_c / sb_h;
    constexpr uint32_t n_sbc = wc / sb_w;
    static_assert(m_c % sb_h == 0 && wc % sb_w == 0, "subblock must tile the main block");
    static_assert(erh == 0 || (erh % sh == 0 && wc < n_c), "strip must tile its rows and fit the block row");
    // the row MOP's init fixes (ct_dim, rt_dim): a strip subblock of another shape runs on the main's state by hand
    // (Blackhole) or re-inits around itself
    constexpr bool strip_reinit = erh > 0 && (sh != sb_h || sb_w != 1);
    [[maybe_unused]] constexpr bool main_reuse_a = sb_w >= sb_h;  // the main init's unpack / MOP orientation
    // output tail: the last step's trailing windows run part by part (host `_tail_lag` / `tail_h`; 0 / m_c: one part)
    constexpr bool tail_parts = tail_lag > 0 && tail_h > 0 && tail_h < m_c && steps >= 2;
    static_assert(!tail_parts || (tail_h % sb_h == 0 && tail_lag < nkb), "tail part 1 must be whole row groups");
    constexpr uint32_t n_rg1 = tail_parts ? tail_h / sb_h : n_rg;

    const uint32_t er0 = get_arg_val<uint32_t>(0);  // strip's first row in the block

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_w, cb_interm);

    CircularBuffer act_buf(cb_act), w_buf(cb_w), interm_buf(cb_interm);
    DataflowBuffer interm_dfb(cb_interm), arrival_dfb(cb_arrival), send_dfb(cb_send);

    auto matmul_init = [&]() {
        reconfig_data_format(cb_w, cb_act);  // matmul: srcA = in1 (W), srcB = in0 (A)
        PACK((pack_reconfig_data_format(cb_interm)));
        ckernel::matmul_block_init<row_mop>(cb_act, cb_w, false, sb_w, sb_h, kb);
    };

    // One K-window: the main block's row groups [rg0, rg1) and the strip subblocks of part `sel` (0: all; 1: those
    // whose first row is < tail_h; 2: the others), the window's A / W at tile offsets a_off / w_off from the CB fronts,
    // each tile packed into interm at block row r - row_shift (a part pushed earlier moved the interm write pointer
    // by row_shift rows).
    auto window = [&](uint32_t a_off, uint32_t w_off, uint32_t rg0, uint32_t rg1, uint32_t sel, uint32_t row_shift) {
        for (uint32_t rg = rg0; rg < rg1; ++rg) {
            for (uint32_t sc = 0; sc < n_sbc; ++sc) {
                const uint32_t r0 = rg * sb_h, c0 = sc * sb_w;
                tile_regs_acquire();
#ifndef SKIP_COMPUTE
                // all kb inner-dim steps of the window: in0 row stride kb, in1 row stride n_c
                ckernel::matmul_block_k<row_mop>(
                    cb_act, cb_w, a_off + r0 * kb, w_off + c0, 0, false, sb_w, sb_h, kb, kb, n_c);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < sb_h; ++r) {
                    for (uint32_t c = 0; c < sb_w; ++c) {
                        pack_tile<true>(r * sb_w + c, cb_interm, (r0 + r - row_shift) * n_c + c0 + c);
                    }
                }
                tile_regs_release();
            }
        }
        if constexpr (erh > 0) {
            // the strip's chunks of this part: chunk r (block rows er0 + r .. + sh) belongs to the part of its first row
            const uint32_t split = er0 >= tail_h ? 0 : (tail_h - er0 < erh ? tail_h - er0 : erh);
            uint32_t r_lo = 0, r_hi = erh;
            if (sel == 1) {
                r_hi = (split + sh - 1) / sh * sh;
            } else if (sel == 2) {
                r_lo = (split + sh - 1) / sh * sh;
            }
            if (r_lo >= r_hi) {
                return;
            }
#if defined(ARCH_BLACKHOLE)
            if constexpr (row_mop && strip_reinit) {
                // no re-init: the strip runs on the main's unpack MOP and (issued by hand) its row MOP
                for (uint32_t r = r_lo; r < r_hi; r += sh) {
                    tile_regs_acquire();
#ifndef SKIP_COMPUTE
                    UNPACK((mrs_strip_unpack<main_reuse_a, sh, kb, kb, n_c>(
                        cb_act, cb_w, a_off + (er0 + r) * kb, w_off + wc)));
                    MATH((mrs_strip_math<main_reuse_a, sh, kb, sb_w, sb_h>(cb_act, cb_w)));
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < sh; ++i) {
                        pack_tile<true>(i, cb_interm, (er0 + r + i - row_shift) * n_c + wc);
                    }
                    tile_regs_release();
                }
            } else
#endif
            {
                if constexpr (strip_reinit) {
                    ckernel::matmul_block_init<row_mop>(cb_act, cb_w, false, 1, sh, kb);
                }
                for (uint32_t r = r_lo; r < r_hi; r += sh) {
                    tile_regs_acquire();
#ifndef SKIP_COMPUTE
                    ckernel::matmul_block_k<row_mop>(
                        cb_act, cb_w, a_off + (er0 + r) * kb, w_off + wc, 0, false, 1, sh, kb, kb, n_c);
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < sh; ++i) {
                        pack_tile<true>(i, cb_interm, (er0 + r + i - row_shift) * n_c + wc);
                    }
                    tile_regs_release();
                }
                if constexpr (strip_reinit) {
                    ckernel::matmul_block_init<row_mop>(cb_act, cb_w, false, sb_w, sb_h, kb);
                }
            }
        }
    };

    // One step's matmul into the interm block (fp32, packer L1 accumulation over the K-windows), all but the last
    // `lag` windows (those stay in the act / W CBs, unpopped, for the caller).
    [[maybe_unused]] uint32_t wait_a = 0, wait_w = 0, throttled = 0;
    auto matmul_windows = [&](uint32_t lag) {
        wait_a = 0;
        wait_w = 0;
        throttled = 0;
        interm_buf.reserve_back(block);
        for (uint32_t b = 0; b + lag < nkb; ++b) {
            MRS_TIMED(wait_a, act_buf.wait_front(a_win));
            MRS_TIMED(wait_w, w_buf.wait_front(w_win));
#if defined(MRS_STAGE_ZONES) && defined(TRISC_MATH)
            throttled += *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_L1_ARC_FW_SCRATCH) & 1;
#endif
            PACK((llk_pack_reconfig_l1_acc(b == 0 ? 0 : 1)));
            window(0, 0, 0, n_rg, 0, 0);
            act_buf.pop_front(a_win);
            w_buf.pop_front(w_win);
        }
    };
    auto emit_waits = [&]() {
        MRS_EMIT("CMP-WAIT-A", wait_a);
        MRS_EMIT("CMP-WAIT-W", wait_w);
        MRS_EMIT("CMP-THR", throttled);
    };
    auto matmul_step = [&]() {
        matmul_windows(0);
        interm_buf.push_back(block);
        PACK((llk_pack_reconfig_l1_acc(0)));  // the copy / add pack plainly
        emit_waits();
    };

    matmul_init();
    for (uint32_t t = 0; t < steps; ++t) {
        if (t == 0) {
            {
                MaybeDeviceZoneScope("CMP-MM-START");
                matmul_step();
            }
            MaybeDeviceZoneScope("CMP-COPY");
            copy<input(cb_interm), output(cb_send)>(IterationShape::tiles(block), interm_dfb, send_dfb);
        } else {
            bool two_parts = false;
            if constexpr (tail_parts) {
                two_parts = t + 1 == steps;
            }
            if (!two_parts) {
                {
                    MaybeDeviceZoneScope("CMP-MM");
                    matmul_step();
                }
                {
                    // the arrival wait hoisted out of the add helper (its own per-tile waits are then immediate)
                    MaybeDeviceZoneScope("CMP-WAIT-ARR");
                    cb_wait_front(cb_arrival, block);
                }
                MaybeDeviceZoneScope("CMP-ADD");
                add<input(cb_interm), input(cb_arrival), output(cb_send)>(
                    IterationShape::tiles(block), interm_dfb, arrival_dfb, send_dfb);
            } else if constexpr (tail_parts) {
                // The last step (the chip's own block) in two parts: all windows but the trailing tail_lag for every
                // row, then the trailing windows for part 1 (rows < tail_h), part 1's add (its rows reach cb_send and
                // the writers), then the trailing windows for part 2 and its add. The trailing windows stay in the
                // act / W CBs (no re-feed): the host enables the split only when they sit there contiguously.
                constexpr uint32_t p1 = tail_h * n_c;
                {
                    MaybeDeviceZoneScope("CMP-MM");
                    matmul_windows(tail_lag);
                    for (uint32_t j = 0; j < tail_lag; ++j) {
                        MRS_TIMED(wait_a, act_buf.wait_front((j + 1) * a_win));
                        MRS_TIMED(wait_w, w_buf.wait_front((j + 1) * w_win));
#if defined(MRS_STAGE_ZONES) && defined(TRISC_MATH)
                        throttled += *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(MEM_L1_ARC_FW_SCRATCH) & 1;
#endif
                        PACK((llk_pack_reconfig_l1_acc(1)));
                        window(j * a_win, j * w_win, 0, n_rg1, 1, 0);
                    }
                    interm_buf.push_back(p1);
                    PACK((llk_pack_reconfig_l1_acc(0)));
                }
                {
                    MaybeDeviceZoneScope("CMP-WAIT-ARR");
                    cb_wait_front(cb_arrival, block);
                }
                {
                    MaybeDeviceZoneScope("CMP-ADD");
                    add<input(cb_interm), input(cb_arrival), output(cb_send)>(
                        IterationShape::tiles(p1), interm_dfb, arrival_dfb, send_dfb);
                }
                {
                    MaybeDeviceZoneScope("CMP-MM-T2");
                    matmul_init();
                    for (uint32_t j = 0; j < tail_lag; ++j) {
                        PACK((llk_pack_reconfig_l1_acc(1)));
                        window(j * a_win, j * w_win, n_rg1, n_rg, 2, tail_h);
                    }
                    act_buf.pop_front(tail_lag * a_win);
                    w_buf.pop_front(tail_lag * w_win);
                    interm_buf.push_back(block - p1);
                    PACK((llk_pack_reconfig_l1_acc(0)));
                    emit_waits();
                }
                MaybeDeviceZoneScope("CMP-ADD-T2");
                add<input(cb_interm), input(cb_arrival), output(cb_send)>(
                    IterationShape::tiles(block - p1), interm_dfb, arrival_dfb, send_dfb);
            }
        }
        if (t + 1 < steps) {
            matmul_init();
        }
    }
}
