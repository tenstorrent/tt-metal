// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Batch-32 DFlash residual add + RMSNorm, compute (resnorm_reader.cpp): per core's NB column tiles j
//   x_j = r_j + y_j (BF16, into the new residual's shard cb_r2);
//   partial = rowsum_j (x_j^2) (FP32, column 0; the row's GX partials are exchanged by the writers);
//   rs = rsqrt(sum of the GX partials / hidden + eps);
//   n_j = (x_j * rs) * g_j (column broadcast of rs, row broadcast of the weights) -> cb_n (RN_OUT_BF16, BF16),
//   cb_n8 (RN_X8, BFP8), cb_nm (RN_ROUTER: BF16, this kernel's own router input);
//   RN_ROUTER: partial logits = sum_j n_j W_j (W_j: the router weights' K tile nb NB + j) -> cb_lp; on the row's core
//   0, logits = sum of the GX partials + bias -> cb_lo (BF16).
//
// compile-time args: [cb_y, cb_r, cb_g, cb_sc, cb_all, cb_r2, cb_sq, cb_part, cb_rs, cb_t, cb_n, NB, GX, inv_w bits,
// eps bits, cb_n8, cb_nm, cb_w, cb_lp, cb_lall, cb_lb, cb_lo, cb_b]
// RN_F32 (the drafter): the residual is FP32 (cb_r unpacked straight to DST, UnpackToDestFp32) and x = r + y (+ b,
// RN_BIAS: the bias tiles cb_b, every row the bias) on the SFPU in FP32.

// RN_ARRN: the fused TP all-reduce + residual add + RMSNorm of the batched DFlash lanes (dflash/batched.py
// _TPAllReduceResNorm): two phases in front of the math above (its hardware startup replaced by the same format setup):
//   0. this device's partial (cb_in, any float format) -> BF8 (cb_snd): what the fabric senders send, and this
//      device's own term of the sum (the writer hands the same tiles back as cb_own), so every device sums the same
//      BF8 values;
//   1. y_j = (p0_j + p1_j) + (p2_j + p3_j) over the 4 devices' BF8 partials in ring order 0 .. 3 (the same order on
//      every device: bitwise identical y everywhere): each pair by an FPU add into FP32 DST (exact for two BF8
//      values), the two pair sums by an SFPU FP32 add; packed to BF16 into cb_y, the all-reduce output resnorm_compute
//      reads (all_reduce_async's output dtype is BF16 too). Device s's partial: own (s == OWN) -> cb_own tile j;
//      s == OWN + 1 (mod 4) -> cb_recv slot 2; s == OWN - 1 or OWN - 2 (mod 4) -> cb_recv slot s % 2 (kernels/
//      arrn_sender.cpp); slot k's tile j is cb_recv tile k NB + j.
//
// defines (absent by default): ARRN_MIRROR 1 / 2 + ARRN_LINKS (DFLASH_ARRN_HOPS): this core mirrored (core i = y GX + x,
// q = i / ARRN_LINKS odd / always): source OWN - 1 in slot 2, OWN + 1 and OWN + 2 in slots s % 2 (the sum order is
// unchanged); ARRN_AR_ONLY (DFLASH_ARRN_DIAG=aronly): the sum packed into cb_r2 (the new residual), then the end.
//
// resnorm-side knobs (DFLASH_ARRN_RN_*, dflash/batched.py _arrn_knobs; absent by default = the code below unchanged):
//   ARRN_RN_PROG: progressive CB waits (each phase's unpacker starts on the previous phase's first packed block, not its
//     last tile: cb_y, cb_r2, cb_sq, cb_t, cb_nm) and unpacker reconfigs only where a format changes (4-argument form).
//     Same ops, same operands, same order: bit-exact.
//   ARRN_RN_P1 1: phase 1's FPU add init and SFPU add init once (not per DST round; the SFPU init touches neither the
//     FPU MOP nor ADDR_MOD_0 .. 3). Same ops: bit-exact.
//   ARRN_RN_P1 2: phase 1 as two FPU adds, the second accumulating into DST (add_init acc_to_dest): no SFPU add. The
//     sum order is the same ((p0 + p1) + (p2 + p3)) but the final FP32 add's rounding is the FPU accumulator's, not
//     the SFPU's: BITS UNVERIFIED (diagnostic until tests/test_arrn_tune.py shows bit-exact).
//   ARRN_RN_F32B: the FP32-residual add (RN_F32) two column tiles per DST round, unpacker reconfigs only on a format
//     change (was: one tile per round, 3 reconfigs + 5 inits per tile). Same ops per element: bit-exact.
//   ARRN_RN_LSUM: the router logits' GX-partial sum on core 0 with one copy / SFPU init per 3 partials (was per
//     partial). Same adds in the same order: bit-exact.
//
// RN_ARRN compile-time args: the above [0 .. 22] + [cb_in, cb_own, cb_recv, cb_snd]
// RN_ARRN common runtime args: [OWN (this device's ring position, 0 .. 3)]
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t BLK = 4;  // tiles per DST round (FP32 DST: 4 per half)

// the sum of tiles 0 .. n - 1 of cb (FP32) into DST 0 (SFPU adds, FP32)
inline void sum_tiles(uint32_t cb, uint32_t n) {
    copy_init(cb);
    copy_tile(cb, 0, 0);
    for (uint32_t k = 1; k < n; ++k) {
        copy_init(cb);
        copy_tile(cb, k, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
}
#ifdef ARRN_RN_LSUM
// sum_tiles with the same adds in the same order (DST 0 = t0 + t1 + ... + t(n - 1), left to right), tiles copied up to
// 3 at a time into DST 1 .. 3 under one copy init and added under one SFPU init (DST: 4 FP32 tiles)
inline void sum_tiles_batched(uint32_t cb, uint32_t n) {
    const uint32_t n0 = n < 4 ? n : 4;
    copy_init(cb);
    for (uint32_t k = 0; k < n0; ++k) {
        copy_tile(cb, k, k);
    }
    add_binary_tile_init();
    for (uint32_t k = 1; k < n0; ++k) {
        add_binary_tile(0, k, 0);
    }
    for (uint32_t k0 = n0; k0 < n; k0 += 3) {
        const uint32_t m = k0 + 3 < n ? 3 : n - k0;
        copy_init(cb);
        for (uint32_t i = 0; i < m; ++i) {
            copy_tile(cb, k0 + i, 1 + i);
        }
        add_binary_tile_init();
        for (uint32_t i = 0; i < m; ++i) {
            add_binary_tile(0, 1 + i, 0);
        }
    }
}
#endif
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_r = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_all = get_compile_time_arg_val(4);
    constexpr uint32_t cb_r2 = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(6);
    constexpr uint32_t cb_part = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rs = get_compile_time_arg_val(8);
    constexpr uint32_t cb_t = get_compile_time_arg_val(9);
    constexpr uint32_t cb_n = get_compile_time_arg_val(10);
    constexpr uint32_t NB = get_compile_time_arg_val(11);
    constexpr uint32_t GX = get_compile_time_arg_val(12);
    constexpr uint32_t inv_w = get_compile_time_arg_val(13);
    constexpr uint32_t eps = get_compile_time_arg_val(14);
    constexpr uint32_t cb_n8 = get_compile_time_arg_val(15);
    constexpr uint32_t cb_nm = get_compile_time_arg_val(16);
    constexpr uint32_t cb_w = get_compile_time_arg_val(17);
    constexpr uint32_t cb_lp = get_compile_time_arg_val(18);
    constexpr uint32_t cb_lall = get_compile_time_arg_val(19);
    constexpr uint32_t cb_lb = get_compile_time_arg_val(20);
    constexpr uint32_t cb_lo = get_compile_time_arg_val(21);
    constexpr uint32_t cb_b = get_compile_time_arg_val(22);
#ifdef RN_ARRN
    constexpr uint32_t cb_in = get_compile_time_arg_val(23);
    constexpr uint32_t cb_own = get_compile_time_arg_val(24);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(25);
    constexpr uint32_t cb_snd = get_compile_time_arg_val(26);
    const uint32_t own = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_in, cb_snd);
#ifdef RN_MPC
#error "RN_ARRN: one row tile per core (rows <= 256)"
#endif

    // 0. own partial -> BF8 (cb_snd; the writer passes it on to the senders, then back as cb_own)
    cb_wait_front(cb_in, NB);
    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_snd);
    copy_init(cb_in);
    for (uint32_t j0 = 0; j0 < NB; j0 += BLK) {
        const uint32_t n = j0 + BLK < NB ? BLK : NB - j0;
        tile_regs_acquire();
        for (uint32_t b = 0; b < n; ++b) {
            copy_tile(cb_in, j0 + b, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_snd, 1);
            pack_tile(b, cb_snd);
            cb_push_back(cb_snd, 1);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_in, NB);

    // 1. y = (p0 + p1) + (p2 + p3) in FP32 -> cb_y (BF16), 2 column tiles per DST round (4 FP32 tiles)
    {
        auto src_cb = [&](uint32_t s) -> uint32_t { return s == own ? cb_own : cb_recv; };
#ifdef ARRN_MIRROR
        const uint32_t q = (get_absolute_logical_y() * GX + get_absolute_logical_x()) / ARRN_LINKS;
        const uint32_t two_src = (ARRN_MIRROR == 2 || (ARRN_MIRROR == 1 && (q & 1))) ? ((own + 3) & 3) : ((own + 1) & 3);
#else
        const uint32_t two_src = (own + 1) & 3;
#endif
        auto src_tile = [&](uint32_t s, uint32_t j) -> uint32_t {
            if (s == own) {
                return j;
            }
            const uint32_t slot = s == two_src ? 2 : (s & 1);
            return slot * NB + j;
        };
#ifdef ARRN_AR_ONLY
        constexpr uint32_t cb_sum = cb_r2;  // (diagnostic: the sum is the output)
#else
        constexpr uint32_t cb_sum = cb_y;
#endif
        cb_wait_front(cb_own, NB);
        cb_wait_front(cb_recv, 3 * NB);
        reconfig_data_format(cb_recv, cb_recv);  // (cb_own: BF8 too)
        pack_reconfig_data_format(cb_sum);
#if defined(ARRN_RN_P1) && ARRN_RN_P1 == 2
        // (BITS UNVERIFIED) DST b = p0 + p1 (FPU), then DST b += p2 + p3 (FPU, acc_to_dest): 4 column tiles per round
        for (uint32_t j0 = 0; j0 < NB; j0 += BLK) {
            const uint32_t n = j0 + BLK < NB ? BLK : NB - j0;
            tile_regs_acquire();
            add_init(src_cb(0), src_cb(1));
            for (uint32_t b = 0; b < n; ++b) {
                add_tiles(src_cb(0), src_cb(1), src_tile(0, j0 + b), src_tile(1, j0 + b), b);
            }
            add_init(src_cb(2), src_cb(3), true);
            for (uint32_t b = 0; b < n; ++b) {
                add_tiles(src_cb(2), src_cb(3), src_tile(2, j0 + b), src_tile(3, j0 + b), b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < n; ++b) {
                cb_reserve_back(cb_sum, 1);
                pack_tile(b, cb_sum);
                cb_push_back(cb_sum, 1);
            }
            tile_regs_release();
        }
#elif defined(ARRN_RN_P1) && ARRN_RN_P1 == 1
        // the same rounds as below, the inits hoisted (every pair BF8 / BF8: one unpacker / FPU config)
        add_init(src_cb(0), src_cb(1));
        add_binary_tile_init();
        for (uint32_t j0 = 0; j0 < NB; j0 += 2) {
            const uint32_t n = j0 + 2 < NB ? 2 : NB - j0;
            tile_regs_acquire();
            for (uint32_t p = 0; p < 2; ++p) {
                const uint32_t s0 = 2 * p, s1 = 2 * p + 1;
                for (uint32_t b = 0; b < n; ++b) {
                    add_tiles(src_cb(s0), src_cb(s1), src_tile(s0, j0 + b), src_tile(s1, j0 + b), 2 * b + p);
                }
            }
            for (uint32_t b = 0; b < n; ++b) {
                add_binary_tile(2 * b, 2 * b + 1, 2 * b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < n; ++b) {
                cb_reserve_back(cb_sum, 1);
                pack_tile(2 * b, cb_sum);
                cb_push_back(cb_sum, 1);
            }
            tile_regs_release();
        }
#else
        for (uint32_t j0 = 0; j0 < NB; j0 += 2) {
            const uint32_t n = j0 + 2 < NB ? 2 : NB - j0;
            tile_regs_acquire();
            for (uint32_t p = 0; p < 2; ++p) {  // pair p: devices 2 p, 2 p + 1 -> DST 2 b + p
                const uint32_t s0 = 2 * p, s1 = 2 * p + 1;
                add_init(src_cb(s0), src_cb(s1));
                for (uint32_t b = 0; b < n; ++b) {
                    add_tiles(src_cb(s0), src_cb(s1), src_tile(s0, j0 + b), src_tile(s1, j0 + b), 2 * b + p);
                }
            }
            add_binary_tile_init();
            for (uint32_t b = 0; b < n; ++b) {
                add_binary_tile(2 * b, 2 * b + 1, 2 * b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < n; ++b) {
                cb_reserve_back(cb_sum, 1);
                pack_tile(2 * b, cb_sum);
                cb_push_back(cb_sum, 1);
            }
            tile_regs_release();
        }
#endif
        cb_pop_front(cb_own, NB);
        cb_pop_front(cb_recv, 3 * NB);
    }
#ifdef ARRN_AR_ONLY
    return;
#endif

    // the residual add + RMSNorm below (compute_kernel_hw_startup(cb_r, cb_y, cb_r2)'s formats)
    reconfig_data_format(cb_r, cb_y);
    pack_reconfig_data_format(cb_r2);
#else
#if defined(ARRN_RN_PROG) || defined(ARRN_RN_P1) || defined(ARRN_RN_F32B) || defined(ARRN_RN_LSUM) || \
    defined(ARRN_MIRROR)
#error "ARRN_*: RN_ARRN only"
#endif
    compute_kernel_hw_startup(cb_r, cb_y, cb_r2);
#endif
#ifndef RN_MPC
#define RN_MPC 1
#endif
#ifdef RN_BIAS
    cb_wait_front(cb_b, NB);
#endif
    // RN_MPC row tiles per core, one after another (cb_r / cb_r2: the shards, row tile mi's NB tiles at the front)
    for (uint32_t mi = 0; mi < RN_MPC; ++mi) {
        // (the inits do not switch the unpacker formats: state_configure is a no-op outside the sentinel build)
        // x = r + y -> the new residual
        cb_wait_front(cb_r, NB);
#ifndef ARRN_RN_PROG
        cb_wait_front(cb_y, NB);
#endif
        pack_reconfig_data_format(cb_r2);
#if defined(RN_F32) && defined(ARRN_RN_F32B)
        // (DFLASH_ARRN_RN_F32B) the per-tile loop below, two column tiles per DST round: r -> DST b (FP32, unpacked to
        // DST), y -> DST 2 + b, DST b += DST 2 + b (SFPU); bias -> DST 2 + b, DST b += DST 2 + b; the same SFPU adds on
        // the same operands
        for (uint32_t j0 = 0; j0 < NB; j0 += 2) {
            const uint32_t n = j0 + 2 < NB ? 2 : NB - j0;
#ifdef ARRN_RN_PROG
            cb_wait_front(cb_y, j0 + n);
#endif
            tile_regs_acquire();
            reconfig_data_format_srca(cb_r);
            copy_init(cb_r);
            for (uint32_t b = 0; b < n; ++b) {
                copy_tile(cb_r, j0 + b, b);
            }
            reconfig_data_format_srca(cb_r, cb_y);
            copy_init(cb_y);
            for (uint32_t b = 0; b < n; ++b) {
                copy_tile(cb_y, j0 + b, 2 + b);
            }
            add_binary_tile_init();
            for (uint32_t b = 0; b < n; ++b) {
                add_binary_tile(b, 2 + b, b);
            }
#ifdef RN_BIAS
            reconfig_data_format_srca(cb_y, cb_b);  // (both BF16: no reconfig)
            copy_init(cb_b);
            for (uint32_t b = 0; b < n; ++b) {
                copy_tile(cb_b, j0 + b, 2 + b);
            }
            add_binary_tile_init();
            for (uint32_t b = 0; b < n; ++b) {
                add_binary_tile(b, 2 + b, b);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < n; ++b) {
                cb_reserve_back(cb_r2, 1);
                pack_tile(b, cb_r2);
                cb_push_back(cb_r2, 1);
            }
            tile_regs_release();
        }
#elif defined(RN_F32)
        for (uint32_t j = 0; j < NB; ++j) {
#ifdef ARRN_RN_PROG
            cb_wait_front(cb_y, j + 1);
#endif
            tile_regs_acquire();
            reconfig_data_format_srca(cb_r);
            copy_init(cb_r);
            copy_tile(cb_r, j, 0);
            reconfig_data_format_srca(cb_y);
            copy_init(cb_y);
            copy_tile(cb_y, j, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
#ifdef RN_BIAS
        reconfig_data_format_srca(cb_b);
        copy_init(cb_b);
        copy_tile(cb_b, j, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
#endif
        tile_regs_commit();
#else
#ifdef ARRN_RN_PROG
    reconfig_data_format(cb_r, cb_r, cb_y, cb_y);  // (set just above: no reconfig)
#else
    reconfig_data_format(cb_r, cb_y);
#endif
    add_init(cb_r, cb_y);
    for (uint32_t j0 = 0; j0 < NB; j0 += BLK) {
        const uint32_t n = j0 + BLK < NB ? BLK : NB - j0;
#ifdef ARRN_RN_PROG
        cb_wait_front(cb_y, j0 + n);
#endif
        tile_regs_acquire();
        for (uint32_t b = 0; b < n; ++b) {
            add_tiles(cb_r, cb_y, j0 + b, j0 + b, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_r2, 1);
            pack_tile(b, cb_r2);
            cb_push_back(cb_r2, 1);
        }
        tile_regs_release();
    }
#endif
#if defined(RN_F32) && !defined(ARRN_RN_F32B)
        cb_reserve_back(cb_r2, 1);
        tile_regs_wait();
        pack_tile(0, cb_r2);
        tile_regs_release();
        cb_push_back(cb_r2, 1);
    }
#endif
    cb_pop_front(cb_r, NB);
    cb_pop_front(cb_y, NB);

    // x^2 (FP32)
#ifndef ARRN_RN_PROG
    cb_wait_front(cb_r2, NB);
#endif
#if defined(ARRN_RN_PROG) && !defined(RN_F32)
    reconfig_data_format(cb_r, cb_r2, cb_y, cb_r2);  // (BF16 residual: the formats of step 1, no reconfig)
#else
    reconfig_data_format(cb_r2, cb_r2);
#endif
    pack_reconfig_data_format(cb_sq);
    mul_init(cb_r2, cb_r2);
    for (uint32_t j0 = 0; j0 < NB; j0 += BLK) {
        const uint32_t n = j0 + BLK < NB ? BLK : NB - j0;
#ifdef ARRN_RN_PROG
        cb_wait_front(cb_r2, j0 + n);
#endif
        tile_regs_acquire();
        for (uint32_t b = 0; b < n; ++b) {
            mul_tiles(cb_r2, cb_r2, j0 + b, j0 + b, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_sq, 1);
            pack_tile(b, cb_sq);
            cb_push_back(cb_sq, 1);
        }
        tile_regs_release();
    }

    // the partial row sums (a row-sum reduce runs as a matmul with the scaler in SrcA and the data in SrcB: formats in
    // that order)
#ifndef ARRN_RN_PROG
    cb_wait_front(cb_sq, NB);
#endif
    cb_wait_front(cb_sc, 1);
#ifdef ARRN_RN_PROG
    reconfig_data_format(cb_r2, cb_sc, cb_r2, cb_sq);
#else
    reconfig_data_format(cb_sc, cb_sq);
#endif
    pack_reconfig_data_format(cb_part);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_sc, cb_part);
    for (uint32_t j = 0; j < NB; ++j) {
#ifdef ARRN_RN_PROG
        cb_wait_front(cb_sq, j + 1);
#endif
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_sc, j, 0, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_part, 1);
    tile_regs_wait();
    // (packed while reduce_init's packer mask is in effect: zeros outside column 0, which the row's sum below relies
    // on; the math leaves DST's other columns as they were)
    pack_tile(0, cb_part);
    tile_regs_release();
    reduce_uninit(cb_sq);
    cb_push_back(cb_part, 1);
    cb_pop_front(cb_sq, NB);

    // rs = rsqrt(sum / hidden + eps): the GX partials (each zero outside column 0, the reduce's packer zeroing) summed
    // by one row-sum reduce over them (FP32 DST accumulation)
    cb_wait_front(cb_all, GX);
#ifdef ARRN_RN_PROG
    reconfig_data_format(cb_sc, cb_sc, cb_sq, cb_all);  // (BF16 / FP32 as the partial sums: no reconfig)
#else
    reconfig_data_format(cb_sc, cb_all);
#endif
    pack_reconfig_data_format(cb_rs);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_all, cb_sc, cb_rs);
    for (uint32_t k = 0; k < GX; ++k) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_all, cb_sc, k, 0, 0);
    }
    reduce_uninit(cb_all);
    // (column 0 only: the SFPU over faces 0 and 2, VectorMode::C)
    binop_with_scalar_tile_init();
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, 8, DST_ACCUM_MODE),
        0,
        VectorMode::C,
        inv_w)));
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, 8, DST_ACCUM_MODE),
        0,
        VectorMode::C,
        eps)));
    rsqrt_tile_init();
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), 0, VectorMode::C)));
    tile_regs_commit();
    cb_reserve_back(cb_rs, 1);
    tile_regs_wait();
    pack_tile(0, cb_rs);
    tile_regs_release();
    cb_push_back(cb_rs, 1);
    cb_pop_front(cb_all, GX);

    // t_j = x_j rs (FP32, all NB first: one init)
    cb_wait_front(cb_rs, 1);
#ifdef ARRN_RN_PROG
    reconfig_data_format(cb_sc, cb_r2, cb_all, cb_rs);
#else
    reconfig_data_format(cb_r2, cb_rs);
#endif
    pack_reconfig_data_format(cb_t);
    mul_bcast_cols_init(cb_r2, cb_rs);
    for (uint32_t j0 = 0; j0 < NB; j0 += BLK) {
        const uint32_t n = j0 + BLK < NB ? BLK : NB - j0;
        tile_regs_acquire();
        for (uint32_t b = 0; b < n; ++b) {
            mul_tiles_bcast_cols(cb_r2, cb_rs, j0 + b, 0, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_t, 1);
            pack_tile(b, cb_t);
            cb_push_back(cb_t, 1);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_rs, 1);
    // n_j = t_j g_j
#ifndef ARRN_RN_PROG
    cb_wait_front(cb_t, NB);
#endif
    cb_wait_front(cb_g, NB);
#ifdef ARRN_RN_PROG
    reconfig_data_format(cb_r2, cb_t, cb_rs, cb_g);
#else
    reconfig_data_format(cb_t, cb_g);
#endif
    mul_bcast_rows_init(cb_t, cb_g);
    for (uint32_t j0 = 0; j0 < NB; j0 += BLK) {
        const uint32_t n = j0 + BLK < NB ? BLK : NB - j0;
#ifdef ARRN_RN_PROG
        cb_wait_front(cb_t, j0 + n);
#endif
        tile_regs_acquire();
        for (uint32_t b = 0; b < n; ++b) {
            mul_tiles_bcast_rows(cb_t, cb_g, j0 + b, j0 + b, b);
        }
        tile_regs_commit();
        tile_regs_wait();
#ifdef RN_OUT_BF16
        pack_reconfig_data_format(cb_n);
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_n, 1);
            pack_tile(b, cb_n);
            cb_push_back(cb_n, 1);
        }
#endif
#ifdef RN_X8
        pack_reconfig_data_format(cb_n8);
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_n8, 1);
            pack_tile(b, cb_n8);
            cb_push_back(cb_n8, 1);
        }
#endif
#ifdef RN_ROUTER
        pack_reconfig_data_format(cb_nm);
        for (uint32_t b = 0; b < n; ++b) {
            cb_reserve_back(cb_nm, 1);
            pack_tile(b, cb_nm);
            cb_push_back(cb_nm, 1);
        }
#endif
        tile_regs_release();
    }
    cb_pop_front(cb_t, NB);

#ifdef RN_ROUTER
    // the partial logits: sum_j n_j W_j (matmul: SrcA <- in1 (W), SrcB <- in0 (n))
#ifndef ARRN_RN_PROG
    cb_wait_front(cb_nm, NB);
#endif
    cb_wait_front(cb_w, NB);
    reconfig_data_format(cb_w, cb_nm);
    pack_reconfig_data_format(cb_lp);
    matmul_init(cb_nm, cb_w, 0);
    tile_regs_acquire();
    for (uint32_t j = 0; j < NB; ++j) {
#ifdef ARRN_RN_PROG
        cb_wait_front(cb_nm, j + 1);
#endif
        matmul_tiles(cb_nm, cb_w, j, j, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_lp, 1);
    tile_regs_wait();
    pack_tile(0, cb_lp);
    tile_regs_release();
    cb_push_back(cb_lp, 1);
    cb_pop_front(cb_nm, NB);
    if (get_absolute_logical_x() == 0) {
        // the row tile's logits: the GX partials + the bias tile (every row the bias)
        cb_wait_front(cb_lall, GX);
        cb_wait_front(cb_lb, 1);
        reconfig_data_format_srca(cb_lall);
        pack_reconfig_data_format(cb_lo);
        tile_regs_acquire();
#ifdef ARRN_RN_LSUM
        sum_tiles_batched(cb_lall, GX);
#else
        sum_tiles(cb_lall, GX);
#endif
        reconfig_data_format_srca(cb_lb);
        copy_init(cb_lb);
        copy_tile(cb_lb, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        cb_reserve_back(cb_lo, 1);
        tile_regs_wait();
        pack_tile(0, cb_lo);
        tile_regs_release();
        cb_push_back(cb_lo, 1);
        cb_pop_front(cb_lall, GX);
    }
#endif
    cb_pop_front(cb_r2, NB);  // (the next row tile's new residual tiles at the front)
    }
    cb_pop_front(cb_g, NB);
    cb_pop_front(cb_sc, 1);
#ifdef RN_BIAS
    cb_pop_front(cb_b, NB);
#endif
#ifdef RN_ROUTER
    cb_pop_front(cb_w, NB);
    if (get_absolute_logical_x() == 0) {
        cb_pop_front(cb_lb, 1);
    }
#endif
}
