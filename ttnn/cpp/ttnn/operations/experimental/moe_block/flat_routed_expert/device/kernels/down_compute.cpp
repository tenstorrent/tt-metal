// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Down compute (TRISC): the down projection on the down cores. Per virtual expert v (a 128-row sub-block of
// expert e = v / S): y[rows, PCD columns] = h_all(v) @ Wd[:, columns], accumulated in DST over all KT_D K-tiles, one
// row tile at a time (PCD <= 8 accumulators). h_all holds h K-tile-major: [KT_D][MT rows], so a
// gate/up core's slice (its NP K-tiles, all MTG rows) is one contiguous run.
// The expert's down weights stay resident in the in1 ring (RING blocks of [KBLK_D x PCD], filled by
// down_weight_reader.cpp) for its S sub-blocks and are popped after the last one.
//
// CT: 0 MT, 1 KT_D, 2 KBLK_D, 3 PCD, 4 NUM_EXPERTS, 5 S, 6 SLOT_TILES, 7 RING
#include "schedule_meta.hpp"
#include "lab_prof.hpp"
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack.h"
#ifdef SE_Y_RM
#include "api/compute/pack_untilize.h"
#endif
#ifdef SE_RN
// LAB (route norm on the down cores): per row tile, in DEST (fp32): acc = sum_i y_i^2 and y_i *= g_i (SFPU, exact),
// and the row sums of acc by an SFPU REDUCE_ROW (fp32, column 0 of each row) packed into CB 11 for the y writer
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
constexpr uint32_t rn_g_cb = tt::CBIndex::c_8, rn_part_cb = tt::CBIndex::c_11;
#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
namespace ckernel::sfpu {
// one SFPU pass a column tile (a face a call, 8 rows of 4 x 8 lanes): acc (+)= y * y, y *= g (tiles at index x 32 rows)
template <bool FIRST>
inline void rn_sq_g(const uint32_t yi, const uint32_t gi, const uint32_t ai) {
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        const sfpi::vFloat y = sfpi::dst_reg[yi * 32];
        const sfpi::vFloat g = sfpi::dst_reg[gi * 32];
        if constexpr (FIRST) {
            sfpi::dst_reg[ai * 32] = y * y;
        } else {
            sfpi::dst_reg[ai * 32] = sfpi::vFloat(sfpi::dst_reg[ai * 32]) + y * y;
        }
        sfpi::dst_reg[yi * 32] = y * g;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
#endif

constexpr uint32_t in1_cb = tt::CBIndex::c_1;
constexpr uint32_t h_all_cb = tt::CBIndex::c_2;
constexpr uint32_t out_cb = tt::CBIndex::c_16;

constexpr uint32_t mt = get_compile_time_arg_val(0);
constexpr uint32_t kt_d = get_compile_time_arg_val(1);
constexpr uint32_t kblk_d = get_compile_time_arg_val(2);
constexpr uint32_t pcd = get_compile_time_arg_val(3);
constexpr uint32_t slot = get_compile_time_arg_val(6);
constexpr uint32_t ring = get_compile_time_arg_val(7);
constexpr uint32_t nblk = kt_d / kblk_d;
constexpr uint32_t hk = 8;
constexpr uint32_t h_all_tiles = kt_d * mt;
// PCD > DST output columns (small-I subgrids have few down cores): column passes of <= 8 bf16 / 4 fp32 (down_fp32:
// fp32 DEST accumulation over K, the host sets fp32_dest_acc_en) DST tiles, each re-running the row's K loop over the
// same h and resident weights
// (down_fp32 comes with a full-sync DST: 16 bf16 / 8 fp32 tiles, math and pack no longer overlap)
constexpr uint32_t dst_cols = 8;
#ifdef SE_Y_RM
// pack_untilize places column block c at c * block width, so every pass has the same width: the largest divisor of
// PCD that fits DST
constexpr uint32_t largest_div(uint32_t n, uint32_t cap) {
    for (uint32_t d = cap < n ? cap : n; d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}
constexpr uint32_t cpw = largest_div(pcd, dst_cols);
#else
constexpr uint32_t cpw = pcd < dst_cols ? pcd : dst_cols;
#endif
static_assert(pcd <= 16 && kt_d % kblk_d == 0 && kt_d % hk == 0 && ring >= nblk);
#ifdef SE_Y_RM
// Row-major y: each row tile is pack-untilized into PCD pages (32 rows x PCD * 32 bf16) and pushed on its own
static_assert(pcd % cpw == 0);
#endif
#ifdef SE_RN
static_assert(cpw == pcd && pcd + 2 <= 8, "SE_RN: one column pass, two spare fp32 DEST tiles");
#endif

uint32_t popped = 0;
LAB_ACC(lab_wh);  // (SE_LAB_PROF: cycles waiting for h / weights / out space)
LAB_ACC(lab_ww);
LAB_ACC(lab_wo);

#ifdef SE_DN_REG
// Pinned schedule (expert_schedule.hpp): load l's block j is stream block l * NBLK + j in ring slot region(l) * NBLK +
// j, popped by count after its last use (as gate_up_compute.cpp's gate/up ring).
FORCE_INLINE uint32_t wblock_dyn(uint32_t p, uint32_t phys) {
    if (p + 1 > popped) {
        LAB_WAIT(lab_ww, cb_wait_front(in1_cb, (p + 1 - popped) * slot));
    }
    return static_cast<uint32_t>(static_cast<int32_t>(phys) - static_cast<int32_t>(popped % ring)) * slot;
}
#endif

FORCE_INLINE uint32_t wblock(uint32_t a) {
    LAB_WAIT(lab_ww, cb_wait_front(in1_cb, (a - popped + 1) * slot));
    return static_cast<uint32_t>(static_cast<int32_t>(a % ring) - static_cast<int32_t>(popped % ring)) * slot;
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(h_all_cb, in1_cb, out_cb);
    matmul_block_init(h_all_cb, in1_cb, false, cpw, 1, hk);
#ifdef SE_Y_RM
    pack_untilize_dest_init<cpw, pcd>(out_cb);
#endif
    // Dynamic counts: CB 6 holds [n_act, num_v, subs of each active expert] (from the down core's data movement); the
    // in1 ring holds only the active experts, so an active expert's index is its place in the stream.
    cb_wait_front(tt::CBIndex::c_6, 1);
    const uint32_t n_act = read_tile_value(tt::CBIndex::c_6, 0, 0);
    const uint32_t num_v = read_tile_value(tt::CBIndex::c_6, 0, 1);
    uint32_t e = 0, s = 0, subs_e = n_act ? read_tile_value(tt::CBIndex::c_6, 0, SE_META_SUBS) : 0;
#ifdef SE_DN_REG
    static_assert(ring == SE_GU_NREG * nblk);
    uint32_t gw = n_act ? read_tile_value(tt::CBIndex::c_6, 0, SE_META_GU) : 0;
#endif
    uint32_t lmt = n_act ? read_tile_value(tt::CBIndex::c_6, 0, SE_META_LMT) : mt;
    for (uint32_t v = 0; v < num_v; ++v) {
        const uint32_t rows = s + 1 == subs_e ? lmt : mt;  // row tiles holding tokens (the rest: never written out)
#ifdef SE_DN_REG
        const bool last_sub = s + 1 == subs_e && ((gw >> 16) & 1);  // the load's last use: its weights go
        const uint32_t ld = gw & 0xFF, ph0 = ((gw >> 8) & 0xFF) * nblk;
#else
        const bool last_sub = s + 1 == subs_e;
#endif
        {
            LAB_WAIT(lab_wh, cb_wait_front(h_all_cb, h_all_tiles));
        }
#ifndef SE_Y_RM
        {
            LAB_WAIT(lab_wo, cb_reserve_back(out_cb, mt * pcd));
        }
#endif
        for (uint32_t r = 0; r < rows; ++r) {
#ifdef SE_Y_RM
            {
                LAB_WAIT(lab_wo, cb_reserve_back(out_cb, pcd));
            }
#endif
            for (uint32_t c0 = 0; c0 < pcd; c0 += cpw) {
                const uint32_t cw = pcd - c0 < cpw ? pcd - c0 : cpw;
                const bool final_pass = c0 + cw == pcd;
                if constexpr (pcd > cpw) {
                    matmul_block_init(h_all_cb, in1_cb, false, cw, 1, hk);
                }
                tile_regs_acquire();
                uint32_t w = 0;
                for (uint32_t kk = 0; kk < kt_d; ++kk) {
                    if (kk % kblk_d == 0) {
#ifdef SE_DN_REG
                        w = wblock_dyn(ld * nblk + kk / kblk_d, ph0 + kk / kblk_d);
#else
                        w = wblock(e * nblk + kk / kblk_d);
#endif
                    }
                    matmul_block(h_all_cb, in1_cb, r + kk * mt, w + (kk % kblk_d) * pcd + c0, 0, false, cw, 1, hk);
                    // The expert's last row (final column pass): each weight block goes as soon as it is used, so
                    // the next expert's blocks stream into the ring while this row still runs.
                    if (last_sub && final_pass && r == rows - 1 && kk % kblk_d == kblk_d - 1) {
                        cb_pop_front(in1_cb, slot);
                        ++popped;
                    }
                }
#ifndef SE_RN_SKIP
#define SE_RN_SKIP 0
#endif
#ifdef SE_RN
                if constexpr ((SE_RN_SKIP & 1) == 0) {
                    constexpr uint32_t ACC = pcd, TMP = pcd + 1;
                    cb_wait_front(rn_g_cb, pcd);
                    reconfig_data_format_srca(rn_g_cb);
                    copy_init(rn_g_cb);
                    mul_binary_tile_init();
                    for (uint32_t i = 0; i < pcd; ++i) {
                        copy_tile(rn_g_cb, i, TMP);
                        if (i == 0) {
                            MATH((SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
                                DST_SYNC_MODE, DST_ACCUM_MODE, rn_sq_g<true>, i, TMP, ACC, VectorMode::RC)));
                        } else {
                            MATH((SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
                                DST_SYNC_MODE, DST_ACCUM_MODE, rn_sq_g<false>, i, TMP, ACC, VectorMode::RC)));
                        }
                    }
                    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
                    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(ACC);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
#if defined(SE_Y_RM)
                pack_untilize_dest<cpw, pcd>(out_cb, 1, c0 / cpw);
#ifdef SE_RN
                pack_untilize_uninit(out_cb);
                cb_reserve_back(rn_part_cb, 1);
                pack_reconfig_data_format(rn_part_cb);
                pack_tile(pcd, rn_part_cb);
                cb_push_back(rn_part_cb, 1);
#endif
#else
                for (uint32_t i = 0; i < cw; ++i) {
                    pack_tile<true>(i, out_cb, r * pcd + c0 + i);  // row-major [MT x PCD]
                }
#endif
                tile_regs_release();
            }
#ifdef SE_Y_RM
            cb_push_back(out_cb, pcd);
#endif
#ifdef SE_RN
            {  // the matmul / untilize state back (the g copy reconfigured srcA, the partial's pack the packer)
                reconfig_data_format<SrcOrder::Reverse>(h_all_cb, in1_cb);
                matmul_block_init(h_all_cb, in1_cb, false, cpw, 1, hk);
                pack_reconfig_data_format(out_cb);
                pack_untilize_dest_init<cpw, pcd>(out_cb);
            }
#endif
        }
        cb_pop_front(h_all_cb, h_all_tiles);
#ifndef SE_Y_RM
        cb_push_back(out_cb, mt * pcd);
#endif
        if (++s == subs_e) {
#ifdef SE_RN
            cb_pop_front(rn_g_cb, pcd);  // (the entry's g tiles)
#endif
            s = 0;
            ++e;
            subs_e = e < n_act ? read_tile_value(tt::CBIndex::c_6, 0, SE_META_SUBS + e) : 0;
            lmt = e < n_act ? read_tile_value(tt::CBIndex::c_6, 0, SE_META_LMT + e) : mt;
#ifdef SE_DN_REG
            gw = e < n_act ? read_tile_value(tt::CBIndex::c_6, 0, SE_META_GU + e) : 0;
#endif
        }
    }
    cb_pop_front(tt::CBIndex::c_6, 1);
    LAB_REPORT("DN_WAIT_H", lab_wh);
    LAB_REPORT("DN_WAIT_W", lab_ww);
    LAB_REPORT("DN_WAIT_O", lab_wo);
}

