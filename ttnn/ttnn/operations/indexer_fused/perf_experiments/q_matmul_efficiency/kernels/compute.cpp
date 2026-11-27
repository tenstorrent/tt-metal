// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Isolated Q matmul: q (Rb x C) = qr (Rb x Kt) @ wq_b (Kt x C), fp32 DEST, inputs arrive as transport K-blocks of
// kb tiles (qr block Rb x kb row-major, wq_b block kb x C row-major), output bf8 row-major.
//
// QMM_HELPER: the op's call (ckl::matmul_block, subblock sb_h x sb_w, one compute K-block per transport block).
// QMM_STUB:   waits / pops / output push only (fixed-cost floor).
// otherwise (raw LLK, bypasses ckl::matmul_block): one compute group = G transport blocks; per row chunk one DEST
// acquire runs matmul_block_k over the group's K steps (optionally the Blackhole row MOP), partials go to the fp32
// interm by packer L1 accumulation, the last group reloads them and packs bf8. The helper cannot express G > 1
// (in0 of a group is G separate Rb x kb blocks, not one Rb x G*kb block), matmul_block_k / row_mop, or mixed
// rt chunks (PAIR: rows (0,1), (2,3), 4).
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_qr = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wqb = get_compile_time_arg_val(1);
    constexpr uint32_t cb_interm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t Rb = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t kb = get_compile_time_arg_val(6);
    constexpr uint32_t nkb = get_compile_time_arg_val(7);
    constexpr uint32_t sb_h = get_compile_time_arg_val(8);
    constexpr uint32_t sb_w = get_compile_time_arg_val(9);
    constexpr uint32_t G = get_compile_time_arg_val(10);
    constexpr bool row_mop = get_compile_time_arg_val(11) != 0;
    constexpr bool kstep = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t max_rt = get_compile_time_arg_val(13);
    constexpr uint32_t iters = get_compile_time_arg_val(14);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qr, cb_wqb, cb_out);

    for (uint32_t it = 0; it < iters; ++it) {
#if defined(QMM_STUB)
        for (uint32_t b = 0; b < nkb; ++b) {
            cb_wait_front(cb_qr, Rb * kb);
            cb_wait_front(cb_wqb, kb * C);
            cb_pop_front(cb_qr, Rb * kb);
            cb_pop_front(cb_wqb, kb * C);
        }
        cb_reserve_back(cb_out, Rb * C);
        cb_push_back(cb_out, Rb * C);
#elif defined(QMM_HELPER_INTERM)
        // The rope path's helper call (fp32 L1 accumulation in place, no per-K-block drain, no reload), then
        // one fp32 -> bf8 pass interm -> out, sb_w * max_rt tiles per DEST acquire.
        CircularBuffer in0(cb_qr), in1(cb_wqb), x(cb_interm);
        cb_reserve_back(cb_interm, Rb * C);
        ckl::matmul_block<
            false,
            true,
            ckl::LastBlockTarget::Interm,
            ckl::OutputCBLayout::TileRowMajor,
            ckl::matmul_config::InitMode::Short,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::NoPostCompute,
            ckl::NoPreKBlock,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            ckl::NoIn1BaseOffset,
            true>(in0, in1, x, x, ckl::MatmulBlockShape::of(Rb / sb_h, C / sb_w, sb_h, sb_w, kb, nkb));
        pack_reconfig_l1_acc(0);
        cb_push_back(cb_interm, Rb * C);
        cb_wait_front(cb_interm, Rb * C);
        cb_reserve_back(cb_out, Rb * C);
        reconfig_data_format_srca(cb_wqb, cb_interm);
        copy_init(cb_interm);
        PACK((pack_reconfig_data_format(cb_out)));
        constexpr uint32_t chunk = sb_w * max_rt;
        for (uint32_t i = 0; i < Rb * C; i += chunk) {
            tile_regs_acquire();
            copy_block(cb_interm, i, 0, chunk);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < chunk; ++j) {
                pack_tile<true>(j, cb_out, i + j);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_interm, Rb * C);
        cb_push_back(cb_out, Rb * C);
        reconfig_data_format_srca(cb_interm, cb_wqb);
        PACK((pack_reconfig_data_format(cb_interm)));
#elif defined(QMM_HELPER)
        CircularBuffer in0(cb_qr), in1(cb_wqb), out(cb_out);
        CircularBuffer interm(nkb > 1 ? cb_interm : cb_out);
        ckl::matmul_block<false, true, ckl::LastBlockTarget::Out>(
            in0, in1, out, interm, ckl::MatmulBlockShape::of(Rb / sb_h, C / sb_w, sb_h, sb_w, kb, nkb));
#else
#ifdef QMM_CONVERT
        constexpr bool convert = nkb / G > 1;
#else
        constexpr bool convert = false;
#endif
        constexpr uint32_t ngroups = nkb / G;
        constexpr uint32_t gq = G * Rb * kb;
        constexpr uint32_t gw = G * kb * C;
        uint32_t cur_rt = max_rt < Rb ? max_rt : Rb;
        matmul_block_init<row_mop>(cb_qr, cb_wqb, 0, C, cur_rt, kb);
        if constexpr (ngroups > 1) {
            cb_reserve_back(cb_interm, Rb * C);
            PACK((pack_reconfig_data_format(cb_interm)));
        }
        for (uint32_t g = 0; g < ngroups; ++g) {
            const bool last = g == ngroups - 1;
            cb_wait_front(cb_qr, gq);
            cb_wait_front(cb_wqb, gw);
            uint32_t target = cb_interm;
            if (convert) {
                if (g == 1) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
            } else if (last) {
                target = cb_out;
                cb_reserve_back(cb_out, Rb * C);
                if constexpr (ngroups > 1) {
                    cb_push_back(cb_interm, Rb * C);
                    cb_wait_front(cb_interm, Rb * C);
                    PACK((pack_reconfig_data_format(cb_out)));
                    PACK((llk_pack_reconfig_l1_acc(0)));
                }
            } else if (g == 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
            for (uint32_t r = 0; r < Rb;) {
                const uint32_t rt = (Rb - r) < max_rt ? (Rb - r) : max_rt;
                tile_regs_acquire();
                if (!convert && ngroups > 1 && last) {
                    reconfig_data_format_srca(cb_wqb, cb_interm);
                    copy_init(cb_interm);
                    copy_block(cb_interm, r * C, 0, rt * C);
                    reconfig_data_format_srca(cb_interm, cb_wqb);
                    matmul_block_init<row_mop>(cb_qr, cb_wqb, 0, C, rt, kb);
                    cur_rt = rt;
                } else if (rt != cur_rt) {
                    matmul_block_init<row_mop>(cb_qr, cb_wqb, 0, C, rt, kb);
                    cur_rt = rt;
                }
                for (uint32_t t = 0; t < G; ++t) {
                    const uint32_t i0 = t * Rb * kb + r * kb;
                    const uint32_t i1 = t * kb * C;
                    if constexpr (kstep) {
                        matmul_block_k<row_mop>(cb_qr, cb_wqb, i0, i1, 0, 0, C, rt, kb, kb, C);
                    } else {
                        for (uint32_t k = 0; k < kb; ++k) {
                            matmul_block<row_mop>(cb_qr, cb_wqb, i0 + k, i1 + k * C, 0, 0, C, rt, kb);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
#ifdef QMM_PACK_RECONFIG_PER_ROW
                PACK((pack_reconfig_data_format(target)));
                PACK((llk_pack_reconfig_l1_acc(!last && g > 0)));
#endif
                for (uint32_t i = 0; i < rt * C; ++i) {
                    pack_tile<true>(i, target, r * C + i);
                }
                tile_regs_release();
                r += rt;
            }
            cb_pop_front(cb_qr, gq);
            cb_pop_front(cb_wqb, gw);
        }
        if constexpr (convert) {
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_push_back(cb_interm, Rb * C);
            cb_wait_front(cb_interm, Rb * C);
            cb_reserve_back(cb_out, Rb * C);
            reconfig_data_format_srca(cb_wqb, cb_interm);
            copy_init(cb_interm);
            PACK((pack_reconfig_data_format(cb_out)));
            for (uint32_t i = 0; i < Rb * C; i += C) {
                tile_regs_acquire();
                copy_block(cb_interm, i, 0, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < C; ++j) {
                    pack_tile<true>(j, cb_out, i + j);
                }
                tile_regs_release();
            }
            reconfig_data_format_srca(cb_interm, cb_wqb);
        }
        if constexpr (ngroups > 1) {
            cb_pop_front(cb_interm, Rb * C);
        }
        cb_push_back(cb_out, Rb * C);
#endif
    }
}
