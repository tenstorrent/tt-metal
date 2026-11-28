// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q compute: q block = qr (Rb x Kt_q) @ wq_b columns (Kt_q x C), K-blocked by kb_q, packer L1 accumulation into
// the DEST-width interm CB, final pack to bf8. rope_hadamard: the fp32 block stays in the interm CB (tile-row major),
// then RoPE at the TP rank's positions + rotation per head (indexer_fused_rope.hpp) in row chunks of rope_rows (cos /
// sin streamed per chunk) -> bf8.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "indexer_fused_rope.hpp"
#include "qtail_split.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wqb_block = get_compile_time_arg_val(1);
    constexpr uint32_t cb_q_interm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_q_out = get_compile_time_arg_val(3);
    constexpr uint32_t Rb = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t kb_q = get_compile_time_arg_val(6);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t sb_h = get_compile_time_arg_val(8);
    constexpr uint32_t sb_w = get_compile_time_arg_val(9);
    constexpr bool rope = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(11);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(12);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(13);
    constexpr uint32_t cb_rot_ext = get_compile_time_arg_val(14);
    constexpr uint32_t cb_rope_in = get_compile_time_arg_val(15);
    constexpr uint32_t rope_rows = get_compile_time_arg_val(16);

#ifdef IF_ABL_Q
    return;
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qr_block, cb_wqb_block, cb_q_out);

    MaybeDeviceZoneScope("q_mm");
    if constexpr (!rope) {
#ifdef IF_ABL_QMM
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
            cb_wait_front(cb_qr_block, Rb * kb_q);
            cb_wait_front(cb_wqb_block, kb_q * C);
            cb_pop_front(cb_qr_block, Rb * kb_q);
            cb_pop_front(cb_wqb_block, kb_q * C);
        }
        cb_reserve_back(cb_q_out, Rb * C);
        cb_push_back(cb_q_out, Rb * C);
        return;
#endif
        // Raw LLK, not ckl::matmul_block (Perf 1, measured on one core at Rb 5, C 2, Kt_q 48, kb_q 4, HiFi2, fp32 DEST:
        // helper 16.46 us -> 13.21 us, 1.11-1.78x over the domain shapes). The helper's Out path waits for and pops
        // its interm spill at the end of every K-block (the next block's unpack waits for every pack of this one) and
        // reloads the partials into DEST on the last block, and it exposes neither matmul_block_k nor the Blackhole
        // row MOP. Here: per K-block and row one matmul_block_k over the kb_q steps; the fp32 partials L1-accumulate
        // in cb_q_interm to the end; then one fp32 -> bf8 copy pass, pushed per output row group of sb_h rows in the
        // writer's subblock-major order so the q writes overlap it.
        constexpr uint32_t out_tiles = Rb * C;
        constexpr uint32_t group_tiles = sb_h * C;
        matmul_block_init<true>(cb_qr_block, cb_wqb_block, 0, C, 1, kb_q);
        const uint32_t acc_cb = num_k_blocks > 1 ? cb_q_interm : cb_q_out;
        cb_reserve_back(acc_cb, out_tiles);
        PACK((pack_reconfig_data_format(acc_cb)));
#if defined(QT_FUSE) || defined(QT_FUSEA)
        // The last K-block accumulates on top of its fp32 partials, reloaded into DEST by unpack-to-dest (exact), and
        // packs straight to bf8: no separate fp32 -> bf8 pass.
        constexpr uint32_t mm_blocks = num_k_blocks > 1 ? num_k_blocks - 1 : num_k_blocks;
#else
        constexpr uint32_t mm_blocks = num_k_blocks;
#endif
        for (uint32_t kb = 0; kb < mm_blocks; ++kb) {
            if (kb == 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));
            }
            cb_wait_front(cb_qr_block, Rb * kb_q);
            cb_wait_front(cb_wqb_block, kb_q * C);
            for (uint32_t r = 0; r < Rb; ++r) {
                tile_regs_acquire();
                matmul_block_k<true>(cb_qr_block, cb_wqb_block, r * kb_q, 0, 0, 0, C, 1, kb_q, kb_q, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < C; ++c) {
                    const uint32_t sb = (r / sb_h) * (C / sb_w) + c / sb_w;
                    const uint32_t sbm = sb * sb_h * sb_w + (r % sb_h) * sb_w + c % sb_w;
                    pack_tile<true>(c, acc_cb, num_k_blocks > 1 ? r * C + c : sbm);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_qr_block, Rb * kb_q);
            cb_pop_front(cb_wqb_block, kb_q * C);
        }
        if constexpr (num_k_blocks == 1) {
            cb_push_back(cb_q_out, out_tiles);
            return;
        }
#if defined(QT_FUSE) || defined(QT_FUSEA)
        {
            MaybeDeviceZoneScope("q_last");
            static_assert(sb_w == C, "cb_q_out row-major within and across row groups");
#ifdef QT_SPLIT_DEN
            constexpr uint32_t num0 = QT_SPLIT_NUM0, den = QT_SPLIT_DEN, cb_q_out2 = QT_CB_OUT2;
#else
            constexpr uint32_t num0 = 0, den = 0, cb_q_out2 = cb_q_out;
#endif
            auto cb_of = [](uint32_t r, uint32_t c) {
                return qtail::on_noc0<C, num0, den>(r, c) ? cb_q_out2 : cb_q_out;
            };
            auto idx_of = [](uint32_t pushed, uint32_t r, uint32_t c) {
                const bool z = qtail::on_noc0<C, num0, den>(r, c);
                uint32_t n = qtail::count<C, num0, den>(z, pushed, r);
                for (uint32_t j = 0; j < c; ++j) {
                    n += qtail::on_noc0<C, num0, den>(r, j) == z;
                }
                return n;
            };
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_push_back(cb_q_interm, out_tiles);
            cb_wait_front(cb_q_interm, out_tiles);
            PACK((pack_reconfig_data_format(cb_q_out)));
            cb_wait_front(cb_qr_block, Rb * kb_q);
            cb_wait_front(cb_wqb_block, kb_q * C);
            cb_reserve_back(cb_q_out, out_tiles);
            if constexpr (den != 0) {
                cb_reserve_back(cb_q_out2, qtail::count<C, num0, den>(true, 0, Rb));
            }
            uint32_t pushed = 0;
            for (uint32_t r = 0; r < Rb; ++r) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_wqb_block, cb_q_interm);
                copy_init(cb_q_interm);
                copy_block(cb_q_interm, r * C, 0, C);
                reconfig_data_format_srca(cb_q_interm, cb_wqb_block);
                matmul_block_init<true>(cb_qr_block, cb_wqb_block, 0, C, 1, kb_q);
                matmul_block_k<true>(cb_qr_block, cb_wqb_block, r * kb_q, 0, 0, 0, C, 1, kb_q, kb_q, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < C; ++c) {
                    pack_tile<true>(c, cb_of(r, c), idx_of(pushed, r, c));
                }
                tile_regs_release();
                if ((r + 1) % sb_h == 0) {
                    const uint32_t n1 = qtail::count<C, num0, den>(false, pushed, r + 1);
                    const uint32_t n0 = qtail::count<C, num0, den>(true, pushed, r + 1);
                    if (n1) {
                        cb_push_back(cb_q_out, n1);
                    }
                    if (n0) {
                        cb_push_back(cb_q_out2, n0);
                    }
                    pushed = r + 1;
                }
            }
            cb_pop_front(cb_qr_block, Rb * kb_q);
            cb_pop_front(cb_wqb_block, kb_q * C);
            cb_pop_front(cb_q_interm, out_tiles);
        }
        return;
#endif
        MaybeDeviceZoneScope("q_out");
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_q_interm, out_tiles);
        cb_wait_front(cb_q_interm, out_tiles);
        reconfig_data_format_srca(cb_wqb_block, cb_q_interm);
        copy_init(cb_q_interm);
        PACK((pack_reconfig_data_format(cb_q_out)));
        for (uint32_t r0 = 0; r0 < Rb; r0 += sb_h) {
            cb_reserve_back(cb_q_out, group_tiles);
            for (uint32_t r = r0; r < r0 + sb_h; ++r) {
                tile_regs_acquire();
                copy_block(cb_q_interm, r * C, 0, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < C; ++c) {
                    const uint32_t sb = (c / sb_w);
                    pack_tile<true>(c, cb_q_out, sb * sb_h * sb_w + (r - r0) * sb_w + c % sb_w);
                }
                tile_regs_release();
            }
            cb_push_back(cb_q_out, group_tiles);
        }
        cb_pop_front(cb_q_interm, out_tiles);
    } else {
        constexpr uint32_t heads = C / 4;
        DataflowBuffer in0(cb_qr_block), in1(cb_wqb_block), x(cb_q_interm), out(cb_q_out);
        DataflowBuffer cs(cb_rope_cs), rot(cb_rot), trans(cb_trans), ext(cb_rot_ext), rin(cb_rope_in);
        cb_reserve_back(cb_q_interm, Rb * C);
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
            true>(in0, in1, x, x, ckl::MatmulBlockShape::of(Rb / sb_h, C / sb_w, sb_h, sb_w, kb_q, num_k_blocks));
        // The packer is left L1-accumulating (matmul_block_helpers.inl); every later pack must overwrite.
        pack_reconfig_l1_acc(0);
        cb_push_back(cb_q_interm, Rb * C);
        MaybeDeviceZoneScope("q_rope");
        indexer_fused::build_rot_ext<cb_trans, cb_rot, cb_rot_ext>(trans, rot, ext);
        cb_wait_front(cb_q_interm, Rb * C);
        for (uint32_t r = 0; r < Rb; r += rope_rows) {
            cb_wait_front(cb_rope_cs, 4 * rope_rows);
            indexer_fused::rope_rotate_block<cb_q_interm, cb_rope_cs, cb_rope_in, cb_rot_ext, cb_q_out>(
                x, cs, rin, ext, out, rope_rows, heads, r * C, C, 0, 2 * rope_rows);
            cb_pop_front(cb_rope_cs, 4 * rope_rows);
        }
        cb_pop_front(cb_q_interm, Rb * C);
        cb_pop_front(cb_rot_ext, 24);
    }
}
