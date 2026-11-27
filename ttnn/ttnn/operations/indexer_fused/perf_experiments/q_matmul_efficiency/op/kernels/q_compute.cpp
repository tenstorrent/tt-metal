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
        // Raw LLK (bypasses ckl::matmul_block): per K-block and row one matmul_block_k over the kb_q steps on the
        // Blackhole row MOP; fp32 partials L1-accumulate in cb_q_interm to the end (no per-K-block drain handshake,
        // no last-block reload), then one fp32 -> bf8 pass in the writer's subblock-major order.
        constexpr uint32_t out_tiles = Rb * C;
        matmul_block_init<true>(cb_qr_block, cb_wqb_block, 0, C, 1, kb_q);
        const uint32_t acc_cb = num_k_blocks > 1 ? cb_q_interm : cb_q_out;
        cb_reserve_back(acc_cb, out_tiles);
        PACK((pack_reconfig_data_format(acc_cb)));
        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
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
        if constexpr (num_k_blocks > 1) {
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_push_back(cb_q_interm, out_tiles);
            cb_wait_front(cb_q_interm, out_tiles);
            cb_reserve_back(cb_q_out, out_tiles);
            reconfig_data_format_srca(cb_wqb_block, cb_q_interm);
            copy_init(cb_q_interm);
            PACK((pack_reconfig_data_format(cb_q_out)));
            for (uint32_t r = 0; r < Rb; ++r) {
                tile_regs_acquire();
                copy_block(cb_q_interm, r * C, 0, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < C; ++c) {
                    const uint32_t sb = (r / sb_h) * (C / sb_w) + c / sb_w;
                    pack_tile<true>(c, cb_q_out, sb * sb_h * sb_w + (r % sb_h) * sb_w + c % sb_w);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_q_interm, out_tiles);
        }
        cb_push_back(cb_q_out, out_tiles);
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
