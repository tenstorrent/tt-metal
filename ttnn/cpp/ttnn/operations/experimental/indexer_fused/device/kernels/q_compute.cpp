// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q compute, per row block (Rbp = Rb / row_blocks rows): q block = qr (Rbp x Kt_q) @ wq_b columns (Kt_q x C), K-blocked
// by kb_q, packer L1 accumulation into
// the DEST-width interm CB, the last K-block on top of the reloaded partials packed to bf8. rope_hadamard: the fp32
// block stays in the interm CB (tile-row major), then RoPE at the TP rank's positions + rotation per head
// (indexer_fused_rope.hpp) in row chunks of rope_rows (cos / sin streamed per chunk) -> bf8.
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
#include "indexer_fused_matmul_block.hpp"
#include "indexer_fused_args.hpp"
#include "indexer_fused_rope.hpp"

namespace ckl = indexer_fused_ckl;

void kernel_main() {
    namespace ct = indexer_fused::q_compute_ct;
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(ct::CB_QR_BLOCK);
    constexpr uint32_t cb_wqb_block = get_compile_time_arg_val(ct::CB_WQB_BLOCK);
    constexpr uint32_t cb_q_interm = get_compile_time_arg_val(ct::CB_Q_INTERM);
    constexpr uint32_t cb_q_out = get_compile_time_arg_val(ct::CB_Q_OUT);
    constexpr uint32_t Rb = get_compile_time_arg_val(ct::RB);
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t kb_q = get_compile_time_arg_val(ct::KB_Q);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(ct::NUM_K_BLOCKS);
    constexpr uint32_t sb_h = get_compile_time_arg_val(ct::SB_H);
    constexpr uint32_t sb_w = get_compile_time_arg_val(ct::SB_W);
    constexpr bool ssmax = get_compile_time_arg_val(ct::SSMAX) != 0;
    constexpr bool rope = get_compile_time_arg_val(ct::ROPE) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(ct::CB_ROPE_CS);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(ct::CB_ROT);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(ct::CB_TRANS);
    constexpr uint32_t cb_rot_ext = get_compile_time_arg_val(ct::CB_ROT_EXT);
    constexpr uint32_t cb_rope_in = get_compile_time_arg_val(ct::CB_ROPE_IN);
    constexpr uint32_t rope_rows = get_compile_time_arg_val(ct::ROPE_ROWS);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr uint32_t Rbp = Rb / row_blocks;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qr_block, cb_wqb_block, cb_q_out);

    for (uint32_t b = 0; b < row_blocks; ++b) {
        DeviceZoneScopedN("q_mm");
        if constexpr (ssmax) {
            // [log(pos+1), 1] @ [scale; bias] fits in one padded K tile. Apply after TP reduction,
            // before RoPE and the first bf8 cast. The multiplier never leaves this core.
            constexpr uint32_t cb_scale = indexer_fused::cb::Q_SCALE;
            constexpr uint32_t cb_q = indexer_fused::cb::PROJECTED_Q;
            constexpr uint32_t cb_scaled = rope ? cb_q_interm : cb_q_out;
            DataflowBuffer pos(cb_qr_block), coeff(cb_wqb_block), scale(cb_scale), projected(cb_q), scaled(cb_scaled);
            ckl::matmul_block<
                false,
                false,
                ckl::LastBlockTarget::Out,
                ckl::OutputCBLayout::SubblockMajor,
                ckl::matmul_config::InitMode::Short,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                ckl::InputPolicy::WaitAndPopPerKBlock>(
                pos, coeff, scale, scale, ckl::MatmulBlockShape::of(Rbp, C / sb_w, 1, sb_w, 1, 1));
            ckl::mul<ckl::input(cb_q), ckl::input(cb_scale), ckl::output(cb_scaled)>(
                ckl::IterationShape::tiles(Rbp * C), projected, scale, scaled);
        } else if constexpr (!rope) {
            // Raw LLK, not ckl::matmul_block: the helper's Out path waits for and pops its interm spill at the end of
            // every K-block (the next block's unpack waits for every pack of this one) and exposes neither
            // matmul_block_k nor the Blackhole row MOP; on one Q core this is about 1.25x faster. Here: per K-block and
            // row one matmul_block_k over the kb_q steps; the fp32 partials of blocks 0 .. nkb-2 L1-accumulate in
            // cb_q_interm; the last K-block reloads each row's partials into DEST (through SrcA), accumulates on top
            // and packs bf8 straight to cb_q_out, pushed per output row group, so the q writes start after the first
            // row of the last block instead of after a separate fp32 -> bf8 pass.
            static_assert(sb_w == C, "cb_q_out is row-major within an output row group");
            constexpr uint32_t out_tiles = Rbp * C;
            constexpr uint32_t group_tiles = sb_h * C;
            matmul_block_init<true>(cb_qr_block, cb_wqb_block, 0, C, 1, kb_q);
            if constexpr (num_k_blocks > 1) {
                cb_reserve_back(cb_q_interm, out_tiles);
                pack_reconfig_data_format(cb_q_interm);
                for (uint32_t kb = 0; kb + 1 < num_k_blocks; ++kb) {
                    if (kb == 1) {
                        pack_reconfig_l1_acc(1);
                    }
                    cb_wait_front(cb_qr_block, Rbp * kb_q);
                    cb_wait_front(cb_wqb_block, kb_q * C);
                    for (uint32_t r = 0; r < Rbp; ++r) {
                        tile_regs_acquire();
                        matmul_block_k<true>(cb_qr_block, cb_wqb_block, r * kb_q, 0, 0, 0, C, 1, kb_q, kb_q, C);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t c = 0; c < C; ++c) {
                            pack_tile<true>(c, cb_q_interm, r * C + c);
                        }
                        tile_regs_release();
                    }
                    cb_pop_front(cb_qr_block, Rbp * kb_q);
                    cb_pop_front(cb_wqb_block, kb_q * C);
                }
                pack_reconfig_l1_acc(0);
                cb_push_back(cb_q_interm, out_tiles);
                cb_wait_front(cb_q_interm, out_tiles);
                pack_reconfig_data_format(cb_q_out);
            }
            DeviceZoneScopedN("q_last");
            cb_wait_front(cb_qr_block, Rbp * kb_q);
            cb_wait_front(cb_wqb_block, kb_q * C);
            for (uint32_t r = 0; r < Rbp; ++r) {
                if (r % sb_h == 0) {
                    cb_reserve_back(cb_q_out, group_tiles);
                }
                tile_regs_acquire();
                if constexpr (num_k_blocks > 1) {
                    reconfig_data_format_srca(cb_wqb_block, cb_q_interm);
                    copy_init(cb_q_interm);
                    copy_block(cb_q_interm, r * C, 0, C);
                    reconfig_data_format_srca(cb_q_interm, cb_wqb_block);
                    matmul_block_init<true>(cb_qr_block, cb_wqb_block, 0, C, 1, kb_q);
                }
                matmul_block_k<true>(cb_qr_block, cb_wqb_block, r * kb_q, 0, 0, 0, C, 1, kb_q, kb_q, C);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < C; ++c) {
                    pack_tile<true>(c, cb_q_out, (r % sb_h) * C + c);
                }
                tile_regs_release();
                if (r % sb_h == sb_h - 1) {
                    cb_push_back(cb_q_out, group_tiles);
                }
            }
            cb_pop_front(cb_qr_block, Rbp * kb_q);
            cb_pop_front(cb_wqb_block, kb_q * C);
            if constexpr (num_k_blocks > 1) {
                cb_pop_front(cb_q_interm, out_tiles);
            }
        } else {
            DataflowBuffer in0(cb_qr_block), in1(cb_wqb_block), x(cb_q_interm);
            cb_reserve_back(cb_q_interm, Rbp * C);
            ckl::matmul_block<
                false,
                true,
                ckl::LastBlockTarget::Interm,
                ckl::OutputCBLayout::TileRowMajor,
                ckl::matmul_config::InitMode::Short,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                ckl::InputPolicy::WaitAndPopPerKBlock,
                true>(in0, in1, x, x, ckl::MatmulBlockShape::of(Rbp / sb_h, C / sb_w, sb_h, sb_w, kb_q, num_k_blocks));
            // The packer is left L1-accumulating (indexer_fused_matmul_block.hpp); every later pack must overwrite.
            pack_reconfig_l1_acc(0);
            cb_push_back(cb_q_interm, Rbp * C);
        }
        if constexpr (rope) {
            constexpr uint32_t heads = C / indexer_fused::kTileRowTiles;
            DataflowBuffer x(cb_q_interm), out(cb_q_out);
            DataflowBuffer cs(cb_rope_cs), rot(cb_rot), trans(cb_trans), ext(cb_rot_ext), rin(cb_rope_in);
            DeviceZoneScopedN("q_rope");
            if (b == 0) {
                indexer_fused::build_rot_ext<cb_trans, cb_rot, cb_rot_ext>(trans, rot, ext);
            }
            cb_wait_front(cb_q_interm, Rbp * C);
            for (uint32_t r = 0; r < Rbp; r += rope_rows) {
                // A chunk of cb_rope_cs: the rope_rows rows' cos, then their sin.
                cb_wait_front(cb_rope_cs, indexer_fused::kRopeCsTiles * rope_rows);
                indexer_fused::rope_rotate_block<cb_q_interm, cb_rope_cs, cb_rope_in, cb_rot_ext, cb_q_out>(
                    x, cs, rin, ext, out, rope_rows, heads, r * C, C, 0, indexer_fused::kRopeRotTiles * rope_rows);
                cb_pop_front(cb_rope_cs, indexer_fused::kRopeCsTiles * rope_rows);
            }
            cb_pop_front(cb_q_interm, Rbp * C);
            if (b + 1 == row_blocks) {
                cb_pop_front(cb_rot_ext, indexer_fused::kRopeExtTiles);
            }
        }
    }
}
