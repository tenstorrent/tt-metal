// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#if ROW_MAJOR_OUTPUT
#include "api/compute/pack_untilize.h"
#elif defined(INDEXED_PACK_HEADS)
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#ifdef INDEXED_ROUND_BFP4
#include "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/common/kernels/round_bfp.hpp"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#endif
#endif
#ifdef INDEXED_RM_INPUT
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#endif
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace ckl = compute_kernel_lib;

ALWI void ACQ() {
    tile_regs_acquire();
    tile_regs_wait();
}
ALWI void REL() {
    tile_regs_commit();
    tile_regs_release();
}

void kernel_main() {
    auto batch_start = get_arg(args::batch_start);
    auto batch_end = get_arg(args::batch_end);
    auto seq_t_start = get_arg(args::seq_t_start);
    auto seq_t_end = get_arg(args::seq_t_end);

    constexpr uint32_t onetile = 1;
    // Magic CB indices are gone: each buffer is a named DFB binding. The local
    // aliases keep the LLK/FIFO call sites readable; each is the dfb:: handle,
    // which converts implicitly to a CB id at the LLK call sites.
#ifdef INDEXED_RM_INPUT
    // Keep the full head in the local tile buffer until its unrotated channels are packed.
    constexpr auto in_dfb = dfb::prefix;
    constexpr auto tail_offset = get_arg(args::prefix_Wt);
    DataflowBuffer raw(dfb::input);
#else
    constexpr auto in_dfb = dfb::input;
    constexpr uint32_t tail_offset = 0;
#endif
    constexpr auto cos_dfb = dfb::cos;
    constexpr auto sin_dfb = dfb::sin;
    constexpr auto trans_mat_dfb = dfb::trans_mat;

    constexpr auto rotated_in_interm_dfb = dfb::rotated_interm;
    constexpr auto cos_interm_dfb = dfb::cos_interm;
    constexpr auto sin_interm_dfb = dfb::sin_interm;
    constexpr auto out_dfb = dfb::out;
    constexpr auto Wt = get_arg(args::Wt);
    // Indexed RoPE supplies a per-core runtime head count; other callers keep a compile-time count.
    const auto n_heads = get_arg(args::n_heads);
    constexpr auto rotary_Ht = get_arg(args::rotary_Ht);
    constexpr auto bulk_block_input = [](auto dfb_id) {
        return ckl::input(
            dfb_id,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::AtEnd,
            ckl::InputTileMapping::Block,
            ckl::DataFormatReconfig::Disabled);
    };
    constexpr auto bulk_output = [](auto dfb_id) {
        return ckl::output(dfb_id, ckl::ReservePolicy::None, ckl::PushPolicy::AtEnd, ckl::DataFormatReconfig::Disabled);
    };
    constexpr auto sin_cos_input = [](auto dfb_id) {
        return ckl::input(
            dfb_id,
            RELOAD_IMPL == 0 ? ckl::WaitPolicy::None : ckl::WaitPolicy::Upfront,
            RELOAD_IMPL == 0 ? ckl::PopPolicy::None : ckl::PopPolicy::AtEnd,
            ckl::InputTileMapping::Block,
            ckl::DataFormatReconfig::Disabled,
            RELOAD_IMPL == 0 ? ckl::TileAddressing::Offset : ckl::TileAddressing::Direct);
    };

    DataflowBuffer in_dfb_obj(in_dfb);
    DataflowBuffer cos_dfb_obj(cos_dfb);
    DataflowBuffer sin_dfb_obj(sin_dfb);
    DataflowBuffer trans_mat_dfb_obj(trans_mat_dfb);
    DataflowBuffer rotated_in_interm_dfb_obj(rotated_in_interm_dfb);
    DataflowBuffer cos_interm_dfb_obj(cos_interm_dfb);
    DataflowBuffer sin_interm_dfb_obj(sin_interm_dfb);
    DataflowBuffer out_dfb_obj(out_dfb);
#if ROW_MAJOR_OUTPUT || defined(INDEXED_PACK_HEADS)
    // Row-major output (indexed RoPE with a concat prefix): each tile row leaves as one untilized block of the
    // prefix tiles (from the reader) then the rotated ones, 32 rows of (prefix_Wt + Wt) tiles' width, for the writer.
    constexpr auto prefix_dfb = dfb::prefix;
    constexpr auto rows_dfb = dfb::rows;
    constexpr auto prefix_Wt = get_arg(args::prefix_Wt);
    constexpr uint32_t row_Wt = prefix_Wt + Wt;
    static_assert(prefix_Wt % Wt == 0, "the untilize places the row in blocks of Wt tiles");
#ifdef INDEXED_RM_INPUT
    auto& prefix_dfb_obj = in_dfb_obj;
#else
    DataflowBuffer prefix_dfb_obj(prefix_dfb);
#endif
    DataflowBuffer rows_dfb_obj(rows_dfb);
#endif

    const uint32_t rotary_seq_t_end = seq_t_end < rotary_Ht ? seq_t_end : rotary_Ht;
    const uint32_t my_rotary_seq_tiles = seq_t_start < rotary_seq_t_end ? rotary_seq_t_end - seq_t_start : 0;
    const uint32_t my_cos_sin_tiles = my_rotary_seq_tiles * Wt;

    compute_kernel_hw_startup<SrcOrder::Reverse>(in_dfb, trans_mat_dfb, out_dfb);
    // Start from the state at the end of each iteration so same-format reconfigurations compile out.
    // TODO(#52395): compute_kernel_hw_startup is a call-once API and should be the kernel's first Tensix-engine call,
    // but here it follows another engine op (init_sfpu / a prior startup); see the issue.
    compute_kernel_hw_startup(cos_interm_dfb, sin_interm_dfb, out_dfb);

    // Get the trans_mat
    trans_mat_dfb_obj.wait_front(onetile);

    uint32_t in0_index = 0;
    uint32_t in1_index = 0;
    uint32_t interm_index = 0;

    for (uint32_t batch_id = batch_start; batch_id < batch_end; ++batch_id) {
#if RELOAD_IMPL == 0
        if (my_cos_sin_tiles > 0) {
            sin_dfb_obj.wait_front(my_cos_sin_tiles);
            cos_dfb_obj.wait_front(my_cos_sin_tiles);
        }
#endif
        for (uint32_t head_num = 0; head_num < n_heads; ++head_num) {
            uint32_t sin_cos_row_cnt = 0;
            for (uint32_t seq_tile = seq_t_start; seq_tile < rotary_seq_t_end; ++seq_tile) {
                // input cb wait and reserve
#ifdef INDEXED_RM_INPUT
                ckl::tilize<row_Wt, dfb::input, in_dfb>(raw, in_dfb_obj, 1);
#endif
                in_dfb_obj.wait_front(tail_offset + Wt);
#if RELOAD_IMPL == 1
                sin_dfb_obj.wait_front(Wt);
                cos_dfb_obj.wait_front(Wt);
#endif

                rotated_in_interm_dfb_obj.reserve_back(Wt);
                sin_interm_dfb_obj.reserve_back(Wt);
                cos_interm_dfb_obj.reserve_back(Wt);
                out_dfb_obj.reserve_back(Wt);

                // // rotated = x @ trans_mat
                // Matmul uses SrcOrder::Reverse: trans_mat is SrcA and input is SrcB.
                reconfig_data_format(cos_interm_dfb, trans_mat_dfb, sin_interm_dfb, in_dfb);
                pack_reconfig_data_format(out_dfb, rotated_in_interm_dfb);
                matmul_init(in_dfb, trans_mat_dfb);
#ifdef ARCH_QUASAR
                // Quasar: pack_reconfig_data_format only changes the format; pack_init is what retargets the
                // packer BFD to a DFB. Without it every pack_tile below writes to the last pack_init'd DFB.
                pack_init(rotated_in_interm_dfb);
#endif
                ACQ();
                for (uint32_t j = 0; j < Wt; ++j) {
                    matmul_tiles(in_dfb, trans_mat_dfb, tail_offset + j, in1_index, j);
                    pack_tile(j, rotated_in_interm_dfb, j);
                }
                REL();
                rotated_in_interm_dfb_obj.push_back(Wt);
                reconfig_data_format(trans_mat_dfb, rotated_in_interm_dfb, in_dfb, sin_dfb);
                pack_reconfig_data_format(rotated_in_interm_dfb, sin_interm_dfb);
                mul_init(rotated_in_interm_dfb, sin_dfb);
#ifdef ARCH_QUASAR
                pack_init(sin_interm_dfb);
#endif
                // sin_interim = rotated * sin
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    ckl::IterationShape::tiles(Wt).block_size(/*block_size=*/Wt),
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        bulk_block_input(rotated_in_interm_dfb),
                        sin_cos_input(sin_dfb)>{rotated_in_interm_dfb_obj, sin_dfb_obj, 0u, sin_cos_row_cnt * Wt},
                    ckl::PackTile<bulk_output(sin_interm_dfb)>{sin_interm_dfb_obj});

                reconfig_data_format(rotated_in_interm_dfb, in_dfb, sin_dfb, cos_dfb);
                pack_reconfig_data_format(sin_interm_dfb, cos_interm_dfb);
#ifdef ARCH_QUASAR
                // Quasar bakes the operand BFDs into the binary init, so re-init for (input, cos), and retarget
                // the packer to cos_interm. WH/BH reuse the (rotated_interm, sin) init above.
                mul_init(in_dfb, cos_dfb);
                pack_init(cos_interm_dfb);
#endif
                // cos_interim = x * cos
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    ckl::IterationShape::tiles(Wt).block_size(/*block_size=*/Wt),
                    ckl::BinaryFpu<
                        ckl::BinaryFpuOp::Mul,
                        ckl::input(
                            in_dfb,
                            ckl::WaitPolicy::None,
                            tail_offset ? ckl::PopPolicy::None : ckl::PopPolicy::AtEnd,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Disabled,
                            tail_offset ? ckl::TileAddressing::Offset : ckl::TileAddressing::Direct),
                        sin_cos_input(cos_dfb)>{in_dfb_obj, cos_dfb_obj, tail_offset, sin_cos_row_cnt * Wt},
                    ckl::PackTile<bulk_output(cos_interm_dfb)>{cos_interm_dfb_obj});

                reconfig_data_format(in_dfb, cos_interm_dfb, cos_dfb, sin_interm_dfb);
                pack_reconfig_data_format(cos_interm_dfb, out_dfb);
#ifdef ARCH_QUASAR
                // ckl::add re-inits the unpack side itself but does not retarget the packer.
                pack_init(out_dfb);
#endif
                // out = cos_interim + sin_interim
                ckl::add<bulk_block_input(cos_interm_dfb), bulk_block_input(sin_interm_dfb), bulk_output(out_dfb)>(
                    ckl::IterationShape::tiles(Wt).block_size(/*block_size=*/Wt),
                    cos_interm_dfb_obj,
                    sin_interm_dfb_obj,
                    out_dfb_obj);

#if ROW_MAJOR_OUTPUT
                // Untilize the prefix, then the rotated tiles, into one block of 32 full-width rows. The rotation's
                // last op (out = cos_interim + sin_interim) left srcA set for cos_interm and the packer for out.
                rows_dfb_obj.reserve_back(row_Wt);
                reconfig_data_format_srca(cos_interm_dfb, prefix_dfb);
                pack_reconfig_data_format(out_dfb, rows_dfb);
                pack_untilize_init<Wt, row_Wt>(prefix_dfb, rows_dfb);
                for (uint32_t block = 0; block < prefix_Wt / Wt; ++block) {
                    prefix_dfb_obj.wait_front(Wt);
                    pack_untilize_block<Wt, row_Wt>(prefix_dfb, 1, rows_dfb, block);
                    prefix_dfb_obj.pop_front(Wt);
                }
                out_dfb_obj.wait_front(Wt);
                pack_untilize_block<Wt, row_Wt>(out_dfb, 1, rows_dfb, prefix_Wt / Wt);
                out_dfb_obj.pop_front(Wt);
                pack_untilize_uninit(rows_dfb);
                rows_dfb_obj.push_back(row_Wt);
                // Back to those formats, which the next tile row's first reconfigure starts from.
                reconfig_data_format_srca(out_dfb, cos_interm_dfb);
                pack_reconfig_data_format(rows_dfb, out_dfb);
#elif defined(INDEXED_PACK_HEADS)
                // Preserve the BF16 rounding point before typecast, including the rotated tail.
                // Each half of DEST holds at least four tiles with either accumulator precision.
                static_assert(row_Wt % 4 == 0 && Wt == 2);
                if constexpr (!tail_offset) {
                    prefix_dfb_obj.wait_front(prefix_Wt);
                }
                out_dfb_obj.wait_front(Wt);
                rows_dfb_obj.reserve_back(row_Wt);
                pack_reconfig_data_format(out_dfb, rows_dfb);
                copy_init(prefix_dfb);
#ifdef INDEXED_ROUND_BFP4
                MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
#endif
                constexpr uint32_t block = 4;
                for (uint32_t base = 0; base < row_Wt; base += block) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < block; ++i) {
                        const uint32_t tile = base + i;
                        if (tile < prefix_Wt) {
                            copy_tile(prefix_dfb, tile, i);
                        } else {
                            copy_tile(out_dfb, tile - prefix_Wt, i);
                        }
#ifdef INDEXED_ROUND_BFP4
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::ckv_round_bfp_face<3>, i, VectorMode::RC)));
#endif
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < block; ++i) {
                        pack_tile(i, rows_dfb);
                    }
                    tile_regs_release();
                }
                prefix_dfb_obj.pop_front(tail_offset ? row_Wt : prefix_Wt);
                out_dfb_obj.pop_front(Wt);
                rows_dfb_obj.push_back(row_Wt);
                pack_reconfig_data_format(rows_dfb, out_dfb);
#endif

#if RELOAD_IMPL == 0
                // no-reload needs to increment this counter
                // Used a sin/cos row
                sin_cos_row_cnt++;
#endif
            }
        }

#if RELOAD_IMPL == 0
        if (my_cos_sin_tiles > 0) {
            sin_dfb_obj.pop_front(my_cos_sin_tiles);
            cos_dfb_obj.pop_front(my_cos_sin_tiles);
        }
#endif
    }

    // Done with the transformation matrix, so remove from CB
    trans_mat_dfb_obj.pop_front(onetile);
}
