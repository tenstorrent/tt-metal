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
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

#if defined(ROWS_PER_BLOCK) && ROW_MAJOR_OUTPUT
#error "the ROWS_PER_BLOCK path does not untilize"
#endif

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
    constexpr auto in_dfb = dfb::input;
    constexpr auto cos_dfb = dfb::cos;
    constexpr auto sin_dfb = dfb::sin;
    constexpr auto trans_mat_dfb = dfb::trans_mat;

#ifndef ROWS_PER_BLOCK
    constexpr auto rotated_in_interm_dfb = dfb::rotated_interm;
    constexpr auto cos_interm_dfb = dfb::cos_interm;
    constexpr auto sin_interm_dfb = dfb::sin_interm;
#endif
    constexpr auto out_dfb = dfb::out;
    constexpr auto Wt = get_arg(args::Wt);
    // Indexed RoPE supplies a per-core runtime head count; other callers keep a compile-time count.
    const auto n_heads = get_arg(args::n_heads);
    constexpr auto rotary_Ht = get_arg(args::rotary_Ht);
#ifndef ROWS_PER_BLOCK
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
#endif

    DataflowBuffer in_dfb_obj(in_dfb);
    DataflowBuffer cos_dfb_obj(cos_dfb);
    DataflowBuffer sin_dfb_obj(sin_dfb);
    DataflowBuffer trans_mat_dfb_obj(trans_mat_dfb);
#ifndef ROWS_PER_BLOCK
    DataflowBuffer rotated_in_interm_dfb_obj(rotated_in_interm_dfb);
    DataflowBuffer cos_interm_dfb_obj(cos_interm_dfb);
    DataflowBuffer sin_interm_dfb_obj(sin_interm_dfb);
#endif
    DataflowBuffer out_dfb_obj(out_dfb);
#if ROW_MAJOR_OUTPUT
    // Row-major output (indexed RoPE with a concat prefix): each tile row leaves as one untilized block of the
    // prefix tiles (from the reader) then the rotated ones, 32 rows of (prefix_Wt + Wt) tiles' width, for the writer.
    constexpr auto prefix_dfb = dfb::prefix;
    constexpr auto rows_dfb = dfb::rows;
    constexpr auto prefix_Wt = get_arg(args::prefix_Wt);
    constexpr uint32_t row_Wt = prefix_Wt + Wt;
    static_assert(prefix_Wt % Wt == 0, "the untilize places the row in blocks of Wt tiles");
    DataflowBuffer prefix_dfb_obj(prefix_dfb);
    DataflowBuffer rows_dfb_obj(rows_dfb);
#endif

    const uint32_t rotary_seq_t_end = seq_t_end < rotary_Ht ? seq_t_end : rotary_Ht;
    const uint32_t my_rotary_seq_tiles = seq_t_start < rotary_seq_t_end ? rotary_seq_t_end - seq_t_start : 0;
    const uint32_t my_cos_sin_tiles = my_rotary_seq_tiles * Wt;

    compute_kernel_hw_startup<SrcOrder::Reverse>(in_dfb, trans_mat_dfb, out_dfb);
#ifndef ROWS_PER_BLOCK
    // Start from the state at the end of each iteration so same-format reconfigurations compile out.
    // TODO(#52395): compute_kernel_hw_startup is a call-once API and should be the kernel's first Tensix-engine call,
    // but here it follows another engine op (init_sfpu / a prior startup); see the issue.
    compute_kernel_hw_startup(cos_interm_dfb, sin_interm_dfb, out_dfb);
#endif

    // Get the trans_mat
    trans_mat_dfb_obj.wait_front(onetile);

#ifdef ROWS_PER_BLOCK
    // Quasar: out = (x @ trans_mat) * sin + x * cos for ROWS_PER_BLOCK rows per DST acquire, one pack; rows run
    // head-major like the reader.
    static_assert(RELOAD_IMPL == 0 || ROWS_PER_BLOCK == 1, "the reload path's cos/sin buffers hold one block of rows");
    pack_init(out_dfb);
    for (uint32_t batch_id = batch_start; batch_id < batch_end; ++batch_id) {
#if RELOAD_IMPL == 0
        if (my_cos_sin_tiles > 0) {
            sin_dfb_obj.wait_front(my_cos_sin_tiles);
            cos_dfb_obj.wait_front(my_cos_sin_tiles);
        }
#endif
        const uint32_t total_rows = n_heads * my_rotary_seq_tiles;
        uint32_t seq_row = 0;  // sequence tile (from seq_t_start) of the block's first row
        for (uint32_t row = 0; row < total_rows; row += ROWS_PER_BLOCK) {
            const uint32_t n_rows = total_rows - row < ROWS_PER_BLOCK ? total_rows - row : ROWS_PER_BLOCK;
            const uint32_t n_tiles = n_rows * Wt;
            in_dfb_obj.wait_front(n_tiles);
#if RELOAD_IMPL == 1
            sin_dfb_obj.wait_front(n_tiles);
            cos_dfb_obj.wait_front(n_tiles);
#endif
            out_dfb_obj.reserve_back(n_tiles);
            matmul_init(in_dfb, trans_mat_dfb);
            ACQ();
            for (uint32_t t = 0; t < n_tiles; ++t) {
                matmul_tiles(in_dfb, trans_mat_dfb, t, 0 /*in1_tile_index*/, t);
            }
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(sin_dfb);
            for (uint32_t i = 0, s = seq_row; i < n_rows; ++i) {
                const uint32_t sin_cos_tile = RELOAD_IMPL == 1 ? 0 : s * Wt;
                for (uint32_t j = 0; j < Wt; ++j) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        sin_dfb, sin_cos_tile + j, i * Wt + j);
                }
                s = s + 1 == my_rotary_seq_tiles ? 0 : s + 1;
            }
            mul_init(in_dfb, cos_dfb, true /*acc_to_dest*/);
            for (uint32_t i = 0; i < n_rows; ++i) {
                const uint32_t sin_cos_tile = RELOAD_IMPL == 1 ? 0 : seq_row * Wt;
                for (uint32_t j = 0; j < Wt; ++j) {
                    mul_tiles(in_dfb, cos_dfb, i * Wt + j, sin_cos_tile + j, i * Wt + j);
                }
                seq_row = seq_row + 1 == my_rotary_seq_tiles ? 0 : seq_row + 1;
            }
            for (uint32_t t = 0; t < n_tiles; ++t) {
                pack_tile(t, out_dfb, t);
            }
            REL();
            out_dfb_obj.push_back(n_tiles);
            in_dfb_obj.pop_front(n_tiles);
#if RELOAD_IMPL == 1
            sin_dfb_obj.pop_front(n_tiles);
            cos_dfb_obj.pop_front(n_tiles);
#endif
        }
#if RELOAD_IMPL == 0
        if (my_cos_sin_tiles > 0) {
            sin_dfb_obj.pop_front(my_cos_sin_tiles);
            cos_dfb_obj.pop_front(my_cos_sin_tiles);
        }
#endif
    }
#else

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
                in_dfb_obj.wait_front(Wt);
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
                    matmul_tiles(in_dfb, trans_mat_dfb, j, in1_index, j);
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
                            ckl::PopPolicy::AtEnd,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Disabled),
                        sin_cos_input(cos_dfb)>{in_dfb_obj, cos_dfb_obj, 0u, sin_cos_row_cnt * Wt},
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

#endif

    // Done with the transformation matrix, so remove from CB
    trans_mat_dfb_obj.pop_front(onetile);
}
