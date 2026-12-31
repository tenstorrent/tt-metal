// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 tilize / untilize (Quasar and Blackhole) with only the id-free 2.0 compute API.
// Compile-time args: op (kind in bits 0-1: 0 = tilize, 1 = untilize, 2 = untilize from L1, Blackhole; + 4, untilize:
// every tile row is reserved (from L1: and waited for) at once and each block is picked by the block op's tile
// indices; + 8, untilize: packed with ReLU, the init's Relu::MaxThreshold at 0.5; + 16, untilize: the init is called
// for every block, right before its pack (after the math), instead of once before the loop; + 32, untilize: narrow_row
// with row_num_datums FACE_C_DIM, the first face column of each tile, so a tile row takes full / 2 out tiles), rows
// (tile rows), block, full (row width in tiles), entry (tiles per DFB entry; divides block, so DFB counts are tiles /
// entry), rt (untilize: tile rows per call; divides rows), off (untilize: Dest offset, used as both tile_dst_ct_offset
// and tile_dst_rt_offset).
//   * tilize: per tile row, tilize_block of `block` tiles from a row-major in DFB (rows `block` tiles wide) to out.
//     tilize_block self-syncs Dest. With entry > 1 all tile rows are waited for at once and each is picked by
//     tilize_block's tile indices (row r starts at tile r * block).
//   * untilize: per group of `rt` tile rows, per column block: copy_block of rt * block tiles into Dest from tile
//     2 * off (Float32: copy_direct_to_dest under one Dest borrow, compute_api_2_0_copy.h), then one
//     pack_untilize_dest_block packs the rt rows to the row-major out DFB (rows `full` tiles wide).
//   * untilize from L1: per tile row, per column block: pack_untilize_src_to_dest_block unpacks `block` tiles from the
//     in DFB and packs them to the row-major out DFB. It self-syncs Dest.
// Each op ends with its uninit (tilize_uninit / pack_untilize_uninit; they undo nothing on Quasar).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack_untilize.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "api/compute/experimental/2_0/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/llk_operand_from_tokens.h"
#include "experimental/kernel_args.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/compute_api_2_0_copy.h"

namespace ex = ckernel::experimental;

void kernel_main() {
    using In = LLKOperandFrom<dfb::in0>;
    using Out = LLKOperandFrom<dfb::out0>;
    constexpr std::uint32_t op = get_arg(args::op) & 3;
    constexpr bool at_once = (get_arg(args::op) & 4) != 0;
    constexpr ex::Relu relu = (get_arg(args::op) & 8) != 0 ? ex::Relu::MaxThreshold : ex::Relu::None;
    constexpr std::uint32_t relu_threshold = relu == ex::Relu::None ? 0 : 0x3f00;  // Float16_b 0.5
    constexpr bool late_init = (get_arg(args::op) & 16) != 0;
    constexpr bool narrow = (get_arg(args::op) & 32) != 0;
    constexpr std::uint32_t row_datums = narrow ? FACE_C_DIM : TILE_C_DIM;
    constexpr std::uint32_t out_div = narrow ? 2 : 1;  // tile rows of narrow rows are half as wide in out tiles
    constexpr std::uint32_t rows = get_arg(args::rows);
    constexpr std::uint32_t block = get_arg(args::block);
    constexpr std::uint32_t full = get_arg(args::full);
    constexpr std::uint32_t entry = get_arg(args::entry);
    constexpr std::uint32_t rt = get_arg(args::rt);
    constexpr std::uint32_t off = get_arg(args::off);
    static_assert(full % block == 0, "no tails: block must divide the row width");
    static_assert(block % entry == 0, "a block is whole DFB entries");
    static_assert(rt * full % (out_div * entry) == 0, "the rows of one reserve are whole DFB entries");
#ifdef ARCH_QUASAR
    static_assert(op != 2, "op 2 (untilize from L1) is Blackhole-only: its body is empty on Quasar");
#endif

    DataflowBuffer in(dfb::in0);
    DataflowBuffer out(dfb::out0);
    ckernel::compute_kernel_hw_startup(in.template front<In>(), out.template back<Out>());

    if constexpr (op == 0) {
        ex::tilize_init<block>(in.template front<In>(), out.template back<Out>());
        if constexpr (entry > 1) {
            in.wait_front(rows * block / entry);
            out.reserve_back(rows * block / entry);
            for (std::uint32_t r = 0; r < rows; ++r) {
                ex::tilize_block<block>(in.template front<In>(), out.template back<Out>(), r * block, r * block);
            }
            out.push_back(rows * block / entry);
            in.pop_front(rows * block / entry);
        } else {
            for (std::uint32_t r = 0; r < rows; ++r) {
                in.wait_front(block / entry);
                out.reserve_back(block / entry);
                ex::tilize_block<block>(in.template front<In>(), out.template back<Out>());
                out.push_back(block / entry);
                in.pop_front(block / entry);
            }
        }
        ex::tilize_uninit(in.template front<In>(), out.template back<Out>());
    } else if constexpr (op == 1) {
        copy_init(in.template front<In>());
        const auto untilize_init = [&out] {
            ex::pack_untilize_dest_init<
                block,
                full,
                false /*diagonal*/,
                narrow /*narrow_row*/,
                row_datums /*row_num_datums*/,
                false /*dense*/,
                true /*configure_remap*/,
                relu,
                relu_threshold>(out.template back<Out>());
        };
        if constexpr (!late_init) {
            untilize_init();
        }
        if constexpr (at_once) {
            out.reserve_back(rows * full / out_div / entry);
        }
        for (std::uint32_t r = 0; r < rows; r += rt) {
            if constexpr (!at_once) {
                out.reserve_back(rt * full / out_div / entry);
            }
            for (std::uint32_t c = 0; c < full / block; ++c) {
                in.wait_front(rt * block / entry);
                ckernel::tile_regs_acquire();
                copy_block<rt * block>(in.template front<In>(), 0 /*start_itile*/, 2 * off /*start_idst*/);
                ckernel::tile_regs_commit();
                ckernel::tile_regs_wait();
                if constexpr (late_init) {
                    untilize_init();
                }
                ex::pack_untilize_dest_block<
                    block,
                    full,
                    false /*diagonal*/,
                    narrow /*narrow_row*/,
                    row_datums /*row_num_datums*/,
                    off /*tile_dst_ct_offset*/,
                    false /*dense*/,
                    rt /*block_rt_dim*/>(
                    out.template back<Out>(),
                    c /*block_c_index*/,
                    off /*tile_dst_rt_offset*/,
                    at_once ? r * full / out_div : 0 /*output_tile_index*/);
                ckernel::tile_regs_release();
                in.pop_front(rt * block / entry);
            }
            if constexpr (!at_once) {
                out.push_back(rt * full / out_div / entry);
            }
        }
        if constexpr (at_once) {
            out.push_back(rows * full / out_div / entry);
        }
        ex::pack_untilize_uninit(out.template back<Out>());
    } else {
#ifndef ARCH_QUASAR  // pack_untilize_src_to_dest_* is Blackhole-only
        ex::pack_untilize_src_to_dest_init<block, full, relu, relu_threshold>(
            in.template front<In>(), out.template back<Out>());
        if constexpr (at_once) {
            in.wait_front(rows * full / entry);
            out.reserve_back(rows * full / entry);
        }
        for (std::uint32_t r = 0; r < rows; ++r) {
            if constexpr (!at_once) {
                out.reserve_back(full / entry);
            }
            for (std::uint32_t c = 0; c < full / block; ++c) {
                if constexpr (at_once) {
                    ex::pack_untilize_src_to_dest_block<block, full>(
                        in.template front<In>(),
                        out.template back<Out>(),
                        c /*block_c_index*/,
                        r * full + c * block /*input_tile_index*/,
                        r * full /*output_tile_index*/);
                } else {
                    in.wait_front(block / entry);
                    ex::pack_untilize_src_to_dest_block<block, full>(
                        in.template front<In>(), out.template back<Out>(), c);
                    in.pop_front(block / entry);
                }
            }
            if constexpr (!at_once) {
                out.push_back(full / entry);
            }
        }
        if constexpr (at_once) {
            out.push_back(rows * full / entry);
            in.pop_front(rows * full / entry);
        }
        ex::pack_untilize_uninit(out.template back<Out>());
#endif
    }
}
