// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Read half of the split [wk | weights_proj] injector (mcs_stream.hpp): wk K-blocks, weights_proj K-blocks;
// rope_hadamard then the rotation and trans_matrix. Same compile-time layout as wkwp_injector.cpp; the staging CBs come
// in as MCS_* defines.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mcs_stream.hpp"

#ifndef MCS_KW_ROT_STAGE_CB
#define MCS_KW_ROT_STAGE_CB 0  // nope: no such class
#endif
#ifndef MCS_KW_TRANS_STAGE_CB
#define MCS_KW_TRANS_STAGE_CB 0  // nope: no such class
#endif

void kernel_main() {
    constexpr uint32_t kb_a = get_compile_time_arg_val(2);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(3);
    constexpr uint32_t Hw = get_compile_time_arg_val(4);
    constexpr uint32_t wk_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t wp_tile_bytes = get_compile_time_arg_val(6);
    constexpr bool rope = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(11);
    constexpr auto wk_args = TensorAccessorArgs<13>();
    constexpr auto wp_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rot_args = TensorAccessorArgs<wp_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto trans_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr uint32_t num_k_blocks = Kt_a / kb_a;

    const auto wk = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(0), wk_tile_bytes);
    const auto wp = TensorAccessor(wp_args, get_common_arg_val<uint32_t>(1), wp_tile_bytes);
    auto weight_read = [](const auto& src, uint32_t block_tiles, uint32_t tile_bytes) {
        return [&src, block_tiles, tile_bytes](uint32_t kb, uint32_t dst) {
            for (uint32_t t = 0; t < block_tiles; ++t) {
                noc_async_read_tile(kb * block_tiles + t, src, dst + t * tile_bytes);
            }
        };
    };
    mcs::read_class(
        num_k_blocks,
        MCS_WK_STAGE_CB,
        kb_a * 4,
        kb_a * 4 * wk_tile_bytes,
        MCS_WK_STAGE_DEPTH,
        weight_read(wk, kb_a * 4, wk_tile_bytes));
    mcs::read_class(
        num_k_blocks,
        MCS_WP_STAGE_CB,
        kb_a * Hw,
        kb_a * Hw * wp_tile_bytes,
        MCS_WP_STAGE_DEPTH,
        weight_read(wp, kb_a * Hw, wp_tile_bytes));
    if constexpr (rope) {
        const auto rot = TensorAccessor(rot_args, get_common_arg_val<uint32_t>(2), rope_tile_bytes);
        const auto trans = TensorAccessor(trans_args, get_common_arg_val<uint32_t>(3), rope_tile_bytes);
        mcs::read_class(1, MCS_KW_ROT_STAGE_CB, 16, 16 * rope_tile_bytes, 1, [&](uint32_t, uint32_t dst) {
            for (uint32_t t = 0; t < 16; ++t) {
                noc_async_read_tile(t, rot, dst + t * rope_tile_bytes);
            }
        });
        mcs::read_class(1, MCS_KW_TRANS_STAGE_CB, 1, rope_tile_bytes, 1, [&](uint32_t, uint32_t dst) {
            noc_async_read_tile(0, trans, dst);
        });
    }
}
