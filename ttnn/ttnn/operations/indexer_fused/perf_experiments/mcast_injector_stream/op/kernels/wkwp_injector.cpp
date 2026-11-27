// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// [wk | weights_proj] senders (rotating, indexer_fused_injector.hpp): the kb_a x 4 K-blocks of wk, then the
// kb_a x Hw K-blocks of weights_proj; rope_hadamard then the rotation (16 tiles) and trans_matrix (1 tile). Every
// sender reads its rounds at the start and multicasts each in its turn to the A cells.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "indexer_fused_injector.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_wk_block = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wp_block = get_compile_time_arg_val(1);
    constexpr uint32_t kb_a = get_compile_time_arg_val(2);
    constexpr uint32_t Kt_a = get_compile_time_arg_val(3);
    constexpr uint32_t Hw = get_compile_time_arg_val(4);
    constexpr uint32_t wk_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t wp_tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t depth_wk = get_compile_time_arg_val(7);
    constexpr bool rope = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t cb_rot = get_compile_time_arg_val(9);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(10);
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t depth_wp = get_compile_time_arg_val(12);
    constexpr auto wk_args = TensorAccessorArgs<13>();
    constexpr auto wp_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rot_args = TensorAccessorArgs<wp_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto trans_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();
    constexpr uint32_t num_k_blocks = Kt_a / kb_a;

    const auto wk = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(0), wk_tile_bytes);
    const auto wp = TensorAccessor(wp_args, get_common_arg_val<uint32_t>(1), wp_tile_bytes);

#ifdef IF_ABL_A
    return;
#endif
    Noc noc;
    auto pipe = mc.sender(noc);
    // K-block kb of a (Kt_a x cols) row-major weight is the contiguous pages kb * kb_a * cols .. + kb_a * cols.
    auto weight_read = [](const auto& src, uint32_t block_tiles, uint32_t tile_bytes) {
        return [&src, block_tiles, tile_bytes](uint32_t kb, uint32_t dst) {
            for (uint32_t t = 0; t < block_tiles; ++t) {
                noc_async_read_tile(kb * block_tiles + t, src, dst + t * tile_bytes);
            }
        };
    };
    auto wk_blocks = indexer_fused::round_class(
        0, num_k_blocks, cb_wk_block, depth_wk, kb_a * 4, wk_tile_bytes, weight_read(wk, kb_a * 4, wk_tile_bytes));
    auto wp_blocks = indexer_fused::round_class(
        num_k_blocks,
        num_k_blocks,
        cb_wp_block,
        depth_wp,
        kb_a * Hw,
        wp_tile_bytes,
        weight_read(wp, kb_a * Hw, wp_tile_bytes));
    if constexpr (!rope) {
#ifdef IF_ABL_KW
        return;
#endif
        wk_blocks.prefetch(mc);
        wp_blocks.prefetch(mc, depth_wk);
        {
            MaybeDeviceZoneScope("inj_wk");
            wk_blocks.send(mc, pipe);
        }
        MaybeDeviceZoneScope("inj_wp");
        wp_blocks.send(mc, pipe);
    } else {
        const auto rot = TensorAccessor(rot_args, get_common_arg_val<uint32_t>(2), rope_tile_bytes);
        const auto trans = TensorAccessor(trans_args, get_common_arg_val<uint32_t>(3), rope_tile_bytes);
        auto rot_round = indexer_fused::round_class(
            2 * num_k_blocks, 1, cb_rot, 1, 16, rope_tile_bytes, [&](uint32_t, uint32_t dst) {
                for (uint32_t t = 0; t < 16; ++t) {
                    noc_async_read_tile(t, rot, dst + t * rope_tile_bytes);
                }
            });
        auto trans_round = indexer_fused::round_class(
            2 * num_k_blocks + 1, 1, cb_trans, 1, 1, rope_tile_bytes, [&](uint32_t, uint32_t dst) {
                noc_async_read_tile(0, trans, dst);
            });
        wk_blocks.prefetch(mc);
        wp_blocks.prefetch(mc, depth_wk);
        rot_round.prefetch(mc);
        trans_round.prefetch(mc);
        {
            MaybeDeviceZoneScope("inj_wk");
            wk_blocks.send(mc, pipe);
        }
        MaybeDeviceZoneScope("inj_wp");
        wp_blocks.send(mc, pipe);
        rot_round.send(mc, pipe);
        trans_round.send(mc, pipe);
    }
#ifdef MCS_TRID
    noc_async_read_set_trid(0);
#endif
}
