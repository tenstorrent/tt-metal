// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// qr senders (rotating, indexer_fused_injector.hpp): round kb < num_k_blocks is the Rb x kb_q K-block kb of qr;
// rope_hadamard then the rotation, trans_matrix and the TP rank's cos / sin table rows (positions read on device) in
// chunks of rope_rows rows. Every sender reads its rounds at the start and multicasts each in its turn.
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
#include "indexer_fused_roles.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_qr_block = get_compile_time_arg_val(0);
    constexpr uint32_t Rb = get_compile_time_arg_val(1);
    constexpr uint32_t kb_q = get_compile_time_arg_val(2);
    constexpr uint32_t Kt_q = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t depth = get_compile_time_arg_val(5);
    constexpr bool rope = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t cb_rope_cs = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rot = get_compile_time_arg_val(8);
    constexpr uint32_t cb_trans = get_compile_time_arg_val(9);
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t S = get_compile_time_arg_val(11);
    constexpr uint32_t sp = get_compile_time_arg_val(12);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t rope_rows = get_compile_time_arg_val(14);
    constexpr uint32_t cs_depth = get_compile_time_arg_val(15);
    constexpr auto qr_args = TensorAccessorArgs<16>();
    [[maybe_unused]] constexpr auto pos_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto cos_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rot_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto trans_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
    constexpr uint32_t block_tiles = Rb * kb_q;
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;

    const uint32_t qr_addr = get_common_arg_val<uint32_t>(0);
    const auto qr = TensorAccessor(qr_args, qr_addr, tile_bytes);

#ifdef IF_ABL_Q
    return;
#endif
    Noc noc;
    auto pipe = mc.sender(noc);
    [[maybe_unused]] uint32_t u0 = 0, cos_addr = 0, sin_addr = 0, rot_addr = 0, trans_addr = 0;
    if constexpr (rope) {
        uint32_t a = 1;
        const uint32_t kv_addr = get_common_arg_val<uint32_t>(a++);
        cos_addr = get_common_arg_val<uint32_t>(a++);
        sin_addr = get_common_arg_val<uint32_t>(a++);
        rot_addr = get_common_arg_val<uint32_t>(a++);
        trans_addr = get_common_arg_val<uint32_t>(a++);
        const uint32_t p = get_common_arg_val<uint32_t>(a++);
        const uint32_t s = get_common_arg_val<uint32_t>(a++);
        // Positions: read on device every call; the scratch word is the trans slot, overwritten by its round.
        cb_reserve_back(cb_trans, 1);
        const uint32_t scratch = get_write_ptr(cb_trans);
        const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
        noc_async_read(kv_t.get_noc_addr(0), scratch, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t kv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0];
        // Rows p * Rb .. of this chip sit at table tile-rows u0 ..
        u0 = indexer_fused::update_rows(kv, S, sp, s) / 32 + p * Rb;
    }
    auto qr_blocks = indexer_fused::round_class(
        0, num_k_blocks, cb_qr_block, depth, block_tiles, tile_bytes, [&](uint32_t kb, uint32_t dst) {
            for (uint32_t i = 0; i < Rb; ++i) {
                for (uint32_t kk = 0; kk < kb_q; ++kk) {
                    noc_async_read_tile(i * Kt_q + kb * kb_q + kk, qr, dst + (i * kb_q + kk) * tile_bytes);
                }
            }
        });
    if constexpr (!rope) {
#ifndef IF_ABL_QR
        qr_blocks.prefetch(mc);
        MaybeDeviceZoneScope("qr_inj");
        qr_blocks.send(mc, pipe);
#endif
    } else {
        const auto rot = TensorAccessor(rot_args, rot_addr, rope_tile_bytes);
        const auto trans = TensorAccessor(trans_args, trans_addr, rope_tile_bytes);
        const auto cos_t = TensorAccessor(cos_args, cos_addr, rope_tile_bytes);
        const auto sin_t = TensorAccessor(sin_args, sin_addr, rope_tile_bytes);
        auto rot_round =
            indexer_fused::round_class(num_k_blocks, 1, cb_rot, 1, 16, rope_tile_bytes, [&](uint32_t, uint32_t dst) {
                for (uint32_t t = 0; t < 16; ++t) {
                    noc_async_read_tile(t, rot, dst + t * rope_tile_bytes);
                }
            });
        auto trans_round = indexer_fused::round_class(
            num_k_blocks + 1, 1, cb_trans, 1, 1, rope_tile_bytes, [&](uint32_t, uint32_t dst) {
                noc_async_read_tile(0, trans, dst);
            });
        // Chunk c: cos rows then sin rows of rows c * rope_rows ..
        constexpr uint32_t chunk_tiles = 4 * rope_rows;
        auto cs_chunks = indexer_fused::round_class(
            num_k_blocks + 2,
            Rb / rope_rows,
            cb_rope_cs,
            cs_depth,
            chunk_tiles,
            rope_tile_bytes,
            [&](uint32_t c, uint32_t dst) {
                const uint32_t page0 = 2 * (u0 + c * rope_rows);
                for (uint32_t t = 0; t < 2 * rope_rows; ++t) {
                    noc_async_read_tile(page0 + t, cos_t, dst + t * rope_tile_bytes);
                    noc_async_read_tile(page0 + t, sin_t, dst + (2 * rope_rows + t) * rope_tile_bytes);
                }
            });
        qr_blocks.prefetch(mc);
        rot_round.prefetch(mc);
        trans_round.prefetch(mc);
        cs_chunks.prefetch(mc);
        MaybeDeviceZoneScope("qr_inj");
        qr_blocks.send(mc, pipe);
        rot_round.send(mc, pipe);
        trans_round.send(mc, pipe);
        cs_chunks.send(mc, pipe);
    }
#ifdef MCS_TRID
    noc_async_read_set_trid(0);
#endif
}
