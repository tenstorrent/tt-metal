// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Read half of the split qr injector (mcs_stream.hpp): the qr injector's rounds (qr K-blocks; rope_hadamard then the
// rotation, trans_matrix and cos / sin row chunks) from DRAM into per-class staging CBs. Same compile-time layout as
// qr_injector.cpp; the staging CBs come in as MCS_* defines.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_roles.hpp"
#include "mcs_stream.hpp"

#ifndef MCS_QR_ROT_STAGE_CB
#define MCS_QR_ROT_STAGE_CB 0  // nope: no such class
#endif
#ifndef MCS_QR_TRANS_STAGE_CB
#define MCS_QR_TRANS_STAGE_CB 0  // nope: no such class
#endif
#ifndef MCS_QR_CS_STAGE_CB
#define MCS_QR_CS_STAGE_CB 0  // nope: no such class
#endif
#ifndef MCS_QR_CS_STAGE_DEPTH
#define MCS_QR_CS_STAGE_DEPTH 0  // nope: no such class
#endif

void kernel_main() {
    constexpr uint32_t Rb = get_compile_time_arg_val(1);
    constexpr uint32_t kb_q = get_compile_time_arg_val(2);
    constexpr uint32_t Kt_q = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr bool rope = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t rope_tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t S = get_compile_time_arg_val(11);
    constexpr uint32_t sp = get_compile_time_arg_val(12);
    constexpr uint32_t pos_page_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t rope_rows = get_compile_time_arg_val(14);
    constexpr auto qr_args = TensorAccessorArgs<16>();
    [[maybe_unused]] constexpr auto pos_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto cos_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rot_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto trans_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr uint32_t block_tiles = Rb * kb_q;
    constexpr uint32_t num_k_blocks = Kt_q / kb_q;

    const auto qr = TensorAccessor(qr_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    mcs::read_class(
        num_k_blocks,
        MCS_QR_STAGE_CB,
        block_tiles,
        block_tiles * tile_bytes,
        MCS_QR_STAGE_DEPTH,
        [&](uint32_t kb, uint32_t dst) {
            for (uint32_t i = 0; i < Rb; ++i) {
                for (uint32_t kk = 0; kk < kb_q; ++kk) {
                    noc_async_read_tile(i * Kt_q + kb * kb_q + kk, qr, dst + (i * kb_q + kk) * tile_bytes);
                }
            }
        });
    if constexpr (rope) {
        uint32_t a = 1;
        const uint32_t kv_addr = get_common_arg_val<uint32_t>(a++);
        const uint32_t cos_addr = get_common_arg_val<uint32_t>(a++);
        const uint32_t sin_addr = get_common_arg_val<uint32_t>(a++);
        const uint32_t rot_addr = get_common_arg_val<uint32_t>(a++);
        const uint32_t trans_addr = get_common_arg_val<uint32_t>(a++);
        const uint32_t p = get_common_arg_val<uint32_t>(a++);
        const uint32_t s = get_common_arg_val<uint32_t>(a++);
        const auto rot = TensorAccessor(rot_args, rot_addr, rope_tile_bytes);
        const auto trans = TensorAccessor(trans_args, trans_addr, rope_tile_bytes);
        const auto cos_t = TensorAccessor(cos_args, cos_addr, rope_tile_bytes);
        const auto sin_t = TensorAccessor(sin_args, sin_addr, rope_tile_bytes);
        mcs::read_class(1, MCS_QR_ROT_STAGE_CB, 16, 16 * rope_tile_bytes, 1, [&](uint32_t, uint32_t dst) {
            for (uint32_t t = 0; t < 16; ++t) {
                noc_async_read_tile(t, rot, dst + t * rope_tile_bytes);
            }
        });
        // Positions: read on device every call, into the trans staging slot before its own round overwrites it.
        cb_reserve_back(MCS_QR_TRANS_STAGE_CB, 1);
        const uint32_t scratch = get_write_ptr(MCS_QR_TRANS_STAGE_CB);
        const auto kv_t = TensorAccessor(pos_args, kv_addr, pos_page_bytes);
        noc_async_read(kv_t.get_noc_addr(0), scratch, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t kv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[0];
        const uint32_t u0 = indexer_fused::update_rows(kv, S, sp, s) / 32 + p * Rb;
        mcs::read_class(1, MCS_QR_TRANS_STAGE_CB, 1, rope_tile_bytes, 1, [&](uint32_t, uint32_t dst) {
            noc_async_read_tile(0, trans, dst);
        });
        constexpr uint32_t chunk_tiles = 4 * rope_rows;
        mcs::read_class(
            Rb / rope_rows,
            MCS_QR_CS_STAGE_CB,
            chunk_tiles,
            chunk_tiles * rope_tile_bytes,
            MCS_QR_CS_STAGE_DEPTH,
            [&](uint32_t c, uint32_t dst) {
                const uint32_t page0 = 2 * (u0 + c * rope_rows);
                for (uint32_t t = 0; t < 2 * rope_rows; ++t) {
                    noc_async_read_tile(page0 + t, cos_t, dst + t * rope_tile_bytes);
                    noc_async_read_tile(page0 + t, sin_t, dst + (2 * rope_rows + t) * rope_tile_bytes);
                }
            });
    }
}
