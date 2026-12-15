// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t k_out_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_out_addr = get_arg_val<uint32_t>(1);
    const uint32_t ck_cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t cv_cache_addr = get_arg_val<uint32_t>(3);
    const uint32_t slots_addr = get_arg_val<uint32_t>(4);
    const uint32_t unit_start = get_arg_val<uint32_t>(5);
    const uint32_t unit_count = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_k_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_v_out_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(2);
    constexpr uint32_t k_tile_bytes = get_compile_time_arg_val(3);  // 576 BFP4, 1088 BFP8, 2048 BF16
    constexpr uint32_t v_tile_bytes = get_compile_time_arg_val(4);  // 576 BFP4, 1088 BFP8, 2048 BF16
    constexpr uint32_t B_enc = get_compile_time_arg_val(5);
    constexpr uint32_t H = get_compile_time_arg_val(6);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t cache_T_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(9);

    constexpr auto ko_args = TensorAccessorArgs<10>();
    constexpr auto vo_args = TensorAccessorArgs<ko_args.next_compile_time_args_offset()>();
    constexpr auto ckc_args = TensorAccessorArgs<vo_args.next_compile_time_args_offset()>();
    constexpr auto cvc_args = TensorAccessorArgs<ckc_args.next_compile_time_args_offset()>();
    constexpr auto slots_args = TensorAccessorArgs<cvc_args.next_compile_time_args_offset()>();

    const auto sko = TensorAccessor(ko_args, k_out_addr);
    const auto svo = TensorAccessor(vo_args, v_out_addr);
    const auto sckc = TensorAccessor(ckc_args, ck_cache_addr);
    const auto scvc = TensorAccessor(cvc_args, cv_cache_addr);
    const auto sslots = TensorAccessor(slots_args, slots_addr);
    const Noc noc;

    CircularBuffer cb_k_out(cb_k_out_id);
    CircularBuffer cb_v_out(cb_v_out_id);
    CircularBuffer cb_scratch(cb_scratch_id);

    noc.async_read(sslots, cb_scratch, B_enc * 4, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr int32_t* sp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_scratch.get_write_ptr());
    int32_t S[16];
    for (uint32_t b = 0; b < B_enc; ++b) {
        S[b] = sp[b];
    }

    constexpr uint32_t units_per_b = H * T_tiles;
    for (uint32_t i = 0; i < unit_count; ++i) {
        const uint32_t u = unit_start + i;
        const uint32_t b = u / units_per_b;
        const uint32_t rem = u % units_per_b;
        const uint32_t h = rem / T_tiles;
        const uint32_t tr = rem % T_tiles;
        const int32_t slot = S[b];
        const uint32_t out_base = u * D_tiles;
        const uint32_t cache_base =
            (slot >= 0) ? (((static_cast<uint32_t>(slot) * H + h) * cache_T_tiles + tr) * D_tiles) : 0;

        // 1. Write V to BOTH v_out AND cross_v_cache (overlapped with Compute running K RMSNorm!)
        cb_v_out.wait_front(D_tiles);
        for (uint32_t d = 0; d < D_tiles; ++d) {
            noc.async_write(cb_v_out, svo, v_tile_bytes, {.offset_bytes = d * v_tile_bytes}, {.page_id = out_base + d, .offset_bytes = 0});
            if (slot >= 0) {
                noc.async_write(cb_v_out, scvc, v_tile_bytes, {.offset_bytes = d * v_tile_bytes}, {.page_id = cache_base + d, .offset_bytes = 0});
            }
        }
        noc.async_writes_flushed();
        cb_v_out.pop_front(D_tiles);

        // 2. Write K to BOTH k_out AND cross_k_cache
        cb_k_out.wait_front(D_tiles);
        for (uint32_t d = 0; d < D_tiles; ++d) {
            noc.async_write(cb_k_out, sko, k_tile_bytes, {.offset_bytes = d * k_tile_bytes}, {.page_id = out_base + d, .offset_bytes = 0});
            if (slot >= 0) {
                noc.async_write(cb_k_out, sckc, k_tile_bytes, {.offset_bytes = d * k_tile_bytes}, {.page_id = cache_base + d, .offset_bytes = 0});
            }
        }
        noc.async_writes_flushed();
        cb_k_out.pop_front(D_tiles);
    }
    noc.async_write_barrier();
}
