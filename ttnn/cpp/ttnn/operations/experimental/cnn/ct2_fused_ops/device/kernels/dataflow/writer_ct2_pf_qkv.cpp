// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

// Multi-unit fused decoder prompt-prefill QKV writer (supports B_enc <= 16):
void kernel_main() {
    const uint32_t q_out_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_out_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_out_addr = get_arg_val<uint32_t>(2);
    const uint32_t sk_cache_addr = get_arg_val<uint32_t>(3);
    const uint32_t sv_cache_addr = get_arg_val<uint32_t>(4);
    const uint32_t slots_addr = get_arg_val<uint32_t>(5);
    const uint32_t unit_start = get_arg_val<uint32_t>(6);
    const uint32_t unit_count = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_out_bf16_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_cache_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(2);
    constexpr uint32_t B_enc = get_compile_time_arg_val(3);
    constexpr uint32_t H = get_compile_time_arg_val(4);
    constexpr uint32_t KV = get_compile_time_arg_val(5);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t HAS_CACHE = get_compile_time_arg_val(7);
    constexpr uint32_t cache_T_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t cache_tile_bytes = get_compile_time_arg_val(9);

    constexpr auto q_args = TensorAccessorArgs<10>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto skc_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto svc_args = TensorAccessorArgs<skc_args.next_compile_time_args_offset()>();
    constexpr auto slots_args = TensorAccessorArgs<svc_args.next_compile_time_args_offset()>();

    const auto sq = TensorAccessor(q_args, q_out_addr);
    const auto sk = TensorAccessor(k_args, k_out_addr);
    const auto sv = TensorAccessor(v_args, v_out_addr);
    const auto sskc = TensorAccessor(skc_args, sk_cache_addr);
    const auto ssvc = TensorAccessor(svc_args, sv_cache_addr);
    const auto sslots = TensorAccessor(slots_args, slots_addr);
    const Noc noc;

    CircularBuffer cb_out_bf16(cb_out_bf16_id);
    CircularBuffer cb_out_cache(cb_out_cache_id);

    constexpr uint32_t q_units = B_enc * H;
    constexpr uint32_t kv_units = B_enc * KV;
    int32_t slots_arr[16];
    if constexpr (HAS_CACHE != 0) {
        if (unit_start + unit_count > q_units) {
            CircularBuffer cb_scratch(cb_scratch_id);
            cb_scratch.reserve_back(1);
            noc.async_read(sslots, cb_scratch, B_enc * 4, {.page_id = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr int32_t* sp = reinterpret_cast<volatile tt_l1_ptr int32_t*>(cb_scratch.get_write_ptr());
            for (uint32_t bi = 0; bi < B_enc; ++bi) {
                slots_arr[bi] = sp[bi];
            }
            cb_scratch.push_back(1);
            cb_scratch.wait_front(1);
            cb_scratch.pop_front(1);
        }
    }

    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        uint32_t kind = 0, b = 0, h = 0;
        if (u < q_units) {
            kind = 0;
            b = u / H;
            h = u % H;
        } else if constexpr (KV > 0) {
            if (u < q_units + kv_units) {
                const uint32_t ku = u - q_units;
                kind = 1;
                b = ku / KV;
                h = ku % KV;
            } else {
                const uint32_t vu = u - q_units - kv_units;
                kind = 2;
                b = vu / KV;
                h = vu % KV;
            }
        }

        cb_out_bf16.wait_front(D_tiles);
        if (kind == 0) {
            const uint32_t out_base = (b * H + h) * D_tiles;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_write(cb_out_bf16, sq, TILE_BYTES, {.offset_bytes = d * TILE_BYTES}, {.page_id = out_base + d, .offset_bytes = 0});
            }
        } else if (kind == 1) {
            const uint32_t out_base = (b * KV + h) * D_tiles;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_write(cb_out_bf16, sk, TILE_BYTES, {.offset_bytes = d * TILE_BYTES}, {.page_id = out_base + d, .offset_bytes = 0});
            }
        } else {
            const uint32_t out_base = (b * KV + h) * D_tiles;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_write(cb_out_bf16, sv, TILE_BYTES, {.offset_bytes = d * TILE_BYTES}, {.page_id = out_base + d, .offset_bytes = 0});
            }
        }

        if constexpr (HAS_CACHE != 0) {
            if (kind != 0) {
                cb_out_cache.wait_front(D_tiles);
                const int32_t slot = slots_arr[b];
                if (slot >= 0) {
                    const uint32_t cache_base = (static_cast<uint32_t>(slot) * KV + h) * cache_T_tiles * D_tiles;
                    if (kind == 1) {
                        for (uint32_t d = 0; d < D_tiles; ++d) {
                            noc.async_write(cb_out_cache, sskc, cache_tile_bytes, {.offset_bytes = d * cache_tile_bytes}, {.page_id = cache_base + d, .offset_bytes = 0});
                        }
                    } else {
                        for (uint32_t d = 0; d < D_tiles; ++d) {
                            noc.async_write(cb_out_cache, ssvc, cache_tile_bytes, {.offset_bytes = d * cache_tile_bytes}, {.page_id = cache_base + d, .offset_bytes = 0});
                        }
                    }
                }
                noc.async_writes_flushed();
                cb_out_cache.pop_front(D_tiles);
                cb_out_bf16.pop_front(D_tiles);
                continue;
            }
        }

        noc.async_writes_flushed();
        cb_out_bf16.pop_front(D_tiles);
    }
    noc.async_write_barrier();
}
