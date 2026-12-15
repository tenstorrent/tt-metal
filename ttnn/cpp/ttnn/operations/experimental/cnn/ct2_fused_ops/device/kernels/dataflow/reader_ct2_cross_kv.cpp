// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    const uint32_t kv_addr = get_arg_val<uint32_t>(0);
    const uint32_t knw_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_start = get_arg_val<uint32_t>(2);
    const uint32_t unit_count = get_arg_val<uint32_t>(3);
    const uint32_t scaler_bf16_packed = get_arg_val<uint32_t>(4);
    const uint32_t eps_bf16_u32 = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_k_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_v_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_knw_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(4);
    constexpr uint32_t H = get_compile_time_arg_val(5);        // 8
    constexpr uint32_t T_tiles = get_compile_time_arg_val(6);  // 14
    constexpr uint32_t D_tiles = get_compile_time_arg_val(7);  // 4

    constexpr auto kv_args = TensorAccessorArgs<8>();
    constexpr auto knw_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();

    const auto skv = TensorAccessor(kv_args, kv_addr);
    const auto sknw = TensorAccessor(knw_args, knw_addr);
    const Noc noc;

    CircularBuffer cb_k_in(cb_k_in_id);
    CircularBuffer cb_v_in(cb_v_in_id);
    CircularBuffer cb_knw(cb_knw_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);

    // 1. Generate scaler (1/hd) and eps tiles
    cb_scaler.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
        for (uint32_t i = 0; i < 512; i += 8) {
            p[i + 0] = scaler_bf16_packed;
            p[i + 1] = scaler_bf16_packed;
            p[i + 2] = scaler_bf16_packed;
            p[i + 3] = scaler_bf16_packed;
            p[i + 4] = scaler_bf16_packed;
            p[i + 5] = scaler_bf16_packed;
            p[i + 6] = scaler_bf16_packed;
            p[i + 7] = scaler_bf16_packed;
        }
    }
    cb_scaler.push_back(1);

    cb_eps.reserve_back(1);
    {
        const uint16_t eps_val = static_cast<uint16_t>(eps_bf16_u32 >> 16);
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_eps.get_write_ptr());
        for (uint32_t k = 0; k < 4; k += 2) {
            uint32_t idx = k << 8;
            for (uint32_t j = 0; j < 256; j += 16) {
                p[idx + j] = eps_val;
            }
        }
    }
    cb_eps.push_back(1);

    // 2. Load resident k_norm weight (D_tiles = 4 tiles)
    cb_knw.reserve_back(D_tiles);
    for (uint32_t d = 0; d < D_tiles; ++d) {
        noc.async_read(sknw, cb_knw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
    }
    noc.async_read_barrier();
    cb_knw.push_back(D_tiles);

    // 3. Stream units (b, h, tr): kv is [1, 1, B*Tp, 2*H*hd] -> K in [0..H*D-1], V in [H*D..2*H*D-1]
    constexpr uint32_t H_D_tiles = H * D_tiles;
    constexpr uint32_t W_kv = 2 * H_D_tiles;
    constexpr uint32_t units_per_b = H * T_tiles;
    for (uint32_t i = 0; i < unit_count; ++i) {
        const uint32_t u = unit_start + i;
        const uint32_t b = u / units_per_b;
        const uint32_t rem = u % units_per_b;
        const uint32_t h = rem / T_tiles;
        const uint32_t tr = rem % T_tiles;
        const uint32_t row_base = (b * T_tiles + tr) * W_kv + h * D_tiles;

        cb_v_in.reserve_back(D_tiles);
        cb_k_in.reserve_back(D_tiles);
        for (uint32_t d = 0; d < D_tiles; ++d) {
            noc.async_read(skv, cb_v_in, TILE_BYTES, {.page_id = row_base + H_D_tiles + d}, {.offset_bytes = d * TILE_BYTES});
            noc.async_read(skv, cb_k_in, TILE_BYTES, {.page_id = row_base + d}, {.offset_bytes = d * TILE_BYTES});
        }
        noc.async_read_barrier();
        cb_v_in.push_back(D_tiles);
        cb_k_in.push_back(D_tiles);
    }
}
