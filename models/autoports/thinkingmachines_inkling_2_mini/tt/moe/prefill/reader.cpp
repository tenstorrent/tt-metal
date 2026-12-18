// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../../kernels/stream.hpp"
#include "api/semaphore.h"
#include "layout.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto router = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto bias = TensorAccessor(b, get_arg_val<uint32_t>(1));
    const auto pair = TensorAccessor(c, get_arg_val<uint32_t>(2));
    const auto down = TensorAccessor(d, get_arg_val<uint32_t>(3));
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const Noc noc;
    using ink::moe::prefill::group_size;
    for (uint32_t part = 0; part < 32 && worker * 32 + part < rows; part += group_size) {
        DataflowBuffer bias_tile(43);
        for (uint32_t col = 0; col < 4; ++col) {
            bias_tile.reserve_back(1);
            noc.async_read(bias, bias_tile, 4096, {.page_id = col}, {});
            noc.async_read_barrier();
            bias_tile.push_back(1);
            ink::stream<1, 72, 8>(router, col * 72);
        }
    }
#ifdef INK_MOE_OUTER
    DataflowBuffer factors(52);
    factors.reserve_back(1);
    noc.async_read(TensorAccessor(b, get_arg_val<uint32_t>(6)), factors, 1024, {.page_id = 0}, {.offset_bytes = 2048});
    noc.async_read_barrier();
#endif
    Semaphore<>(6).wait_min(2);
    const auto plan = reinterpret_cast<volatile tt_l1_ptr ink::moe::prefill::Plan*>(DataflowBuffer(50).get_read_ptr());
    const uint32_t waves = plan->waves;
#ifdef INK_MOE_OUTER
    auto* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(factors.get_write_ptr());
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t expert = plan->expert[i * 8 + worker / 9];
        pairs[2 * i] = pairs[512 + 2 * expert];
        pairs[2 * i + 1] = pairs[513 + 2 * expert];
    }
    factors.push_back(1);
#endif
    DataflowBuffer weights(48);
    for (uint32_t wave = 0; wave < waves; ++wave) {
        const uint32_t slot = wave * 8 + worker / 9;
        const uint32_t expert = plan->expert[slot];
        ink::stream<1, 144, 8>(pair, (expert * 9 + worker % 9) * 144);
        for (uint32_t col = wave * 8; col < wave * 8 + 8; ++col) {
            const uint32_t start = (plan->expert[col] * 72 + worker) * 9;
            weights.reserve_back(9);
            for (uint32_t j = 0; j < 9; ++j) {
                noc.async_read(down, weights, 2048, {.page_id = start + j}, {.offset_bytes = 2048 * j});
            }
            noc.async_read_barrier();
            weights.push_back(9);
        }
    }
}
