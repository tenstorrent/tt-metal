// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "plan.hpp"

void kernel_main() {
    using namespace banked_projection;
    constexpr Plan plan{get_compile_time_arg_val(0) != 0};
    constexpr auto args = TensorAccessorArgs<1>();
    constexpr uint32_t x_bytes = get_tile_size(input);
    constexpr uint32_t w_bytes = get_tile_size(weight);
    constexpr uint32_t blocks = plan.kt / plan.block;
    constexpr uint32_t x_pages = mt * plan.block, w_pages = plan.block * plan.pitch;
    constexpr uint32_t x_size = x_pages * x_bytes, w_size = w_pages * w_bytes;
    constexpr uint32_t x_tag = 12, w_tag = 1;
    constexpr uint32_t peers = plan.lanes - 1;

    const auto x = TensorAccessor(args, get_common_arg_val<uint32_t>(0), x_bytes);
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t column = get_arg_val<uint32_t>(1);
    const uint32_t width = get_arg_val<uint32_t>(2);
    const uint32_t x0 = get_arg_val<uint32_t>(3);
    const uint32_t y0 = get_arg_val<uint32_t>(4);
    const uint32_t x1 = get_arg_val<uint32_t>(5);
    const uint32_t y1 = get_arg_val<uint32_t>(6);
    const bool sender = column == 0;
    const uint32_t x_start = plan.query ? 0 : bank * mt * plan.kt;
    const uint32_t w_start = get_common_arg_val<uint32_t>(1) + column * plan.kt * w_bytes;
    const uint32_t ready_addr = get_semaphore(ready);
    const uint32_t valid_addr = get_semaphore(valid);
    auto* credits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    auto* received = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    if (sender) {
        noc_semaphore_set(received, 1);
    }

    const uint32_t x_base = get_write_ptr(input), w_base = get_write_ptr(weight);
    auto read_weight = [&](uint32_t b) {
        noc_async_read_set_trid(w_tag + b % plan.inflight);
        const uint32_t src = w_start + b * plan.block * width * w_bytes;
        const uint32_t dst = w_base + (b % plan.depth) * w_size;
        // Shorter lanes read one row at a time into the common CB pitch.
        if (width == plan.pitch) {
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, w_size);
        } else {
            for (uint32_t k = 0; k < plan.block; ++k) {
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, src + k * width * w_bytes),
                    dst + k * plan.pitch * w_bytes,
                    width * w_bytes);
            }
        }
    };
    auto read_input = [&](uint32_t b) {
        if (b >= plan.depth) {
            noc_async_writes_flushed();  // Previous multicast finished reading this slot.
        }
        noc_async_read_set_trid(x_tag + (b & 3));
        uint32_t dst = x_base + (b % plan.depth) * x_size;
        for (uint32_t row = 0; row < mt; ++row) {
            for (uint32_t k = 0; k < plan.block; ++k) {
                noc_async_read(x.get_noc_addr(x_start + row * plan.kt + b * plan.block + k), dst, x_bytes);
                dst += x_bytes;
            }
        }
    };

    cb_reserve_back(weight, plan.inflight * w_pages);
    for (uint32_t b = 0; b < plan.inflight; ++b) {
        read_weight(b);
    }
    bool ahead = false;
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_reserve_back(input, x_pages);
        if (sender) {
            if (!ahead) {
                read_input(b);
            }
            ahead = false;
            auto prefetch = [&] {
                if (!ahead && b + 1 < blocks && cb_pages_reservable_at_back(input, 2 * x_pages)) {
                    read_input(b + 1);
                    ahead = true;
                }
            };
            prefetch();
            noc_async_read_barrier_with_trid(x_tag + (b & 3));
            noc_semaphore_wait(credits, peers);
            noc_semaphore_set(credits, 0);
            const uint32_t addr = x_base + (b % plan.depth) * x_size;
            noc_async_write_multicast(addr, get_noc_multicast_addr(x0, y0, x1, y1, addr), x_size, peers);
            // Same NoC and route: the flag follows the payload.
            noc_semaphore_set_multicast(valid_addr, get_noc_multicast_addr(x0, y0, x1, y1, valid_addr), peers);
            prefetch();
        } else {
            noc_semaphore_set(received, 0);
            noc_semaphore_inc(get_noc_addr(x0, y0, ready_addr), 1);
            noc_semaphore_wait(received, 1);
        }
        noc_async_read_barrier_with_trid(w_tag + b % plan.inflight);
        cb_push_back(input, x_pages);
        cb_push_back(weight, w_pages);
        if (b + plan.inflight < blocks) {
            cb_reserve_back(weight, plan.inflight * w_pages);
            read_weight(b + plan.inflight);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
