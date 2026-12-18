// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "race.hpp"
#include "../kernels/fabric_worker.h"

void kernel_main() {
    using namespace ink::sample;
    const uint32_t i = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t rank = get_arg_val<uint32_t>(9);
    const uint32_t count = (i + 1 == parts) ? 32 : stripe;
    const uint32_t offset = i * stripe;
#ifdef COMPILE_FOR_TRISC
    DataflowBuffer x(0), meta(1), winners(16);
    meta.wait_front(1);
    x.wait_front(12);
    winners.reserve_back(1);
    auto input = x.get_tile_address(0);
    auto controls = meta.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    const auto* logits = reinterpret_cast<const float*>(input);
    const auto* m = reinterpret_cast<const Meta*>(controls);
    auto out = winners.get_write_ptr() << 4;
    for (uint32_t r = 0; r < rows; ++r) {
        auto* slot = reinterpret_cast<Winner*>(out + r * 128);
        *slot = race(logits + r * stripe, rank * local + offset, count, m->params[r], m->positions[r]);
    }
#endif
    winners.push_back(1);
    x.pop_front(12);
    meta.pop_front(1);
#elif defined(COMPILE_FOR_BRISC)
    const Noc noc;
    constexpr auto oa = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(oa, get_arg_val<uint32_t>(5));
#ifdef RAW
    // In a filtered batch this launch gathers one complete vocabulary row.
    constexpr auto xa = TensorAccessorArgs<oa.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    DataflowBuffer tile(16);
    tile.reserve_back(1);
    noc.async_read(logits, tile, count * 4, {.page_id = rows, .offset_bytes = offset * 4}, {});
    noc.async_read_barrier();
    tile.push_back(1);
#endif
    ink::fabric_writer(6);
    DataflowBuffer all(4);
    all.wait_front(4);
    for (uint32_t dest = 0; dest < 4; ++dest) {
#ifdef RAW
        noc.async_write(
            all,
            out,
            count * 4,
            {.offset_bytes = dest * 4096},
            {.page_id = rows, .offset_bytes = (dest * local + offset) * 4});
#else
        noc.async_write(all, out, rows * 128, {.offset_bytes = dest * 4096}, {.page_id = dest * parts + i});
#endif
    }
    noc.async_write_barrier();
    all.pop_front(4);
#else
#ifndef RAW
    const Noc noc;
    constexpr auto xa = TensorAccessorArgs<0>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto pos = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(xa, get_arg_val<uint32_t>(2));
    const auto params = TensorAccessor(pa, get_arg_val<uint32_t>(3));
    const auto positions = TensorAccessor(pos, get_arg_val<uint32_t>(4));
    metadata(params, positions);
    DataflowBuffer x(0);
    x.reserve_back(12);
    for (uint32_t r = 0; r < rows; ++r) {
        noc.async_read(
            logits, x, count * 4, {.page_id = r, .offset_bytes = offset * 4}, {.offset_bytes = r * stripe * 4});
    }
    noc.async_read_barrier();
    x.push_back(12);
#endif
    ink::fabric_reader(6, 0);
#endif
}
