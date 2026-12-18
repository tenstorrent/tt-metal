// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "filter.hpp"
#ifndef COMPILE_FOR_TRISC
#include "api/semaphore.h"
#include "api/dataflow/endpoints.h"
#endif

void kernel_main() {
    using namespace ink::sample;
#ifdef COMPILE_FOR_TRISC
    DataflowBuffer x(0), meta(1), result(16);
    meta.wait_front(1);
    x.wait_front(196);
    result.reserve_back(1);
    auto addr = x.get_tile_address(0);
    auto controls = meta.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    uint32_t row = get_arg_val<uint32_t>(0);
    const auto* m = reinterpret_cast<const Meta*>(controls);
    auto dest = result.get_write_ptr() << 4;
    auto choice = filtered(
        reinterpret_cast<uint32_t*>(addr), m->params[row], m->positions[row], reinterpret_cast<uint64_t*>(dest));
    *reinterpret_cast<Winner*>(dest) = choice;
#endif
    result.push_back(1);
    x.pop_front(196);
    meta.pop_front(1);
#else
    const Noc noc;
    uint32_t row = get_arg_val<uint32_t>(0);
    uint32_t rows = get_arg_val<uint32_t>(1);
    constexpr auto ia = TensorAccessorArgs<0>();
    constexpr auto pa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();
    constexpr auto ya = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(ia, get_arg_val<uint32_t>(2));
    const auto positions = TensorAccessor(pa, get_arg_val<uint32_t>(3));
    const auto ids = TensorAccessor(ya, get_arg_val<uint32_t>(4));
    DataflowBuffer x(0);
#ifdef COMPILE_FOR_BRISC
    DataflowBuffer result(16), mail(2), out(3);
    const uint32_t owner_x = get_arg_val<uint32_t>(5), owner_y = get_arg_val<uint32_t>(6);
    Semaphore<> done(0);
#ifdef RAW
    result.wait_front(1);
#else
    // Match the DRAM alignment of the source on every destination slot.
    x.reserve_back(5);
    for (uint32_t j = 0; j < parts * 4; ++j) {
        noc.async_read(input, x, 64, {.page_id = j, .offset_bytes = row * 128}, {.offset_bytes = j * 64});
    }
    noc.async_read_barrier();
    Winner choice{0, inactive};
    for (uint32_t j = 0; j < parts * 4; ++j) {
        const auto* w = reinterpret_cast<const volatile uint32_t*>(x.get_write_ptr() + j * 64);
        choice.update(w[0], w[1]);
    }
    result.reserve_back(1);
    *reinterpret_cast<Winner*>(result.get_write_ptr()) = choice;
    result.push_back(1);
    result.wait_front(1);
#endif
    mail.reserve_back(1);
    noc.async_write(
        result,
        UnicastEndpoint{},
        32,
        {},
        {.noc_x = owner_x, .noc_y = owner_y, .addr = mail.get_write_ptr() + row * 64});
    noc.async_write_barrier();
    result.pop_front(1);
    done.up(noc, owner_x, owner_y, 1);
    noc.async_atomic_barrier();
    if (row == 0) {
        out.reserve_back(1);
        noc.async_read(ids, out, 128, {.page_id = 0}, {});
        noc.async_read(positions, out, 64, {.page_id = 0}, {.offset_bytes = 128});
        noc.async_read_barrier();
        done.wait(rows);
        done.set(0);
        auto tokens = reinterpret_cast<volatile uint32_t*>(out.get_write_ptr());
        auto pos = reinterpret_cast<volatile int32_t*>(out.get_write_ptr() + 128);
        for (uint32_t j = 0; j < rows; ++j) {
            if (pos[j] >= 0) {
                tokens[j] = reinterpret_cast<volatile uint32_t*>(mail.get_write_ptr() + j * 64)[1];
                pos[j] = pos[j] + 1;
            }
        }
        out.push_back(1);
        out.wait_front(1);
        noc.async_write(out, ids, 128, {}, {.page_id = 0});
        if (get_arg_val<uint32_t>(7)) {
            noc.async_write(out, positions, 64, {.offset_bytes = 128}, {.page_id = 0});
        }
        noc.async_write_barrier();
        out.pop_front(1);
    }
#else
    constexpr auto ca = TensorAccessorArgs<ya.next_compile_time_args_offset()>();
    const auto params = TensorAccessor(ca, get_arg_val<uint32_t>(8));
    metadata(params, positions);
    x.reserve_back(196);
    noc.async_read(input, x, local * 4 * 4, {.page_id = row}, {});
    noc.async_read_barrier();
    x.push_back(196);
#endif
#endif
}
