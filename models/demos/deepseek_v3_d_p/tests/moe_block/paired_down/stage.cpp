// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t h = get_named_compile_time_arg_val("h");
    constexpr uint32_t wire = get_named_compile_time_arg_val("wire");
    constexpr auto ha = TensorAccessorArgs<0>();
    constexpr auto wa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto ya = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const uint32_t bytes = get_tile_size(h);
    const auto hi = TensorAccessor(ha, get_arg_val<uint32_t>(0), bytes);
    const auto yo = TensorAccessor(ya, get_arg_val<uint32_t>(2), bytes);
    auto* clocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    auto now = []() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const uint32_t link = get_arg_val<uint32_t>(4);
    const uint32_t forward = get_arg_val<uint32_t>(5);
    const uint32_t side = get_arg_val<uint32_t>(6);
    const uint32_t direct = get_arg_val<uint32_t>(7);
    const uint32_t far = get_arg_val<uint32_t>(8);
    const uint32_t output = get_arg_val<uint32_t>(9);
    const uint32_t base = get_write_ptr(wire);
    const uint32_t gather = get_write_ptr(h);
    auto word = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };
    const uint32_t arrived = get_named_compile_time_arg_val("arrived");
    auto* produced = word(get_semaphore(get_named_compile_time_arg_val("produced")));
    clocks[0] = now();
    for (uint32_t j = 0; j < 10; ++j) {
        const uint32_t row = get_arg_val<uint32_t>(10 + j);
        for (uint32_t i = 0; i < 8; ++i) {
            noc_async_read_page(row * 16 + 8 * link + i, hi, base + (8 * j + i) * bytes);
        }
        noc_async_read_barrier();
        *produced = j + 1;
    }
    clocks[1] = now();
    // Each row's diagonal worker multicasts four input slices, starting with its own.
    auto deliver = [&](uint32_t source, uint32_t rank, uint32_t row) {
        const uint32_t x = get_arg_val<uint32_t>(25 + row);
        const uint32_t y = get_arg_val<uint32_t>(35 + row);
        const uint32_t target = gather + (rank * 16 + link * 8) * bytes;
        noc_async_write(base + source * bytes, get_noc_addr(x, y, target), 8 * bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(arrived + rank - 1)), 1);
    };
    for (uint32_t j = 0; j < 10; ++j) {
        noc_semaphore_wait_min(word(direct), j + 1);
        deliver(80 + j * 8, forward ? 2 : 1, j);
    }
    *word(get_semaphore(get_named_compile_time_arg_val("consumed"))) = 1;
    for (uint32_t j = 0; j < 5; ++j) {
        noc_semaphore_wait_min(word(far), j + 1);
        deliver(160 + j * 8, 3, get_arg_val<uint32_t>(20 + j));
    }
    clocks[2] = now();
    noc_semaphore_inc(get_noc_addr(far), 0U - 5);
    const uint32_t count = forward ? 2 : 3;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t page = (j + (forward ? 0 : 2)) * 192 + (1 - side) * 96 + link * 48;
        for (uint32_t i = 0; i < 48; ++i) {
            if (i % 12 == 0) {
                noc_semaphore_wait_min(word(output), j * 4 + i / 12 + 1);
            }
            noc_async_write_page(page + i, yo, base + (200 + 48 * j + i) * bytes);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(output), 0U - count * 4);
    noc_async_atomic_barrier();
    clocks[3] = now();
}
