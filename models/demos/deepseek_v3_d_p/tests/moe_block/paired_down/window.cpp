// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t w = get_named_compile_time_arg_val("w");
    constexpr uint32_t n = get_named_compile_time_arg_val("columns");
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    const uint32_t turn = get_semaphore(get_named_compile_time_arg_val("turn"));
    const uint32_t ready = get_semaphore(get_named_compile_time_arg_val("col_done"));
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
    constexpr auto ha = TensorAccessorArgs<0>();
    constexpr auto wa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    const auto wi = TensorAccessor(wa, get_arg_val<uint32_t>(1), get_tile_size(w));
    auto* clocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    auto now = []() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const uint32_t rank = get_arg_val<uint32_t>(11);
    const uint32_t x = get_arg_val<uint32_t>(12);
    const uint32_t ymin = get_arg_val<uint32_t>(13);
    const uint32_t ymax = get_arg_val<uint32_t>(14);
    const uint32_t next_y = get_arg_val<uint32_t>(15);
    clocks[4] = now();
    constexpr uint32_t blocks = 8, tiles = n * 8;
    const uint32_t first_page = get_arg_val<uint32_t>(16);
    static_assert(NUM_DRAM_BANKS == 8);
    const uint32_t bytes = tiles * get_tile_size(w);
    const uint32_t addr = get_write_ptr(w) + rank * bytes;
    constexpr uint32_t ahead = get_named_compile_time_arg_val("ahead");
    auto read = [&]() { noc_async_read(wi.get_noc_addr(first_page), addr, bytes); };
    if (rank < ahead) {
        read();
    }
    for (uint32_t i = 0; i < blocks; i++) {
        cb_reserve_back(w, tiles);
        if (i == rank) {
            noc_async_read_barrier();
            clocks[5] = now();
            if (i) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(turn), 1);
            }
            noc_async_write_multicast(addr, get_noc_multicast_addr(x, ymax, x, ymin, addr), bytes, rows - 1);
            noc_async_write_barrier();
            *flag = i + 1;
            noc_semaphore_set_multicast(ready, get_noc_multicast_addr(x, ymax, x, ymin, ready), rows - 1);
            noc_async_write_barrier();
            if (i + 1 < blocks) {
                noc_semaphore_inc(get_noc_addr(x, next_y, turn), 1);
            }
        } else {
            noc_semaphore_wait_min(flag, i + 1);
        }
        if (rank < blocks && rank == i + ahead) {
            read();
        }
        cb_push_back(w, tiles);
        if (i == 0) {
            clocks[7] = now();
        }
    }
    clocks[6] = now();
    noc_async_atomic_barrier();
}
