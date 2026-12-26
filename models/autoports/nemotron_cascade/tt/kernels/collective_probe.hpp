// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Shape-exact test producer and sink around the same hooks used by the layer.
#if defined(READER)
#include "collective_reader.hpp"
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    if (core < 84) {
        const InterleavedAddrGen<true> input = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 2048};
        cb_reserve_back(0, 1);
        noc_async_read_page(core, input, get_write_ptr(0));
        noc_async_read_barrier();
        cb_push_back(0, 1);
    }
    collective_residual(core);
}
#elif defined(WRITER)
#include "collective_writer.hpp"
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    collective_write(core);
    if (core < 84) {
#ifdef FP32_OUTPUT
        constexpr uint32_t result = 52, bytes = 4096;
#else
        constexpr uint32_t result = 6, bytes = 2048;
#endif
        const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = bytes};
        cb_wait_front(result, 1);
        noc_async_write_page(core, dst, get_read_ptr(result));
        noc_async_write_barrier();
        cb_pop_front(result, 1);
    }
}
#else
#include "api/compute/compute_kernel_hw_startup.h"
#include "collective_compute.hpp"
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 0, 6);
    if (core < 84) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_init(0);
        copy_tile(0, 0, 0);
        tile_regs_commit();
        cb_reserve_back(6, 1);
        tile_regs_wait();
        pack_tile(0, 6);
        cb_push_back(6, 1);
        tile_regs_release();
        cb_pop_front(0, 1);
    }
    collective_sum(core);
}
#endif
