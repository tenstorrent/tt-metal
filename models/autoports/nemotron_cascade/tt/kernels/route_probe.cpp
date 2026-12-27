// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#if defined(ROUTE_READER) || defined(ROUTE_WRITER)
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const auto base = get_arg_val<uint32_t>(0);
#ifdef ROUTE_READER
    const InterleavedAddrGen<true> src = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
    for (uint32_t i = 0; i < 32; i++) {
        cb_reserve_back(0, 1);
        noc_async_read_page(base + i, src, get_write_ptr(0));
        noc_async_read_barrier();
        cb_push_back(0, 1);
    }
#else
    const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 4096};
    for (uint32_t i = 0; i < 32; i++) {
        cb_wait_front(6, 1);
        noc_async_write_page(base + i, dst, get_read_ptr(6));
        noc_async_write_barrier();
        cb_pop_front(6, 1);
    }
#endif
}
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
constexpr int active_iterations = 8;
#include "route_decode.hpp"
void kernel_main() {
    compute_kernel_hw_startup(0, 0, 6);
    for (uint32_t i = 0; i < 32; i++) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_init(0);
        copy_tile(0, 0, 1);
        unpack_gate();
        tile_regs_commit();
        tile_regs_wait();
        cb_pop_front(0, 1);
        cb_reserve_back(6, 1);
        pack_tile(1, 6);
        cb_push_back(6, 1);
        tile_regs_release();
    }
}
#endif
