// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// wq_b stream alone on one Q core and one RISC: k-rows r with r % mod == val (mod 0: idle), starting at row0 and
// wrapping, C columns n0 + j * col_stride per row into land + r * C * tile_bytes. col_stride > 1: one C-tile request
// per row (the columns sit at adjacent slots of one bank). barrier_rows rows per barrier (0: one barrier at the end).
// port != 0: read through that NoC endpoint of the bank instead of the accessor's.
// runs_mode: instead, `runs` contiguous runs of run_tiles bank slots from slot s0 of bank `bank` (reference only).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr uint32_t Nq_t = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t col_stride = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t barrier_rows = get_compile_time_arg_val(5);
    constexpr uint32_t runs_mode = get_compile_time_arg_val(6);
    constexpr uint32_t run_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t banks = get_compile_time_arg_val(8);
    constexpr auto args = TensorAccessorArgs<9>();

    const uint32_t src = get_common_arg_val<uint32_t>(0);
    const uint32_t land = get_common_arg_val<uint32_t>(1);
    const uint32_t a0 = get_arg_val<uint32_t>(0);
    const uint32_t mod = get_arg_val<uint32_t>(1);
    const uint32_t val = get_arg_val<uint32_t>(2);
    const uint32_t row0 = get_arg_val<uint32_t>(3);
    // port: 0 = the accessor's endpoint; else (y << 6 | x) of another endpoint of the same bank (same local address)
    const uint64_t port = get_arg_val<uint32_t>(4);
    if (mod == 0) {
        return;
    }
    const auto acc = TensorAccessor(args, src, tile_bytes);

    if constexpr (runs_mode) {
        const uint32_t bank = a0;
        const uint32_t s0 = val;
        const uint32_t runs = row0;
        for (uint32_t k = 0; k < runs; ++k) {
            noc_async_read(
                acc.get_noc_addr((s0 + k * run_tiles) * banks + bank),
                land + k * run_tiles * tile_bytes,
                run_tiles * tile_bytes);
        }
        noc_async_read_barrier();
        return;
    }

    uint32_t issued = 0;
    for (uint32_t i = 0; i < Kt; ++i) {
        uint32_t r = i + row0;
        if (r >= Kt) {
            r -= Kt;
        }
        if (r % mod != val) {
            continue;
        }
        const uint32_t page = r * Nq_t + a0;
        const uint32_t dst = land + r * C * tile_bytes;
        if constexpr (col_stride == 1) {
            for (uint32_t j = 0; j < C; ++j) {
                noc_async_read_tile(page + j, acc, dst + j * tile_bytes);
            }
        } else {
            uint64_t a = acc.get_noc_addr(page);
            if (port != 0) {
                a = (port << 36) | (a & ((uint64_t(1) << 36) - 1));
            }
            noc_async_read(a, dst, C * tile_bytes);
        }
        if constexpr (barrier_rows != 0) {
            if (++issued == barrier_rows) {
                issued = 0;
                noc_async_read_barrier();
            }
        }
    }
    noc_async_read_barrier();
}
