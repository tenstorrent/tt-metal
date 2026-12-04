// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a67: x [rows, DT * 32] bf16 TILE (this device's MoE rows) -> the same rows row-major, 4 rows per 2 KB page, written
// into a TILE tensor's 2 KB pages (page t * 8 + p of tile-row t: rows 4p .. 4p + 3 of it). A tile all-gather of that
// tensor along its rows then moves whole pages in device order: the gathered pages are the gathered rows row-major
// (4 per page), read by the expert kernel's reader with EX_XPACK 4. Per tile-row: its DT tiles read into L1 (double
// buffered), the face rows copied by the RISC into 8 row-major pages, written out. Pure data movement (exact).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 2048;
    constexpr uint32_t IN_BYTES = DT * TB;  // one tile-row of input tiles
    constexpr uint32_t ROW_WORDS = DT * 16;  // one row, uint32 words

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    if (core_i >= MHC_NCORES) {
        return;
    }
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t ccount = BASE + (core_i < REM ? 1 : 0);
    const uint32_t cstart = core_i * BASE + (core_i < REM ? core_i : REM);
    // two RISCs per core (A67_RISC 0: reader config, 1: writer config): the first / second half of the core's
    // tile-rows each, each its own half of the CB
    const uint32_t half0 = (ccount + 1) / 2;
    const uint32_t count = A67_RISC == 0 ? half0 : ccount - half0;
    const uint32_t start = cstart + (A67_RISC == 0 ? 0 : half0);

    const auto x_acc = TensorAccessor(x_args, x_addr, TB);
    const auto out_acc = TensorAccessor(out_args, out_addr, TB);
    Noc noc;
    CircularBuffer cb(cb_buf);
    const uint32_t in_l1 = cb.get_write_ptr() + A67_RISC * 3 * IN_BYTES;  // 2 x IN_BYTES
    const uint32_t rm_l1 = in_l1 + 2 * IN_BYTES;     // IN_BYTES: 8 row-major pages

    const auto issue = [&](uint32_t t, uint32_t b) {
        for (uint32_t c = 0; c < DT; ++c) {
            noc.async_read(x_acc, CoreLocalMem<uint32_t>(in_l1 + b * IN_BYTES + c * TB), TB, {.page_id = t * DT + c}, {});
        }
    };
    if (count > 0) {
        issue(start, 0);
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t t = start + k, b = k & 1;
        noc.async_read_barrier();
        noc.async_write_barrier();  // the previous tile-row's pages left rm_l1
        invalidate_l1_cache();
        asm volatile("fence" ::: "memory");
        if (k + 1 < count) {
            issue(t + 1, b ^ 1);
        }
        const uint32_t* src = reinterpret_cast<const uint32_t*>(in_l1 + b * IN_BYTES);
        uint32_t* dst = reinterpret_cast<uint32_t*>(rm_l1);
        for (uint32_t r = 0; r < 32; ++r) {
            // tile face layout: row r, column half h of a tile at face (r / 16) * 2 + h, face row r % 16 (8 words)
            const uint32_t fo = (r >> 4) * 256 + (r & 15) * 8;
            uint32_t* d = dst + r * ROW_WORDS;
            for (uint32_t c = 0; c < DT; ++c) {
                const uint32_t* s = src + c * 512 + fo;
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    d[c * 16 + w] = s[w];
                    d[c * 16 + 8 + w] = s[128 + w];
                }
            }
        }
        EX_STORE_FENCE();
        for (uint32_t p = 0; p < 8; ++p) {
            noc.async_write(CoreLocalMem<uint32_t>(rm_l1 + p * 4 * ROW_WORDS * 4), out_acc, TB, {}, {.page_id = t * 8 + p});
        }
    }
    noc.async_write_barrier();
}
