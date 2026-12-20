// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter input streams: x [T,1,4,5120] fp32 TILE = 4 copies of the bf16 embedding row of token tok[t], i.e. embedding (row-major) +
// concat x 4 + to_layout(TILE, fp32) of the stock draft entry. Row r < 4 of tile (t, c) = table[tok[t]][32 c .. 32 c + 31] widened to
// fp32 (exact), rows 4..31 = 0 (tilize pad value). Every zero is written as +0.0 (tilize stores zeros as +0.0); FLUSH_DENORM = 1 also
// writes +0.0 for a bf16 denormal. One core per (row t, run of nc column tiles): one read of its 64 nc bytes of the table row, nc tile
// images built in L1, nc tile writes.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t NCT = get_compile_time_arg_val(1);  // column tiles of the row (160)
    constexpr uint32_t IDX_PB = get_compile_time_arg_val(2);  // page bytes / elements per page of the token tensor
    constexpr uint32_t IDX_EPP = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_B = get_compile_time_arg_val(4);  // table page bytes (5120 bf16)
    constexpr uint32_t NCMAX = get_compile_time_arg_val(5);
    constexpr uint32_t FLUSH_DENORM = get_compile_time_arg_val(6);
    constexpr auto idx_args = TensorAccessorArgs<7>();
    constexpr auto tab_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 4096;  // fp32 tile
    // scratch: NCMAX tile images, then the token page (64 B aligned slot), then the row run
    constexpr uint32_t B_IDX = NCMAX * TB, B_ROW = B_IDX + ((IDX_PB + 63) / 64) * 64;

    const uint32_t t = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tab_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);

    Noc noc;
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();
#ifdef S4_ROWS
    // tt/fzd.py (DSV41_FZD_EMB): the "table" is the looked-up rows themselves (row-major [T, 1, 1, 5120], page t = row
    // t)
    noc.async_write_zeros(cb, nc * TB, {.offset_bytes = 0});
    const uint32_t tok = t;
    (void)idx_addr;
#else
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IDX_PB);
    noc.async_read(idx_acc, cb, IDX_PB, {.page_id = t / IDX_EPP, .offset_bytes = 0}, {.offset_bytes = B_IDX});
    noc.async_write_zeros(cb, nc * TB, {.offset_bytes = 0});
    noc.async_read_barrier();
    const uint32_t tok = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_IDX)[t % IDX_EPP];
#endif
    const auto tab_acc = TensorAccessor(tab_args, tab_addr, ROW_B);
    noc.async_read(tab_acc, cb, nc * 64, {.page_id = tok, .offset_bytes = c0 * 64}, {.offset_bytes = B_ROW});
    noc.write_zeros_l1_barrier();
    noc.async_read_barrier();

    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + B_ROW);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t j = 0; j < nc; ++j) {
        // fp32 tile: face f = (row / 16) * 2 + col / 16 at 1024 f bytes, row r % 16 at 64 B, col % 16 at 4 B
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t pair = row[j * 16 + i];  // columns 2 i, 2 i + 1 of the tile
            uint32_t v[2] = {pair << 16, pair & 0xFFFF0000u};
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t mag = v[h] & 0x7FFFFFFFu;
                if (mag == 0 || (FLUSH_DENORM && mag < 0x00800000u)) {
                    v[h] = 0;
                }
            }
            const uint32_t col = 2 * i;
            const uint32_t off = j * 1024 + (col >> 4) * 256 + (col & 15);  // words
            for (uint32_t r = 0; r < 4; ++r) {
                w[off + r * 16] = v[0];
                w[off + r * 16 + 1] = v[1];
            }
        }
    }
    const auto out_acc = TensorAccessor(out_args, out_addr, TB);
    for (uint32_t j = 0; j < nc; ++j) {
        noc.async_write(cb, out_acc, TB, {.offset_bytes = j * TB}, {.page_id = t * NCT + c0 + j, .offset_bytes = 0});
    }
    noc.async_write_barrier();
}
