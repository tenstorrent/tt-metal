// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Row-owning matmul (-PPLX matmul role), output writer (RISCV_1, NOC_1): for each weight panel and each owned
// row, pwo output tiles (pwo = pw, or pw / 2 with the SwiGLU epilogue) at columns p * pwo ...
// Then the partial rows: in every panel, extra row j covers output columns [c0_j, c1_j) of the panel.
// DUAL: panels p >= P1 go to y2 (Nto2 tiles wide) at column (p - P1) * pwo; P1 = n_panels and y2 = y otherwise.
// CTAs: Nto (output width in tiles), pwo, n_panels, WB, P1, Nto2, TensorAccessorArgs(y), (y2). RTA [10]: y2_addr
// RTAs: y_addr, row0, nrows, n_ex, ex_row0, c0_0, c1_0, ex_row1, c0_1, c1_1
// NORM (, add+RMSNorm prologue; CTAs 6..8 = NORM, Kt, rblk; accessors y, y2, h, d, g, yres; RTA [14] yres address):
// before the outputs, the sums y (c_17, chunks of rblk tiles) of every owned row are written to yres (= h for the
// in-place residual update: every core reads its own rows (reader) before the compute produces their sums).
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t n_ex = get_arg_val<uint32_t>(3);
    const uint32_t ex_row[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(7)};
    const uint32_t ex_c0[2] = {get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(8)};
    const uint32_t ex_c1[2] = {get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(9)};
    constexpr uint32_t Nto = get_compile_time_arg_val(0);
    constexpr uint32_t pwo = get_compile_time_arg_val(1);
    constexpr uint32_t n_panels = get_compile_time_arg_val(2);
    constexpr bool WB = get_compile_time_arg_val(3) != 0;  // full rows: one wait / pwo writes / one flush per row
    constexpr uint32_t P1 = get_compile_time_arg_val(4);
    constexpr uint32_t Nto2 = get_compile_time_arg_val(5);
    constexpr bool NORM = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t Kt = get_compile_time_arg_val(7);
    constexpr uint32_t rblk = get_compile_time_arg_val(8);
    constexpr auto y_args = TensorAccessorArgs<9>();
    constexpr auto y2_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<y2_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto n_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    Noc noc;
    CircularBuffer cb_y(tt::CBIndex::c_16);
    const uint32_t yb = get_tile_size(tt::CBIndex::c_16);
    const auto ya = TensorAccessor(y_args, y_addr);
    const auto ya2 = TensorAccessor(y2_args, get_arg_val<uint32_t>(10));
    auto put = [&](uint32_t grow, uint32_t p, uint32_t c, uint32_t off) {
        if (p < P1) {
            noc.async_write(cb_y, ya, yb, {.offset_bytes = off}, {.page_id = grow * Nto + p * pwo + c});
        } else {
            noc.async_write(cb_y, ya2, yb, {.offset_bytes = off}, {.page_id = grow * Nto2 + (p - P1) * pwo + c});
        }
    };
    auto write_row = [&](uint32_t grow, uint32_t p, uint32_t c0, uint32_t c1) {
        // one tile at a time (the compute pushes single tiles; see compute.cpp)
        for (uint32_t c = c0; c < c1; ++c) {
            cb_y.wait_front(1);
            put(grow, p, c, 0);
            noc.async_writes_flushed();
            cb_y.pop_front(1);
        }
    };
    if constexpr (NORM) {
        // the reader streams h + d in (c_2 / c_3); here: the sums y (c_17) -> yres, chunk by chunk
        CircularBuffer cb_yo(tt::CBIndex::c_17);
        const uint32_t ob = get_tile_size(tt::CBIndex::c_17);
        const auto ra = TensorAccessor(r_args, get_arg_val<uint32_t>(14));
        constexpr uint32_t CPR = Kt / rblk;  // chunks per row
        // NORM CTA bit2 (NOUT): after each row's sums, that row of the normed x (resident x CB c_0, never popped: read
        // in place) is written to n_out (RTA [15]) for other consumers of the normed input (GDN gates)
        constexpr bool NOUT = (get_compile_time_arg_val(6) & 4) != 0;
        CircularBuffer cb_xr(tt::CBIndex::c_0);
        const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
        const auto na = TensorAccessor(n_args, NOUT ? get_arg_val<uint32_t>(15) : 0);
        for (uint32_t r = 0; r < nrows; ++r) {
            for (uint32_t c = 0; c < CPR; ++c) {
                const uint32_t page = (row0 + r) * Kt + c * rblk;
                cb_yo.wait_front(rblk);
                for (uint32_t d = 0; d < ((get_compile_time_arg_val(6) & 2) ? 0 : rblk); ++d) {  // bit1: skip (probe)
                    noc.async_write(cb_yo, ra, ob, {.offset_bytes = d * ob}, {.page_id = page + d});
                }
                noc.async_writes_flushed();
                cb_yo.pop_front(rblk);
            }
            if constexpr (NOUT) {
                cb_xr.wait_front((r + 1) * Kt);
                for (uint32_t j = 0; j < Kt; ++j) {
                    noc.async_write(cb_xr, na, xb, {.offset_bytes = (r * Kt + j) * xb}, {.page_id = (row0 + r) * Kt + j});
                }
            }
        }
        noc.async_write_barrier();
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        for (uint32_t r = 0; r < nrows; ++r) {
            if constexpr (WB) {
                // the out CB holds a multiple of pwo tiles and full rows pop pwo, so a row never straddles its end
                cb_y.wait_front(pwo);
                for (uint32_t c = 0; c < pwo; ++c) {
                    put(row0 + r, p, c, c * yb);
                }
                noc.async_writes_flushed();
                cb_y.pop_front(pwo);
            } else {
                write_row(row0 + r, p, 0, pwo);
            }
        }
        for (uint32_t j = 0; j < n_ex; ++j) {
            write_row(ex_row[j], p, ex_c0[j], ex_c1[j]);
        }
    }
    noc.async_write_barrier();
}
