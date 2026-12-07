// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_gather generic reader (NCRISC): load_index_unit + issue_windows_unit, one unit per CB page.
// For each output element it reads the index on device, computes the x page/offset of the selected
// element and issues one aligned `win`-byte window read; the element's in-window byte offset replaces
// the index value in place (u16 slot j, written after idx[j] was read; j*2 <= j*idx_bytes) for the
// writer. Index values never leave the device.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_gather_generic_common.hpp"

using namespace g6g;

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    const Geometry g = load_geometry();

    constexpr auto x_args = TensorAccessorArgs<num_ct_args>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t idx_tile_bytes = 1024 * idx_bytes;
    const auto x_acc = TensorAccessor(x_args, g.x_addr, g.x_acc_page);
    const auto idx_acc = TensorAccessor(idx_args, g.idx_addr, g.idx_acc_page);
    const uint32_t clamp_max = g.D - 1;

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit un = decompose(g, u);
        cb_reserve_back(cb_idx, 1);
        cb_reserve_back(cb_win, 1);
        const uint32_t idx_l1 = page_base(get_write_ptr(cb_idx));
        uint32_t win_dst = page_base(get_write_ptr(cb_win));
        volatile tt_l1_ptr uint16_t* offs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);

        if constexpr (tiled) {
            // load_index_unit: the index tile with the output's page id.
            noc_async_read(idx_acc.get_noc_addr(u), idx_l1, idx_tile_bytes);
            noc_async_read_barrier();
            volatile tt_l1_ptr idx_t* idx = reinterpret_cast<volatile tt_l1_ptr idx_t*>(idx_l1);
            const uint32_t h0 = un.hu * 32;
            const uint32_t w0 = un.ku * 32;
            const uint32_t rows_valid = g.H_o - h0 < 32 ? g.H_o - h0 : 32;
            const uint32_t cols_valid = g.K_o - w0 < 32 ? g.K_o - w0 : 32;
            uint32_t base, mul;
            if constexpr (dim_case == DIM_W) {
                base = (un.b_in * g.Hu_i + un.hu) * g.Wt_i;
                mul = 1;
            } else if constexpr (dim_case == DIM_H) {
                base = un.b_in * g.Hu_i * g.Wt_i + un.ku;
                mul = g.Wt_i;
            } else {
                base = (un.b_in * g.Hu_i + un.hu) * g.Wt_i + un.ku;
                mul = g.mul_b;
            }
            // issue_windows_unit, storage (face) order.
            uint32_t j = 0;
            for (uint32_t f = 0; f < 4; ++f) {
                const uint32_t row0 = (f >> 1) * 16;
                const uint32_t col0 = (f & 1) * 16;
                for (uint32_t rr = 0; rr < 16; ++rr) {
                    const uint32_t row = row0 + rr;
                    for (uint32_t cc = 0; cc < 16; ++cc, ++j, win_dst += win) {
                        const uint32_t col = col0 + cc;
                        uint32_t i = idx[j];
                        if (row >= rows_valid || col >= cols_valid) {
                            offs[j] = INVALID_OFF;
                            continue;
                        }
                        i = i < clamp_max ? i : clamp_max;
                        uint32_t page, elem;
                        if constexpr (dim_case == DIM_W) {
                            page = base + (i >> 5);
                            elem = face_off(row, i & 31);
                        } else if constexpr (dim_case == DIM_H) {
                            page = base + (i >> 5) * mul;
                            elem = face_off(i & 31, col);
                        } else {
                            page = base + i * mul;
                            elem = j;
                        }
                        const uint64_t src = x_acc.get_noc_addr(page, elem * elem_bytes);
                        offs[j] = static_cast<uint32_t>(src) & (win - 1);
                        noc_async_read(src & ~static_cast<uint64_t>(win - 1), win_dst, win);
                    }
                }
            }
        } else {
            // ROW_MAJOR chunk: n elements of output row row_o from column w0.
            const uint32_t n = rm_chunk_elems(g, un.ku);
            const uint32_t w0 = un.ku * unit_elems;
            uint32_t ipage, ioff;
            rm_page<io_rm_split>(un.row_o, w0 * idx_bytes, g.idx_ppr, g.idx_page_bytes, ipage, ioff);
            const uint64_t isrc = idx_acc.get_noc_addr(ipage, ioff);
            const uint32_t a = static_cast<uint32_t>(isrc) & (ALIGN - 1);
            noc_async_read(isrc - a, idx_l1, n * idx_bytes + a);
            noc_async_read_barrier();
            volatile tt_l1_ptr idx_t* idx = reinterpret_cast<volatile tt_l1_ptr idx_t*>(idx_l1 + a);
            uint32_t base, mul;
            if constexpr (dim_case == DIM_W) {
                base = un.b_in * g.Hu_i + un.hu;
                mul = 0;
            } else if constexpr (dim_case == DIM_H) {
                base = un.b_in * g.Hu_i;
                mul = 1;
            } else {
                base = un.b_in * g.Hu_i + un.hu;
                mul = g.mul_b;
            }
            for (uint32_t j = 0; j < n; ++j, win_dst += win) {
                uint32_t i = idx[j];
                i = i < clamp_max ? i : clamp_max;
                uint32_t row, byte;
                if constexpr (dim_case == DIM_W) {
                    row = base;
                    byte = i * elem_bytes;
                } else {
                    row = base + i * mul;
                    byte = (w0 + j) * elem_bytes;
                }
                uint32_t page, off;
                rm_page<x_rm_split>(row, byte, g.x_ppr, g.x_page_bytes, page, off);
                const uint64_t src = x_acc.get_noc_addr(page, off);
                offs[j] = static_cast<uint32_t>(src) & (win - 1);
                noc_async_read(src & ~static_cast<uint64_t>(win - 1), win_dst, win);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_idx, 1);
        cb_push_back(cb_win, 1);
    }
}
