// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_gather generic reader (NCRISC), one unit per index CB page:
//   slab mode:   load_slab (only when the unit's slab differs from the previous unit's) + load_index_unit
//   window mode: load_index_unit + issue_windows_unit: one aligned `win`-byte read per element; the
//                element's in-window byte offset replaces the index value in place (u16 slot j,
//                written after idx[j] was read; 2j <= a + j*idx_bytes) for the writer.
// Index page layout: [0, 64) header word 0 = data shift a (ROW_MAJOR same-low-bits read), data at
// 64 + a. Index values never leave the device.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "gen_gather_generic_common.hpp"

using namespace g6g;

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    DeviceZoneScopedN("rd_kernel");
    const Geometry g = load_geometry();

    constexpr auto x_args = TensorAccessorArgs<num_ct_args>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t idx_tile_bytes = 1024 * idx_bytes;
    const auto x_acc = TensorAccessor(x_args, g.x_addr, g.x_acc_page);
    const auto idx_acc = TensorAccessor(idx_args, g.idx_addr, g.idx_acc_page);
    const uint32_t clamp_max = g.D - 1;
    const uint32_t step = src_step(g);

    Unit prev{0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF};
    bool have_slab = false;
    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit un = decompose(g, u);
        [[maybe_unused]] const uint32_t w0 = un.ku * unit_elems;

        // load_slab: x pages base + t*step, t < slab_count (resident for consecutive units).
        [[maybe_unused]] bool new_slab = false;
        if constexpr (slab_mode) {
            if (!have_slab || !same_slab(un, prev)) {
                DeviceZoneScopedN("rd_slab_issue");
                new_slab = true;
                cb_reserve_back(cb_slab, 1);
                const uint32_t slab_l1 = page_base(get_write_ptr(cb_slab));
                if constexpr (tiled) {
                    for (uint32_t t = 0; t < g.slab_count; ++t) {
                        noc_async_read(x_acc.get_noc_addr(un.src + t * step), slab_l1 + t * TILE_BYTES, TILE_BYTES);
                    }
                } else if constexpr (dim_case == DIM_W) {
                    noc_async_read(x_acc.get_noc_addr(un.src), slab_l1, g.W_i * elem_bytes);
                } else {
                    const uint32_t n = rm_chunk_elems(g, un.ku);
                    for (uint32_t t = 0; t < g.slab_count; ++t) {
                        const uint64_t src = x_acc.get_noc_addr(un.src + t * step, w0 * elem_bytes);
                        const uint32_t a = static_cast<uint32_t>(src) & (win - 1);
                        noc_async_read(src - a, slab_l1 + t * g.slab_stride, n * elem_bytes + a);
                    }
                }
                have_slab = true;
            }
        }

        {
            DeviceZoneScopedN("rd_idx_reserve");
            cb_reserve_back(cb_idx, 1);
        }
        const uint32_t idx_page = page_base(get_write_ptr(cb_idx));
        const uint32_t idx_l1 = idx_page + IDX_DATA;
        uint32_t a = 0;
        uint32_t n = unit_elems;
        if constexpr (tiled) {
            noc_async_read(idx_acc.get_noc_addr(un.out_id), idx_l1, idx_tile_bytes);
        } else {
            n = rm_chunk_elems(g, un.ku);
            uint32_t ipage, ioff;
            rm_page<io_rm_split>(un.out_id, w0 * idx_bytes, g.idx_ppr, g.idx_page_bytes, ipage, ioff);
            const uint64_t isrc = idx_acc.get_noc_addr(ipage, ioff);
            a = static_cast<uint32_t>(isrc) & (ALIGN - 1);
            noc_async_read(isrc - a, idx_l1, n * idx_bytes + a);
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_page) = a;
        {
            DeviceZoneScopedN("rd_read_barrier");  // slab (if new) + index land
            noc_async_read_barrier();
        }

        if constexpr (!slab_mode) {
            // issue_windows_unit
            DeviceZoneScopedN("rd_windows");
            cb_reserve_back(cb_win, 1);
            uint32_t win_dst = page_base(get_write_ptr(cb_win));
            volatile tt_l1_ptr uint16_t* offs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1);
            volatile tt_l1_ptr idx_t* idx = reinterpret_cast<volatile tt_l1_ptr idx_t*>(idx_l1 + a);
            if constexpr (tiled) {
                const uint32_t h0 = un.hu * 32;
                const uint32_t c0 = un.ku * 32;
                const uint32_t rows_valid = g.H_o - h0 < 32 ? g.H_o - h0 : 32;
                const uint32_t cols_valid = g.K_o - c0 < 32 ? g.K_o - c0 : 32;
                uint32_t j = 0;
                for (uint32_t f = 0; f < 4; ++f) {
                    const uint32_t row0 = (f >> 1) * 16;
                    const uint32_t col0 = (f & 1) * 16;
                    for (uint32_t rr = 0; rr < 16; ++rr) {
                        const uint32_t row = row0 + rr;
                        for (uint32_t cc = 0; cc < 16; ++cc, ++j, win_dst += win) {
                            const uint32_t col = col0 + cc;
                            const uint32_t i = clamp(idx[j], clamp_max);
                            if (row >= rows_valid || col >= cols_valid) {
                                offs[j] = INVALID_OFF;
                                continue;
                            }
                            uint32_t page, elem;
                            if constexpr (dim_case == DIM_W) {
                                page = un.src + (i >> 5);
                                elem = face_off(row, i & 31);
                            } else if constexpr (dim_case == DIM_H) {
                                page = un.src + (i >> 5) * step;
                                elem = face_off(i & 31, col);
                            } else {
                                page = un.src + i * step;
                                elem = j;
                            }
                            const uint64_t src = x_acc.get_noc_addr(page, elem * elem_bytes);
                            offs[j] = static_cast<uint32_t>(src) & (win - 1);
                            noc_async_read(src & ~static_cast<uint64_t>(win - 1), win_dst, win);
                        }
                    }
                }
            } else {
                for (uint32_t j = 0; j < n; ++j, win_dst += win) {
                    const uint32_t i = clamp(idx[j], clamp_max);
                    uint32_t row, byte;
                    if constexpr (dim_case == DIM_W) {
                        row = un.src;
                        byte = i * elem_bytes;
                    } else {
                        row = un.src + i * step;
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
            cb_push_back(cb_win, 1);
        }
        if constexpr (slab_mode) {
            if (new_slab) {
                cb_push_back(cb_slab, 1);  // landed with the index barrier above
            }
        }
        cb_push_back(cb_idx, 1);
        prev = un;
    }
}
