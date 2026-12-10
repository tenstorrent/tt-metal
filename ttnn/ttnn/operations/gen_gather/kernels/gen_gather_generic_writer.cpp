// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_gather generic writer (BRISC): select_unit + store_unit. Element j is copied (RISC-V integer
// load/store, bits unchanged) into the staging page — from the resident slab at its index (slab
// mode), or from window j at the reader's in-window offset (window mode) — then the unit is stored
// with one write (whole tile, or one ROW_MAJOR chunk placed at the same low address bits as its
// destination). Padded TILE positions are stored as 0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "gen_gather_generic_common.hpp"

using namespace g6g;

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    DeviceZoneScopedN("wr_kernel");
    const Geometry g = load_geometry();

    constexpr auto out_args = TensorAccessorArgs<num_ct_args>();
    const auto out_acc = TensorAccessor(out_args, g.out_addr, g.out_acc_page);
    // Staging page: writer-private scratch (never pushed or popped), reused once the previous
    // unit's write has left L1.
    const uint32_t stage_l1 = page_base(get_write_ptr(cb_out));
    const uint32_t clamp_max = g.D - 1;

    Unit prev{0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF};
    bool have_slab = false;
    uint32_t slab_l1 = 0;
    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit un = decompose(g, u);
        uint32_t n = unit_elems;
        uint64_t dst;
        uint32_t a_out = 0;
        if constexpr (tiled) {
            dst = out_acc.get_noc_addr(un.out_id);
        } else {
            n = rm_chunk_elems(g, un.ku);
            uint32_t page, off;
            rm_page<io_rm_split>(un.out_id, un.ku * unit_elems * elem_bytes, g.out_ppr, g.out_page_bytes, page, off);
            dst = out_acc.get_noc_addr(page, off);
            a_out = static_cast<uint32_t>(dst) & (ALIGN - 1);
        }
        if constexpr (slab_mode) {
            if (!have_slab || !same_slab(un, prev)) {
                DeviceZoneScopedN("wr_wait_slab");
                if (have_slab) {
                    cb_pop_front(cb_slab, 1);
                }
                cb_wait_front(cb_slab, 1);
                slab_l1 = page_base(get_read_ptr(cb_slab));
                have_slab = true;
            }
        }
        {
            DeviceZoneScopedN("wr_wait_idx");
            cb_wait_front(cb_idx, 1);
            if constexpr (!slab_mode) {
                cb_wait_front(cb_win, 1);
            }
            invalidate_l1_cache();
            noc_async_writes_flushed();  // the previous unit's store has left the staging page
        }
        const uint32_t idx_page = page_base(get_read_ptr(cb_idx));
        volatile tt_l1_ptr elem_t* stage = reinterpret_cast<volatile tt_l1_ptr elem_t*>(stage_l1 + a_out);

        DeviceZoneScopedN("wr_select");  // through the store issue at the end of the unit
        if constexpr (slab_mode) {
            const uint32_t a = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_page);
            const idx_t* idx = reinterpret_cast<const idx_t*>(idx_page + IDX_DATA + a);
            const elem_t* slab = reinterpret_cast<const elem_t*>(slab_l1);
            if constexpr (tiled) {
                const uint32_t rows_valid = g.H_o - un.hu * 32 < 32 ? g.H_o - un.hu * 32 : 32;
                const uint32_t cols_valid = g.K_o - un.ku * 32 < 32 ? g.K_o - un.ku * 32 : 32;
                const bool full = rows_valid == 32 && cols_valid == 32;
                uint32_t j = 0;
                for (uint32_t f = 0; f < 4; ++f) {
                    const uint32_t row0 = (f >> 1) * 16;
                    const uint32_t col0 = (f & 1) * 16;
                    for (uint32_t rr = 0; rr < 16; ++rr) {
                        const uint32_t row = row0 + rr;
                        if (row >= rows_valid) {  // padding row: no lookups
                            for (uint32_t cc = 0; cc < 16; ++cc, ++j) {
                                stage[j] = 0;
                            }
                            continue;
                        }
                        [[maybe_unused]] const uint32_t rbase = face_off(row, 0);
                        for (uint32_t cc = 0; cc < 16; ++cc, ++j) {
                            const uint32_t col = col0 + cc;
                            const uint32_t i = clamp(idx[j], clamp_max);
                            uint32_t off;
                            if constexpr (dim_case == DIM_W) {
                                off = ((i >> 5) << 10) + rbase + ((i & 16) << 4) + (i & 15);
                            } else if constexpr (dim_case == DIM_H) {
                                off = ((i >> 5) << 10) + face_off(i & 31, col);
                            } else {
                                off = (i << 10) + j;
                            }
                            elem_t v = slab[off];
                            if (!full && (row >= rows_valid || col >= cols_valid)) {
                                v = 0;
                            }
                            stage[j] = v;
                        }
                    }
                }
            } else if constexpr (dim_case == DIM_W) {
                for (uint32_t j = 0; j < n; ++j) {
                    stage[j] = slab[clamp(idx[j], clamp_max)];
                }
            } else {
                const uint32_t w0 = un.ku * unit_elems;
                const uint32_t ax = (w0 * elem_bytes) & (win - 1);
                const uint32_t strip = slab_l1 + ax;
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t i = clamp(idx[j], clamp_max);
                    stage[j] = *reinterpret_cast<const elem_t*>(strip + i * g.slab_stride + j * elem_bytes);
                }
            }
        } else {
            volatile tt_l1_ptr uint16_t* offs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_page + IDX_DATA);
            const uint32_t win_l1 = page_base(get_read_ptr(cb_win));
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t o = offs[j];
                elem_t v = 0;
                if (o != INVALID_OFF) {
                    v = *reinterpret_cast<volatile tt_l1_ptr elem_t*>(win_l1 + j * win + o);
                }
                stage[j] = v;
            }
        }
        asm volatile("" ::: "memory");  // every staging store is issued before the NoC reads it
        noc_async_write(stage_l1 + a_out, dst, n * elem_bytes);
        cb_pop_front(cb_idx, 1);
        if constexpr (!slab_mode) {
            cb_pop_front(cb_win, 1);
        }
        prev = un;
    }
    if constexpr (slab_mode) {
        if (have_slab) {
            cb_pop_front(cb_slab, 1);
        }
    }
    {
        DeviceZoneScopedN("wr_write_barrier");
        noc_async_write_barrier();
    }
}
