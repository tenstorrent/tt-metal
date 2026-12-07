// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_gather generic writer (BRISC): extract_unit + store_unit. Element j is copied (RISC-V integer
// load/store, bits unchanged) from window j at the reader's in-window offset into the staging page,
// then the unit is stored with one write (whole tile, or one ROW_MAJOR chunk placed at the same low
// address bits as its destination). Padded TILE positions are stored as 0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_gather_generic_common.hpp"

using namespace g6g;

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    const Geometry g = load_geometry();

    constexpr auto out_args = TensorAccessorArgs<num_ct_args>();
    const auto out_acc = TensorAccessor(out_args, g.out_addr, g.out_acc_page);
    // Staging page: writer-private scratch (never pushed or popped), reused once the previous
    // unit's write has left L1.
    const uint32_t stage_l1 = page_base(get_write_ptr(cb_out));

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        uint32_t n = unit_elems;
        uint64_t dst;
        uint32_t a = 0;
        if constexpr (tiled) {
            dst = out_acc.get_noc_addr(u);
        } else {
            const Unit un = decompose(g, u);
            n = rm_chunk_elems(g, un.ku);
            uint32_t page, off;
            rm_page<io_rm_split>(un.row_o, un.ku * unit_elems * elem_bytes, g.out_ppr, g.out_page_bytes, page, off);
            dst = out_acc.get_noc_addr(page, off);
            a = static_cast<uint32_t>(dst) & (ALIGN - 1);
        }
        cb_wait_front(cb_idx, 1);
        cb_wait_front(cb_win, 1);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint16_t* offs =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page_base(get_read_ptr(cb_idx)));
        const uint32_t win_l1 = page_base(get_read_ptr(cb_win));
        noc_async_writes_flushed();  // the previous unit's store has left the staging page
        volatile tt_l1_ptr elem_t* stage = reinterpret_cast<volatile tt_l1_ptr elem_t*>(stage_l1 + a);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t o = offs[j];
            elem_t v = 0;
            if (o != INVALID_OFF) {
                v = *reinterpret_cast<volatile tt_l1_ptr elem_t*>(win_l1 + j * win + o);
            }
            stage[j] = v;
        }
        noc_async_write(stage_l1 + a, dst, n * elem_bytes);
        cb_pop_front(cb_idx, 1);
        cb_pop_front(cb_win, 1);
    }
    noc_async_write_barrier();
}
