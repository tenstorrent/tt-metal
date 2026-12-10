// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/select_fast writer (BRISC): the op's generic writer (slab mode only) with
//   SELECT_VARIANT  (sf_common.hpp) the select loop flavour;
//   SLAB_RESIDENT   the slab is a core-local L1 replica of x (rt args 2, 3: base, row stride), no
//                   cb_slab — models the world after the slab-distribution fix;
//   READER_SHARE_64 > 0: the reader (NCRISC) selects [0, split) of each unit into the same staging
//                   page; hand-over through cb_sync (one page per unit, 2 staging pages).
// Raw L1 select by design (bypasses no helper: no kernel_lib helper selects by an index tensor).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "sf_common.hpp"

using namespace g6g;

#ifndef CB_SYNC
#define CB_SYNC 5
#endif

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t res_base = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const uint32_t res_stride = get_arg_val<uint32_t>(3);
    DeviceZoneScopedN("wr_kernel");
    const Geometry g = load_geometry();

    constexpr auto out_args = TensorAccessorArgs<num_ct_args>();
    const auto out_acc = TensorAccessor(out_args, g.out_addr, g.out_acc_page);
    constexpr bool split = READER_SHARE_64 > 0;
    const uint32_t stage0 = page_base(get_write_ptr(cb_out));
    constexpr uint32_t stage_page = ((unit_elems * elem_bytes + 63) / 64) * 64 + 2 * 64;  // = host stage page
    const uint32_t clamp_max = g.D - 1;

    Unit prev{0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF};
    bool have_slab = false;
    uint32_t slab_l1 = 0;
    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit un = decompose(g, u);
        const uint32_t k = u - unit_start;
        const uint32_t stage_l1 = split ? stage0 + (k & 1) * stage_page : stage0;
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
#ifdef SLAB_RESIDENT
        slab_l1 = res_base + un.src * res_stride;
#else
        if (!have_slab || !same_slab(un, prev)) {
            DeviceZoneScopedN("wr_wait_slab");
            if (have_slab) {
                cb_pop_front(cb_slab, 1);
            }
            cb_wait_front(cb_slab, 1);
            slab_l1 = page_base(get_read_ptr(cb_slab));
            have_slab = true;
        }
#endif
        {
            DeviceZoneScopedN("wr_wait_idx");
            cb_wait_front(cb_idx, 1);
            invalidate_l1_cache();
            noc_async_writes_flushed();  // the previous unit's store has left its staging page
            if constexpr (split) {
                if (k > 0) {
                    cb_pop_front(CB_SYNC, 1);  // unit k-1's staging page may be refilled
                }
            }
        }
        const uint32_t idx_page = page_base(get_read_ptr(cb_idx));
        SelCtx c;
        c.stage = stage_l1 + a_out;
        c.idx = idx_page + IDX_DATA + *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_page);
        c.slab = slab_l1;
        c.cm = clamp_max;
        c.n = n;
        c.hu = un.hu;
        c.ku = un.ku;
        {
            DeviceZoneScopedN("wr_select");
            select_range(g, c, split ? split_point(n) : 0, n);
        }
        if constexpr (split) {
            DeviceZoneScopedN("wr_wait_rd_half");
            cb_wait_front(CB_SYNC, 1);  // the reader's half is in the staging page
        }
        asm volatile("" ::: "memory");  // every staging store is issued before the NoC reads it
        noc_async_write(stage_l1 + a_out, dst, n * elem_bytes);
        cb_pop_front(cb_idx, 1);
        prev = un;
    }
#ifndef SLAB_RESIDENT
    if (have_slab) {
        cb_pop_front(cb_slab, 1);
    }
#endif
    {
        DeviceZoneScopedN("wr_write_barrier");
        noc_async_write_barrier();
    }
    if constexpr (split) {
        if (num_units > 0) {
            cb_pop_front(CB_SYNC, 1);
        }
    }
}
