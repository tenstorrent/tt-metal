// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/select_fast reader (NCRISC): the op's generic reader (slab mode only) with
//   SLAB_RESIDENT   no slab load (the slab is a core-local L1 replica of x: rt args 2, 3);
//   READER_SHARE_64 > 0: the reader also selects [0, split) of each unit into the writer's staging
//                   page (staging page k & 1), deferred by one unit so the select overlaps the next
//                   unit's index read; hand-over cb_sync (reserve = staging page free, push = done).
// Raw L1 select by design (no kernel_lib helper selects by an index tensor).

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
    DeviceZoneScopedN("rd_kernel");
    const Geometry g = load_geometry();

    constexpr auto x_args = TensorAccessorArgs<num_ct_args>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr uint32_t idx_tile_bytes = 1024 * idx_bytes;
    const auto x_acc = TensorAccessor(x_args, g.x_addr, g.x_acc_page);
    const auto idx_acc = TensorAccessor(idx_args, g.idx_addr, g.idx_acc_page);
    [[maybe_unused]] const auto out_acc = TensorAccessor(out_args, g.out_addr, g.out_acc_page);
    const uint32_t step = src_step(g);
    constexpr bool split = READER_SHARE_64 > 0;
    [[maybe_unused]] const uint32_t stage0 = page_base(get_write_ptr(cb_out));
    constexpr uint32_t stage_page = ((unit_elems * elem_bytes + 63) / 64) * 64 + 2 * 64;

    // Deferred reader select of the previous unit.
    bool pending = false;
    SelCtx pc{};
    [[maybe_unused]] uint32_t slab_cur = res_base;
    auto flush_select = [&]() {
        if constexpr (split) {
            if (pending) {
                cb_reserve_back(CB_SYNC, 1);
                invalidate_l1_cache();  // index words landed by NoC after the last cached read
                {
                    DeviceZoneScopedN("rd_select");
                    select_range(g, pc, 0, split_point(pc.n));
                }
                asm volatile("fence" ::: "memory");  // staging stores in L1 before the writer is told
                cb_push_back(CB_SYNC, 1);
                pending = false;
            }
        }
    };

    Unit prev{0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF};
    bool have_slab = false;
    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const Unit un = decompose(g, u);
        const uint32_t k = u - unit_start;
        [[maybe_unused]] const uint32_t w0 = un.ku * unit_elems;

        bool new_slab = false;
#ifdef SLAB_RESIDENT
        slab_cur = res_base + un.src * res_stride;
#else
        if (!have_slab || !same_slab(un, prev)) {
            DeviceZoneScopedN("rd_slab_issue");
            flush_select();  // the previous unit's half needs the old slab, and frees cb_slab for reserve
            new_slab = true;
            cb_reserve_back(cb_slab, 1);
            const uint32_t slab_l1 = page_base(get_write_ptr(cb_slab));
            slab_cur = slab_l1;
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
#endif

        {
            DeviceZoneScopedN("rd_idx_reserve");
            cb_reserve_back(cb_idx, 1);
        }
        const uint32_t idx_page = page_base(get_write_ptr(cb_idx));
        const uint32_t idx_l1 = idx_page + IDX_DATA;
        uint32_t a = 0;
        uint32_t n = unit_elems;
        uint32_t a_out = 0;
        if constexpr (tiled) {
            noc_async_read(idx_acc.get_noc_addr(un.out_id), idx_l1, idx_tile_bytes);
        } else {
            n = rm_chunk_elems(g, un.ku);
            uint32_t ipage, ioff;
            rm_page<io_rm_split>(un.out_id, w0 * idx_bytes, g.idx_ppr, g.idx_page_bytes, ipage, ioff);
            const uint64_t isrc = idx_acc.get_noc_addr(ipage, ioff);
            a = static_cast<uint32_t>(isrc) & (ALIGN - 1);
            noc_async_read(isrc - a, idx_l1, n * idx_bytes + a);
            if constexpr (split) {
                uint32_t page, off;
                rm_page<io_rm_split>(un.out_id, w0 * elem_bytes, g.out_ppr, g.out_page_bytes, page, off);
                a_out = static_cast<uint32_t>(out_acc.get_noc_addr(page, off)) & (ALIGN - 1);
            }
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_page) = a;
        flush_select();  // previous unit's half overlaps this unit's reads
        {
            DeviceZoneScopedN("rd_read_barrier");
            noc_async_read_barrier();
        }
#ifndef SLAB_RESIDENT
        if (new_slab) {
            cb_push_back(cb_slab, 1);
        }
#endif
        cb_push_back(cb_idx, 1);
        if constexpr (split) {
            pc.stage = stage0 + (k & 1) * stage_page + a_out;
            pc.idx = idx_l1 + a;  // stays valid: the writer pops cb_idx only after our cb_sync push
            pc.slab = slab_cur;
            pc.cm = g.D - 1;
            pc.n = n;
            pc.hu = un.hu;
            pc.ku = un.ku;
            pending = true;
        }
        prev = un;
    }
    flush_select();
}
