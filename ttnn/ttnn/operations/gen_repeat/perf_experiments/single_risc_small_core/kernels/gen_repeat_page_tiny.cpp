// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat page_replicate, TINY fused single-RISC kernel (perf experiment single_risc_small_core).
// For a core with a handful of units: read its x pages, barrier, store every unit from the host-precomputed
// list (slot, out page), write barrier. No CB handoff, no odometer, no division, no common-arg dim loop:
// the smallest code on the critical path. Modes (compile-time arg 6):
//   0 fused: this RISC reads and writes;  1 read-only half (reads, barrier, cb_push_back);
//   2 write-only half (cb_wait_front, then the stores) -- the two-kernel form with the lean writer.
// Raw-API entries (page reads / writes, barriers): no kernel_lib TensorAccessor page-streaming helper.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t x_page_size = get_compile_time_arg_val(1);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t out_page_size = get_compile_time_arg_val(3);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t mode = get_compile_time_arg_val(6);
    constexpr uint32_t region_offset = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t page_first = get_arg_val<uint32_t>(0);
    const uint32_t page_count = get_arg_val<uint32_t>(1);
    const uint32_t unit_count = get_arg_val<uint32_t>(2);
    if (unit_count == 0) {
        return;
    }
    const uint32_t region = get_write_ptr(cb_pages) + region_offset;
    if constexpr (mode != 2) {
        const auto x_accessor = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), x_page_size);
        if constexpr (mode == 1) {
            cb_reserve_back(cb_pages, page_count);
        }
        for (uint32_t k = 0; k < page_count; ++k) {
            noc_async_read(x_accessor.get_noc_addr(page_first + k), region + k * slot_bytes, x_page_bytes);
        }
    }
    if constexpr (mode != 1) {
        const auto out_accessor = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), out_page_size);
        if constexpr (mode == 0) {
            noc_async_read_barrier();
        } else {
            cb_wait_front(cb_pages, page_count);
        }
#ifdef TINY_DEVICE_PAGES
        // Variant: out pages computed on device from the common dim args (as the op's writer does), with
        // a per-unit division (u / R_tot, digits) instead of the host list. RT args: page_first, page_count,
        // unit_count, unit_first.
        const uint32_t unit_first = get_arg_val<uint32_t>(3);
        const uint32_t rep_total = get_common_arg_val<uint32_t>(2);
        constexpr uint32_t num_dims = TINY_DEVICE_PAGES;
        for (uint32_t u = unit_first; u < unit_first + unit_count; ++u) {
            uint32_t i_lin = u / rep_total;
            uint32_t j_lin = u - i_lin * rep_total;
            const uint32_t slot = i_lin - page_first;
            uint32_t page = 0;
            for (int32_t k = num_dims - 1; k >= 0; --k) {
                const uint32_t d = get_common_arg_val<uint32_t>(3 + 4 * k);
                const uint32_t r = get_common_arg_val<uint32_t>(4 + 4 * k);
                const uint32_t iq = i_lin / d;
                const uint32_t jq = j_lin / r;
                page += (i_lin - iq * d) * get_common_arg_val<uint32_t>(5 + 4 * k) +
                        (j_lin - jq * r) * get_common_arg_val<uint32_t>(6 + 4 * k);
                i_lin = iq;
                j_lin = jq;
            }
            noc_async_write(region + slot * slot_bytes, out_accessor.get_noc_addr(page), out_page_bytes);
        }
#else
        for (uint32_t u = 0; u < unit_count; ++u) {
            const uint32_t slot = get_arg_val<uint32_t>(3 + 2 * u);
            const uint32_t page = get_arg_val<uint32_t>(4 + 2 * u);
            noc_async_write(region + slot * slot_bytes, out_accessor.get_noc_addr(page), out_page_bytes);
        }
#endif
        noc_async_write_barrier();
    } else {
        noc_async_read_barrier();
        cb_push_back(cb_pages, page_count);
    }
}
