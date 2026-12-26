// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — port reader (RISCV_1 / NoC0), one per (direction, link). Adapted from the fabric_all_gather
// example's port reader: reads this port's chunks of the chip's OWN input slice into the chunk CB, in batches of
// `group` chunks (the CB holds 2 x group, so a reservation never wraps). No relays: the fabric multicast copies each
// packet into every chip of the direction.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_chunk_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);
    constexpr auto in_args = TensorAccessorArgs<5>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;

    size_t a = 0;
    const uint32_t in_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t GWt = get_arg_val<uint32_t>(a++);
    const uint32_t Wt = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t num_links = get_arg_val<uint32_t>(a++);
    uint32_t chunks_left = get_arg_val<uint32_t>(a++);  // host-counted
    const uint32_t rows_per_inc = get_arg_val<uint32_t>(a++);

    const auto in = TensorAccessor(in_args, in_addr, page_bytes);
    MaybeDeviceZoneScope("AGR-PR-READ");
    uint32_t batch = 0, need = 0, pos = 0, wptr = 0;
#ifdef AGR_PACK
    for_each_own_packet(
        rows,
        GWt,
        Wt,
        p,
        num_banks,
        run_pages,
        link,
        num_links,
        rows_per_inc,
        [&](const uint32_t* in_pg, const uint32_t*, const uint32_t* ns, uint32_t k, uint32_t, uint32_t) {
            if (batch == 0) {
                need = group - pos % group;
                if (need > chunks_left) {
                    need = chunks_left;
                }
                cb_reserve_back(cb, run_pages * need);
                wptr = get_write_ptr(cb);
            }
#ifndef AGR_ABL_XPORT
            uint32_t dst = wptr + batch * chunk_bytes;
            for (uint32_t i = 0; i < k; ++i) {
                noc_async_read(in.get_noc_addr(in_pg[i]), dst, ns[i] * page_bytes);
                dst += ns[i] * page_bytes;
            }
#endif
            --chunks_left;
            if (++batch == need) {
                noc_async_read_barrier();
                cb_push_back(cb, run_pages * batch);
                pos += batch;
                batch = 0;
            }
        });
#else
    for_each_own_chunk(
        rows,
        GWt,
        Wt,
        p,
        num_banks,
        run_pages,
        link,
        num_links,
        rows_per_inc,
        [&](uint32_t, uint32_t in_page, uint32_t, uint32_t n, bool) {
            if (batch == 0) {
                need = group - pos % group;
                if (need > chunks_left) {
                    need = chunks_left;
                }
                cb_reserve_back(cb, run_pages * need);
                wptr = get_write_ptr(cb);
            }
#ifndef AGR_ABL_XPORT
            noc_async_read(in.get_noc_addr(in_page), wptr + batch * chunk_bytes, n * page_bytes);
#endif
            --chunks_left;
            if (++batch == need) {
                noc_async_read_barrier();
                cb_push_back(cb, run_pages * batch);
                pos += batch;
                batch = 0;
            }
        });
#endif
}
