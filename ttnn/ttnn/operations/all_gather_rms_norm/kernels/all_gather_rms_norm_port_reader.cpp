// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — port reader (RISCV_1 / NoC0), one per (direction, link). Adapted from the fabric_all_gather
// example's port reader: reads the chunks of every slice this port sends into the chunk CB, in batches.
//   entry 0 = this chip's own normalized slice, read from the OUTPUT once the hub says every worker wrote it;
//   entry k > 0 = a relay of the upstream port's entry k - 1, read from the output once the arrival counter covers the
//   chunk (upstream increments once per inc_every chunks and at the end of every entry).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_chunk_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);      // chunks per barrier (half the CB)
    constexpr uint32_t inc_every = get_compile_time_arg_val(5);  // upstream increments my counter once per this many
    constexpr uint32_t sem_own_ready = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t GWt = get_arg_val<uint32_t>(a++);
    const uint32_t Wt = get_arg_val<uint32_t>(a++);
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t num_links = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // my arrival counter (global semaphore)
    const uint32_t full = get_arg_val<uint32_t>(a++);          // chunks of one slice for this port (host-counted)
    uint32_t chunks_left = get_arg_val<uint32_t>(a++);         // chunks over all my entries (host-counted)
    const uint32_t num_entries = get_arg_val<uint32_t>(a++);   // entries follow (slice index); the first is my own
    const uint32_t entries_idx = a;

    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);

    if (num_entries > 0) {
        MaybeDeviceZoneScope("AGR-PR-OWN-WAIT");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_own_ready)), 1);
    }
    MaybeDeviceZoneScope("AGR-PR-READ");
    // A batch ends at the next multiple of `group` chunks in the CB (2 x group chunks: a reservation never wraps) or at
    // the end of an entry (a relay waits for its upstream's slice; an unpushed tail would stall every downstream
    // relay).
    uint32_t batch = 0, need = 0, pos = 0, wptr = 0;
    for (uint32_t k = 0; k < num_entries; ++k) {
        const uint32_t slice = get_arg_val<uint32_t>(entries_idx + k);
        const uint32_t up_base = k > 0 ? (k - 1) * full : 0;
        uint32_t ends = 0;
        for (uint32_t e = 1; e < k; ++e) {
            ends += (e * full) % inc_every != 0;
        }
        for_each_chunk(
            rows, GWt, Wt, slice, num_banks, run_pages, link, num_links, [&](uint32_t page, uint32_t n, uint32_t idx) {
                if (batch == 0) {
                    need = group - pos % group;
                    cb_reserve_back(cb, run_pages * need);
                    wptr = get_write_ptr(cb);
                }
                if (k > 0) {
                    noc_semaphore_wait_min(arrived, (up_base + idx) / inc_every + ends + 1);  // landed in my output
                }
                noc_async_read(out.get_noc_addr(page), wptr + batch * chunk_bytes, n * page_bytes);
                --chunks_left;
                if (++batch == need || chunks_left == 0) {
                    noc_async_read_barrier();
                    cb_push_back(cb, run_pages * batch);
                    pos += batch;
                    batch = 0;
                }
            });
        if (batch > 0) {
            noc_async_read_barrier();
            cb_push_back(cb, run_pages * batch);
            pos += batch;
            batch = 0;
        }
    }
}
