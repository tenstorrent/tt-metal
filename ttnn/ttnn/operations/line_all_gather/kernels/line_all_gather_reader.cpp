// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// line_all_gather reader (NCRISC, NoC0). Runs on every port core and every copy core.
//
// Entry 0 is this chip's own shard, read from the input. Entries 1.. are the shards this port relays: (part of) the
// upstream port's entries 0.., which the upstream sender wrote into this chip's output; each chunk is read back only
// once the arrival counter says it has landed. Chunks go into the CB in batches (one read barrier per batch).
//
// No compute kernel and no helper: pure page movement (DRAM -> L1 -> fabric / DRAM); the kernel_lib dataflow helpers
// cover tile streams, not fabric relays with arrival counters.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "line_all_gather_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);      // chunks per barrier (half the CB)
    constexpr uint32_t inc_every = get_compile_time_arg_val(5);  // upstream increments my counter every this many
    constexpr auto in_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;

    size_t a = 0;
    const uint32_t in_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t row_pages = get_arg_val<uint32_t>(a++);
    const uint32_t out_row_stride = get_arg_val<uint32_t>(a++);
    const uint32_t first_bank = get_arg_val<uint32_t>(a++);
    const uint32_t bank_stride = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // my arrival counter (relays wait on it)
    const uint32_t full = get_arg_val<uint32_t>(a++);          // chunks of a whole shard for this port
    uint32_t chunks_left = get_arg_val<uint32_t>(a++);         // chunks over all my entries (host-counted)
    const uint32_t num_entries = get_arg_val<uint32_t>(a++);   // entries follow: (slot_base, part); first = my own
    const uint32_t entries_idx = a;
    const auto in = TensorAccessor(in_args, in_addr, page_bytes);
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);

    // A batch ends at the next multiple of `group` chunks in the CB (2 x group chunks: a reservation never wraps) or
    // at the end of an entry (an unpushed tail would keep my sender, and every downstream relay, waiting).
    uint32_t batch = 0, need = 0, pos = 0, wptr = 0;
    auto process_entry = [&](uint32_t k) {
        const uint32_t slot_base = get_arg_val<uint32_t>(entries_idx + 2 * k);
        const uint32_t part = get_arg_val<uint32_t>(entries_idx + 2 * k + 1);
        // relay entry k is upstream entry k - 1; every upstream entry before it is a whole shard. Upstream increments
        // once per inc_every chunks and at the end of every entry, so its chunk up_base + idx is covered by increment
        // (up_base + idx) / inc_every + 1, plus one per earlier entry end that is not a multiple of inc_every.
        const uint32_t up_base = k > 0 ? (k - 1) * full : 0;
        uint32_t ends = 0;
        for (uint32_t e = 1; e < k; ++e) {
            ends += (e * full) % inc_every != 0;
        }
        for_each_chunk<num_banks>(
            rows,
            row_pages,
            out_row_stride,
            first_bank,
            bank_stride,
            run_pages,
            part,
            [&](const auto& chk, uint32_t idx) {
                if (batch == 0) {
                    need = group - pos % group;
                    cb_reserve_back(cb, run_pages * need);
                    wptr = get_write_ptr(cb);
                }
                if (k != 0) {
                    noc_semaphore_wait_min(arrived, (up_base + idx) / inc_every + ends + 1);  // landed in my output
                }
                uint32_t dst = wptr + batch * chunk_bytes;
                for (uint32_t j = 0; j < chk.runs; ++j) {  // the chunk's runs, back to back in one slot
                    const uint64_t src =
                        k == 0 ? in.get_noc_addr(chk.in_page[j]) : out.get_noc_addr(slot_base + chk.out_rel[j]);
                    noc_async_read(src, dst, chk.n[j] * page_bytes);
                    dst += chk.n[j] * page_bytes;
                }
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
    };
    {
        MaybeDeviceZoneScope("LAG-RD-OWN");
        if (num_entries > 0) {
            process_entry(0);
        }
    }
    {
        MaybeDeviceZoneScope("LAG-RD-RELAY");
        for (uint32_t k = 1; k < num_entries; ++k) {
            process_entry(k);
        }
    }
}
