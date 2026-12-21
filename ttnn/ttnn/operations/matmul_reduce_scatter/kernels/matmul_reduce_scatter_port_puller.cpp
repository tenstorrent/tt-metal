// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port puller (NCRISC, NoC0) on a port core (one per link and direction).
// Perf 1 (fabric_packets): items are packed BACK TO BACK into cb_stage, a byte ring of ring_tiles bf16 pages (a multiple of the packet), so
// the sender can cut the port's stream into full fabric packets across item boundaries. An item that reaches the
// ring end is read in two parts (end of ring, then its start); pushes are split at the ring end so the CB pointer
// only ever wraps exactly at its limit.
// Perf 2 (row_handoff): one entry per tile-row (the writer hands each row off as it lands); entries packed one word
// each (src_x | src_y << 8 | tiles << 16).
// Every flag wait is bounded: a missing flag leaves wrong data in the output, not a hang.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
// Stage zones (permanent): compiled in when the host sets MRS_ZONES=1 (per-stage breakdown runs). Off by default:
// at this granularity (per K-block, per item) they overflow the device profiler's per-RISC buffer under the
// perf_measure protocol (600 calls per read), which then drops programs.
#if defined(MRS_ZONES)
#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#ifndef MaybeDeviceZoneScope
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#else
#define MaybeDeviceZoneScope(name)
#endif

// ~1 s of polling: far above any legitimate wait. Sticky: after one timed-out wait (a protocol fault) every later
// wait of this kernel gives up after a few polls, so a fault costs one timeout, not one per wait.
static uint32_t MRS_WAIT_LIMIT = 1u << 26;
FORCE_INLINE void rh_timed_out() { MRS_WAIT_LIMIT = 64; }

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t ring_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);
    constexpr uint32_t flag_stride = get_compile_time_arg_val(3);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(4);  // bf16 tile

    size_t a = 0;
    const uint32_t flags_addr = get_arg_val<uint32_t>(a++);
    const uint32_t freed_addr = get_arg_val<uint32_t>(a++);
    const uint32_t num_entries = get_arg_val<uint32_t>(a++);
    const uint32_t entry_args = a;  // per entry, one word: src_x | src_y << 8 | tiles << 16 (row_handoff: packed)

    const uint32_t ring_base = get_write_ptr(cb_stage);  // CB pointers start at the CB base every launch
    uint32_t wr = 0;                                     // ring offset (tiles) of the next item
    uint32_t e = 0;
    while (e < num_entries) {
        const uint32_t n = (num_entries - e) < batch ? (num_entries - e) : batch;
        uint32_t tiles = 0;
        for (uint32_t i = 0; i < n; ++i) {
            tiles += get_arg_val<uint32_t>(entry_args + e + i) >> 16;
        }
        cb_reserve_back(cb_stage, tiles);
        uint32_t pos = wr;
        {
        MaybeDeviceZoneScope("pull");
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t w = get_arg_val<uint32_t>(entry_args + e + i);
            const uint32_t src_x = w & 0xff;
            const uint32_t src_y = (w >> 8) & 0xff;
            const uint32_t bytes = (w >> 16) * page_bytes;
            volatile tt_l1_ptr uint32_t* flag =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_addr + (e + i) * flag_stride);
            uint32_t polls = 0;
            uint32_t src_addr;
            do {
                invalidate_l1_cache();
                src_addr = *flag;
            } while (src_addr == 0 && ++polls < MRS_WAIT_LIMIT);
            if (src_addr == 0) {
                rh_timed_out();
            }
            *flag = 0;
            const uint32_t to_end = (ring_tiles - pos) * page_bytes;
            if (src_addr != 0) {
                const uint64_t src = get_noc_addr(src_x, src_y, src_addr);
                if (bytes <= to_end) {
                    noc_async_read(src, ring_base + pos * page_bytes, bytes);
                } else {
                    noc_async_read(src, ring_base + pos * page_bytes, to_end);
                    noc_async_read(src + to_end, ring_base, bytes - to_end);
                }
            }
            pos += bytes / page_bytes;
            if (pos >= ring_tiles) {
                pos -= ring_tiles;
            }
        }
        noc_async_read_barrier();
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t w = get_arg_val<uint32_t>(entry_args + e + i);
            noc_semaphore_inc(get_noc_addr(w & 0xff, (w >> 8) & 0xff, freed_addr), 1);
        }
        // push in pieces that end at or before the ring end (the CB pointer wraps only exactly at its limit)
        uint32_t left = tiles;
        while (left > 0) {
            const uint32_t room = ring_tiles - wr;
            const uint32_t k = left < room ? left : room;
            cb_push_back(cb_stage, k);
            wr += k;
            if (wr == ring_tiles) {
                wr = 0;
            }
            left -= k;
        }
        e += n;
    }
    noc_async_atomic_barrier();
}
