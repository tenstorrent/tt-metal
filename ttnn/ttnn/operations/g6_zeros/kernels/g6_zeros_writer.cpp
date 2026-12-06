// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_zeros writer — the op's only kernel (no reader, no compute: the op has no input and no math).
//
// Regime R1 (bank-affine coalesced runs). This core owns `runs_per_core` runs; run i is `run_pages_i`
// contiguous bank-rows of ONE bank (DRAM or L1 interleaved), starting at page `first_page_i`. runs_per_core is
// 1 for DRAM (one writer per bank or bank share) and the plan's banks_per_core for an output with many banks.
// Interleaved bank-rows of one bank are contiguous bytes `aps` apart, so the whole run is one contiguous DRAM byte
// range of run_pages * aps bytes, written in ceil(run_bytes / burst_bytes) NoC writes of <= burst_bytes from one L1
// zero source. Sharded output (is_sharded): a run is one whole shard (first page of the shard, pages per shard), a
// contiguous range of its bank since every bank holds whole shards (partial edge shards included). The page is a tile
// (TILE) or a row (ROW_MAJOR); burst_bytes is a whole number of pages when a page fits the burst cap, and the cap
// itself when a page is wider (a wide ROW_MAJOR row).
//
// Block schedule (block = this core's whole run):
//   fill_zero_source  — once: loopback zero-fill of cb_zero_source (Noc::async_write_zeros, overload 1)
//   store_zero_run    — raw noc_async_write per burst, no barrier inside the run (once per run)
//   drain_writes      — once: noc_async_write_barrier
//
// Raw-API note for store_zero_run: Noc::async_write_zeros overload 2 (TensorAccessor) is limited to a
// single page per call (noc_zero_dram.inl ASSERT offset+size <= aligned page size). The planned block
// is a multi-page bank-contiguous run, so the burst write is a raw noc_async_write whose byte count is
// bounded by the zero source size (burst_bytes) by construction.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    // ---- compile-time args ----
    constexpr uint32_t num_banks = get_compile_time_arg_val(0);          // B (host allocator view)
    constexpr uint32_t burst_bytes = get_compile_time_arg_val(1);        // bytes per NoC write
    constexpr uint32_t aligned_page_size = get_compile_time_arg_val(2);  // aps
    constexpr uint32_t cb_zero_source_id = get_compile_time_arg_val(3);
    constexpr uint32_t runs_per_core = get_compile_time_arg_val(4);  // banks_per_core / shards per core
    constexpr bool is_sharded = get_compile_time_arg_val(5) != 0;    // run = one whole shard
    constexpr auto output_args = TensorAccessorArgs<6>();

    // ---- runtime args: runs_per_core (first_page, run_pages) pairs ----
    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);

    // Ragged tail of the core grid: a core with no bank-rows does nothing.
    uint32_t pages_this_core = 0;
    for (uint32_t i = 0; i < runs_per_core; ++i) {
        pages_this_core += get_arg_val<uint32_t>(2 * i + 1);
    }
    if (pages_this_core == 0) {
        return;
    }

    const auto output = TensorAccessor(output_args, output_addr, aligned_page_size);
    if constexpr (!is_sharded) {
        ASSERT(output.contiguous_page_stride() == num_banks);
    }

    Noc noc;
    CircularBuffer cb_zero_source(cb_zero_source_id);

    {
        DeviceZoneScopedN("fill_zero_source");
        // Fresh CB: read ptr == write ptr; never pushed/popped — a raw same-thread scratch.
        noc.async_write_zeros(cb_zero_source, burst_bytes);
        noc.write_zeros_l1_barrier();
    }
    const uint32_t zero_src_l1 = cb_zero_source.get_write_ptr();

    for (uint32_t block_idx = 0; block_idx < runs_per_core; ++block_idx) {
        DeviceZoneScopedN("store_zero_run");
        const uint32_t first_page = get_arg_val<uint32_t>(2 * block_idx);
        const uint32_t run_pages = get_arg_val<uint32_t>(2 * block_idx + 1);
        if (run_pages == 0) {
            continue;
        }
        if constexpr (!is_sharded) {
            ASSERT(output.num_contiguous_pages(first_page, first_page + (run_pages - 1) * num_banks + 1) == run_pages);
        }

        uint64_t dst_noc = output.get_noc_addr(first_page);
        uint32_t remaining_bytes = run_pages * aligned_page_size;
        while (remaining_bytes >= burst_bytes) {
            noc_async_write(zero_src_l1, dst_noc, burst_bytes);
            dst_noc += burst_bytes;
            remaining_bytes -= burst_bytes;
        }
        if (remaining_bytes > 0) {
            noc_async_write(zero_src_l1, dst_noc, remaining_bytes);
        }
    }

    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
}
