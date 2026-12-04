// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast reader (NCRISC / NoC0) — block operation `load_block`, transaction-id pipelined.
//
// Streams this core's pages of interleaved x (the page walk below) into cb_input_tiles, one block of block_tiles pages
// per CB push. Blocks are kept in flight `read_depth` deep: block k is tagged with transaction id (k % read_depth) + 1,
// and once read_depth blocks are outstanding the OLDEST one is retired with a per-id barrier and pushed, while the
// younger blocks stay on the wire. When the core owns at most read_depth blocks (every prefill shape) all of its reads
// are issued up front, so compute starts on the first block while the rest are still in flight. Block k and block
// k - read_depth share an id, so one barrier both retires the old block and frees the id: the ring needs no counters
// (ttnn/ttnn/operations/examples/trid_double_issue).
//
// Landing slot: the CB write pointer advances only on cb_push_back, so it lags the `in_flight` issued-but-unpushed
// blocks. Block k lands `in_flight` block slots past get_write_ptr(), wrapped once at the end of the CB region, and
// the reader reserves (in_flight + 1) blocks first so that slot is genuinely free. The host keeps read_depth <=
// cb_blocks (and < cb_blocks whenever the core owns more blocks than the CB holds, so compute has a slot of lag).
//
// Page walk: aten_typecast::PageWalk (aten_typecast_page_walk.hpp), shared with the writer, so CB slot i always holds
// the page the writer stores back. The host picks its shape: a contiguous range rotated by a bank-stagger offset
// (`bank_stagger`), or a bank-major range whose pages all sit on one DRAM bank (two at a range boundary), run on a core
// near that bank (Refinement 5).
//
// The final block of a core transfers only its valid pages but pushes the nominal block_tiles, so every CB call uses
// the same quantum (ring closure, op_design.md -> Mechanism caps).
//
// Raw dataflow (no kernel_lib helper streams TensorAccessor pages into a CB; op_design.md -> API Mapping). The trid
// tag / wait pair is the kernel_lib's (dataflow_kernel_lib::set_read_trid / async_read_barrier_with_trid).

// e4m3_lean_sfpu copy: the same zones under an "e4l_" prefix, so the device profiler never sees two source
// locations (this copy and the op's own kernel) with one zone name.
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN("e4l_" name)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_typecast_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = get_arg_val<uint32_t>(1);
    const uint32_t block_tiles = get_arg_val<uint32_t>(2);
    const uint32_t cb_blocks = get_arg_val<uint32_t>(3);
    const uint32_t read_depth = get_arg_val<uint32_t>(4);
    constexpr uint32_t walk_group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val("walk_skip");
    aten_typecast::PageWalk<walk_group, walk_skip> walk(5);
    ASSERT(read_depth >= 1 && read_depth <= NOC_MAX_TRANSACTION_ID && read_depth <= cb_blocks);
    ASSERT(block_tiles <= NOC_MAX_TRANSACTION_ID_COUNT);

    const auto x_accessor = TensorAccessor(x_args, x_addr, in_page_bytes);
    const Noc noc;  // this RISC's default NoC: the one noc_async_read_page issues on

    const uint32_t block_bytes = block_tiles * in_page_bytes;
    const uint32_t cb_bytes = cb_blocks * block_bytes;
    const uint32_t cb_end = get_write_ptr(cb_input_tiles) + cb_bytes;  // before any push: the CB region's start
    // Block slot `j` past `from`, wrapped once at the end of the CB region (j < cb_blocks, so one wrap suffices).
    auto slot = [=](uint32_t from, uint32_t j) {
        const uint32_t a = from + j * block_bytes;
        return a >= cb_end ? a - cb_bytes : a;
    };

    MaybeDeviceZoneScope("reader_total");
    uint32_t remaining = walk.total();
    {
        // Issue every block (and, past read_depth blocks, retire the oldest per trid: that wait is inside this zone).
        MaybeDeviceZoneScope("reader_issue");
        for (uint32_t block = 0; block < num_blocks; ++block) {
            const uint32_t trid = (block % read_depth) + 1;
            if (block >= read_depth) {
                // Retire block (block - read_depth): it carries this same id.
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_input_tiles, block_tiles);
            }
            const uint32_t in_flight = block < read_depth ? block : read_depth - 1;
            cb_reserve_back(cb_input_tiles, (in_flight + 1) * block_tiles);
            dataflow_kernel_lib::set_read_trid(noc, trid);  // tags every read below until changed
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = slot(get_write_ptr(cb_input_tiles), in_flight);
            for (uint32_t i = 0; i < extent; ++i) {
#ifdef ATEN_TYPECAST_ABLATE_READS
                (void)walk.next();
#else
                noc_async_read_page(walk.next(), x_accessor, l1_addr);
#endif
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
    }
    // Drain the youngest min(num_blocks, read_depth) blocks, oldest first.
    {
        // Wait for the youngest blocks to land (the read latency left after the issue loop) and publish them.
        MaybeDeviceZoneScope("reader_drain");
        const uint32_t to_drain = num_blocks < read_depth ? num_blocks : read_depth;
        for (uint32_t d = 0; d < to_drain; ++d) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, ((num_blocks - to_drain + d) % read_depth) + 1);
            cb_push_back(cb_input_tiles, block_tiles);
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads, as the firmware expects
}
