// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// x_gather_watcher: tells the matmul cores when each group of X steps has fully landed on this chip
// Runs on: the watcher core (one a chip), RISCV_1 (NCRISC), NoC 1 (RISCV_1_default)
// Responsibilities:
//  - polls its L1 counters, which the upstream fabric_port_sender cores increment over the fabric (a shard a stream)
//  - once every stream carrying peer group k of chunk m counted it: +1 on XREADY on the first owner in each row
//    and on each local port that forwards this group, then re-arm the counters
//  - with a second Y direction (WATCHER_ROUTING_ARGS_OFFSET: a per-chip define - the args' offset is a chip value, and
//    it selects the fabric headers included): that direction's routing exchange send, once the planner instances are
//    ready, over the fabric into the destination chips' DRAM slots (router_fabric_sends.hpp)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_named_args.hpp"
// (a padded forward: the row chunks up to the last with a real row only - the named arg skip_padding_chunks)
constexpr uint32_t priority_rows = get_named_compile_time_arg_val(moe_head_named_args::kXPriorityRows);
constexpr bool skip_padding_chunks = get_named_compile_time_arg_val(moe_head_named_args::kSkipPaddingChunks) != 0;
#ifdef WATCHER_ROUTING_ARGS_OFFSET
#include "api/debug/kernel_profiler.hpp"
// (no public device-side fabric API: the packet headers, the fabric connection, the header pool, the routes)
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/router_fabric_sends.hpp"
#endif

// This kernel's runtime args (head_gather_program.cpp ChipProgram::gather, `watcher_args`), read once in kernel_main.
// Each incoming stream counts groups in wire order. Wait for all streams
// carrying a group, then notify its relay ports and the first sender in each row.
struct XGatherWatcherArgs {
    uint32_t num_chunks;                        // [0] the call's row chunks
    uint32_t x_ready_semaphore_address;         // [1] XREADY (its semaphore id: get_semaphore)
    uint32_t num_groups;                        // [2] the remote groups of steps per chunk
    uint32_t engine_rows;                       // [3]
    uint32_t num_counters;                      // [4]
    uint32_t relay_address;                     // [5] local port readiness counter
    volatile tt_l1_ptr uint32_t* counters;      // in place: num_counters x (counter address, its count a call)
    volatile tt_l1_ptr uint32_t* row_y;         // engine_rows NoC y coordinates
    // in place, per peer group: its streams n, then n x (the stream's counter address, its count's index in a
    // chunk, its counts a chunk), the number of relays and their (x, y) pairs, then the owner NoC x (both owners for a
    // paired release)
    volatile tt_l1_ptr uint32_t* rank_streams;
    // (skip_padding_chunks only; common args: ChipProgram::live_args) padded_rows.hpp's LiveChunkArgs; [10] rounded up
    // to 64 B: the metadata is read into it
    LiveChunkArgs live_chunk_args;
    uint32_t live_chunk_scratch_address;
#ifdef WATCHER_ROUTING_ARGS_OFFSET
    // (from WATCHER_ROUTING_ARGS_OFFSET: ChipProgram::y_args of the second Y direction, without its hellos) its send
    // block, then whether it has remote destinations; then (if so) the hello's 3 words (unused here) and the fabric
    // connection: its eth channel, teardown and buffer-index semaphores
    RoutingExchangeSendArgs routing_exchange;
    uint32_t has_remote_destinations;
    size_t fabric_connection_arg;  // where build_from_args reads the connection's args (runtime args)
#endif
};

FORCE_INLINE XGatherWatcherArgs read_x_gather_watcher_args() {
    XGatherWatcherArgs args;
    uint32_t arg_index = 0;
    args.num_chunks = moe_block_args::arg(arg_index++);
    args.x_ready_semaphore_address = get_semaphore(moe_block_args::arg(arg_index++));
    args.num_groups = moe_block_args::arg(arg_index++);
    args.engine_rows = moe_block_args::arg(arg_index++);
    args.num_counters = moe_block_args::arg(arg_index++);
    args.relay_address = moe_block_args::arg(arg_index++);
    args.counters = moe_block_args::arg_pointer(arg_index);
    arg_index += 2 * args.num_counters;
    args.row_y = moe_block_args::arg_pointer(arg_index);
    arg_index += args.engine_rows;
    args.rank_streams = moe_block_args::arg_pointer(arg_index);
    if constexpr (skip_padding_chunks) {
        args.live_chunk_args = read_live_chunk_args(moe_block_args::common_pointer(0));
        args.live_chunk_scratch_address = padded_metadata_slot(args.live_chunk_args.metadata_scratch);
    }
#ifdef WATCHER_ROUTING_ARGS_OFFSET
    arg_index = WATCHER_ROUTING_ARGS_OFFSET;
    args.routing_exchange = read_routing_exchange_send_args(arg_index);
    args.has_remote_destinations = moe_block_args::arg(arg_index++);
    args.fabric_connection_arg = 0;
    if (args.has_remote_destinations) {
        arg_index += 3;  // (the Y hello's words: the BRISC's direction only)
        // (the fabric connection's args: runtime args - kept from the block, from index 0; their eth channel differs
        // by chip, a per-device runtime arg)
        args.fabric_connection_arg = moe_block_args::kEnabled ? 0 : arg_index;
        arg_index += 3;
    }
#endif
    return args;
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
void process_row_block(uint32_t block, const XGatherWatcherArgs& args) {
    // (row blocks: every block allocates its packet headers anew - the last block's packets were flushed by its
    // connection's close)
#ifdef WATCHER_ROUTING_ARGS_OFFSET
    PacketHeaderPool::reset();
#endif
    // (skip_padding_chunks, a padded forward: the row chunks up to the last with a real row - the counters count those;
    // block b's first row: row_block::kPaddedRowStride rows on)
    uint32_t num_live_chunks = args.num_chunks;
    if constexpr (skip_padding_chunks) {
        num_live_chunks = padded_live_chunks(
            args.live_chunk_args,
            args.live_chunk_args.first_row + block * row_block::kPaddedRowStride,
            args.live_chunk_scratch_address);
    }
    for (uint32_t chunk = 0; chunk < num_live_chunks; ++chunk) {
        uint32_t word = 0;  // (the group's words in rank_streams)
        for (uint32_t group = 0; group < args.num_groups; ++group) {
            const uint32_t num_streams = args.rank_streams[word++];
            for (uint32_t stream = 0; stream < num_streams; ++stream, word += 3) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.rank_streams[word]),
                    chunk * args.rank_streams[word + 2] + args.rank_streams[word + 1] + 1);
            }
            const uint32_t relays = args.rank_streams[word++];
            for (uint32_t i = 0; i < relays; ++i, word += 2) {
                noc_semaphore_inc(
                    get_noc_addr(args.rank_streams[word], args.rank_streams[word + 1], args.relay_address), 1);
            }
            // A paired relay has one arrival per row range instead of one
            // per step. Both step owners can start on the rows just received.
            const bool paired = priority_rows && group + 2 >= args.num_groups;
            const uint32_t begin = paired && group + 1 == args.num_groups ? priority_rows : 0;
            const uint32_t end = paired && group + 2 == args.num_groups ? priority_rows : args.engine_rows;
            for (uint32_t step = 0; step < (paired ? 2 : 1); ++step) {
                const uint32_t owner = args.rank_streams[word++];
                for (uint32_t row = begin; row < end; ++row) {
                    noc_semaphore_inc(get_noc_addr(owner, args.row_y[row], args.x_ready_semaphore_address), 1);
                }
            }
        }
    }
    for (uint32_t i = 0; i < args.num_counters; ++i) {  // (re-arm)
        noc_semaphore_inc(
            get_noc_addr(args.counters[2 * i]), 0u - args.counters[2 * i + 1] / args.num_chunks * num_live_chunks);
    }
    noc_async_atomic_barrier();
#ifdef WATCHER_ROUTING_ARGS_OFFSET
    {  // (the routing exchange's second Y direction: after the watch)
        RoutingExchangeSend routing_exchange{args.routing_exchange};
        if (args.has_remote_destinations) {
            size_t fabric_arg = args.fabric_connection_arg;
            auto connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();
            connection.open();
            routing_exchange.poll(connection, header, true, ROUTING_EXCHANGE_MY_CHIP);
            connection.close();
        }
        noc_async_atomic_barrier();
    }
#endif
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const XGatherWatcherArgs args = read_x_gather_watcher_args();
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(block, args);
        row_block::end(block);
    }
}
