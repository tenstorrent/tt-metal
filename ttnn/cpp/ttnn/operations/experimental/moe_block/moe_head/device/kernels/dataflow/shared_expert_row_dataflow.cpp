// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// shared_expert_row_dataflow: the shared expert's row-direction dataflow on a matmul core (x in, x / h along the row)
// Runs on: matmul cores (the shared expert's engine_columns x engine_rows grid), RISCV_0 (BRISC), NoC 0
// Responsibilities:
//  - reads this core's steps of the chip's own x shard from DRAM into x-own L1; then +1 on every port core's
//    "x loaded" word and the row lead's word, and lets its NCRISC's W load start
//  - row lead: reads the row's router x from the row cores' x-own L1 and multicasts it along the row (RX, x-ready word)
//  - x steps along the row into CB 0 (kernel_lib multicasts x0 / x1), a gathered shard once XREADY (x_gather_watcher)
//    says it landed; h along the row into every row core's h-all slot (multicast h, CB 3)
//  - hand-offs to the port cores (+1 on their mailbox words): the latent block packed (latent_cb), each reduce-scatter
//    sub-block done (reduce_scatter_final_counter_cb; deferred relays during the next X or H exchange); publishes
//    the live row chunks to its NCRISC and compute
// Note: row multicasts on NoC 0, column multicasts (shared_expert_column_dataflow) on NoC 1: same-NoC row and column
//  multicasts stall each other
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/shared_expert.hpp"

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
using namespace dataflow_kernel_lib;
// Named compile-time args (head_engine_program.cpp engine(), head_named_args.hpp; the engine's three kernels take the
// same list of the shared expert's values)
namespace names = moe_head_named_args;
constexpr uint32_t engine_columns = get_named_compile_time_arg_val(names::kEngineColumns);
constexpr uint32_t row_tiles_per_core = get_named_compile_time_arg_val(names::kRowTilesPerCore);
constexpr uint32_t k_step_tiles = get_named_compile_time_arg_val(names::kKStepTiles);
constexpr uint32_t steps_per_shard = get_named_compile_time_arg_val(names::kKStepsPerShard);
constexpr uint32_t shards = get_named_compile_time_arg_val(names::kKShards);
constexpr uint32_t x_steps_cached = get_named_compile_time_arg_val(names::kXStepsCached);
constexpr uint32_t gate_up_k_steps = get_named_compile_time_arg_val(names::kGateUpKSteps);
constexpr bool gate_up_holds_dest = get_named_compile_time_arg_val(names::kGateUpHoldsDest) != 0;
constexpr uint32_t gate_up_passes = get_named_compile_time_arg_val(names::kGateUpPasses);
constexpr uint32_t row_chunks = get_named_compile_time_arg_val(names::kRowChunks);
// (the x families: family 0 / 1 - the even / odd K step positions - each spread over its subset of the row's columns)
constexpr uint32_t max_column_pairs = get_named_compile_time_arg_val(names::kMaxColumnPairs);
constexpr uint32_t family_0_columns = get_named_compile_time_arg_val(names::kFamily0Columns);
constexpr uint32_t family_1_columns = get_named_compile_time_arg_val(names::kFamily1Columns);
constexpr uint32_t x_ready_semaphore_id = get_named_compile_time_arg_val(names::kXReadySemaphoreId);
// Local segments come first. XREADY counts only the remote groups of X steps this core supplies,
// in consumption order (x_gather_watcher).
constexpr uint32_t x_gather_steps = get_named_compile_time_arg_val(names::kXGatherSteps);
constexpr uint32_t x_segments_per_shard = get_named_compile_time_arg_val(names::kXSegmentsPerShard);
// the router phase (router_iterations of it, 1: one) and the router's x rounds over the row
constexpr uint32_t router_x_cb = get_named_compile_time_arg_val(names::kRouterXCb);
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr uint32_t router_k_tiles = get_named_compile_time_arg_val(names::kRouterKTiles);
constexpr uint32_t router_k_chunk_tiles = get_named_compile_time_arg_val(names::kRouterKChunkTiles);
constexpr uint32_t router_core_row_tiles = get_named_compile_time_arg_val(names::kRouterCoreRowTiles);
constexpr uint32_t router_x_ready_flag_id = get_named_compile_time_arg_val(names::kRouterXReadyFlagId);
constexpr uint32_t router_x_sent_flag_id = get_named_compile_time_arg_val(names::kRouterXSentFlagId);
constexpr uint32_t x_acknowledge_flag_id = get_named_compile_time_arg_val(names::kXAcknowledgeFlagId);
constexpr uint32_t x_read_local_flag_id = get_named_compile_time_arg_val(names::kXReadLocalFlagId);
constexpr uint32_t shared_expert_h_slots = get_named_compile_time_arg_val(names::kSharedExpertHSlots);
constexpr uint32_t reduce_scatter_final_counter_cb =
    get_named_compile_time_arg_val(names::kReduceScatterFinalCounterCb);
// the latent (K3's all-to-all; 1: on): its CB and pages
constexpr bool latent_enabled = get_named_compile_time_arg_val(names::kLatentEnabled) != 0;
constexpr uint32_t latent_cb = get_named_compile_time_arg_val(names::kLatentCb);
constexpr uint32_t latent_pages = get_named_compile_time_arg_val(names::kLatentPages);
// a padded forward: the row chunks up to the last with a real row (published to my NCRISC and compute: ewords)
constexpr bool skip_padding_chunks = get_named_compile_time_arg_val(names::kSkipPaddingChunks) != 0;
constexpr uint32_t skip_padding_args_offset = get_named_compile_time_arg_val(names::kSkipPaddingArgsOffset);
constexpr uint32_t live_chunks_flag_id = get_named_compile_time_arg_val(names::kLiveChunksFlagId);
// (x's accessor args: the kernel's only positional compile-time args, from 0)
constexpr auto x_args = TensorAccessorArgs<0>();
// Circular buffers
constexpr uint32_t cb_x = 0, cb_h_local = 2, cb_h_gathered = 3;
// (steps a family a pass; per owner column of the family)
constexpr uint32_t family_steps = gate_up_k_steps / 2, family_0_steps_per_owner = family_steps / family_0_columns,
                   family_1_steps_per_owner = family_steps / family_1_columns;
// x position j (the j-th K step this chip processes: its own shard's first, then each shard as it lands): family j % 2,
// owner = the family's subset[(j / 2) % family columns], its local index (j / 2) / family columns; a receiver names the
// round by position (j / 2), so every position has one owner whatever the order rounds run in
FORCE_INLINE uint32_t owner_slot(uint32_t position) {
    return (position & 1) ? (position / 2) / family_1_columns : (position / 2) / family_0_columns;
}

using ArgTable = const volatile tt_l1_ptr uint32_t*;
// This kernel's args (head_engine_program.cpp engine(): the core's list, its block of the DRAM table -
// head_workload.cpp head_args_to_dram; common arg 0 is ewords), read once by kernel_main
struct RowDataflowArgs {
    uint32_t phase_words_address;  // common [0]: the router-phase words (ewords)
    uint32_t column;               // [0] my column
    uint32_t row;                  // [1] my row
    uint32_t family_0_index;       // [2] my index in x family 0 (engine_columns: not in it)
    uint32_t family_1_index;       // [3] my index in x family 1 (engine_columns: not in it)
    uint32_t row_noc_y;            // [4] my row's NoC y
    uint32_t x_address;            // [5] x (row block 0's)
    uint32_t x_k_tiles;            // [6] x's K tiles (the chip's slice)
    uint32_t x_first_k_tile;       // [7] its first K tile
    uint32_t x_own_address;        // [8] x own: my steps of every chunk
    uint32_t x_in_address;         // [9] CB 0 (x steps)
    uint32_t row_first_noc_x;      // [10] the row's first core's NoC x
    uint32_t row_last_noc_x;       // [11] its last core's
    // [12 ..] family 0's columns [family_0_columns], family 1's [family_1_columns]; per column (its owned steps, its
    // family-1 base slot); then the row's NoC x [engine_columns]
    ArgTable family_table;
    // then the segment order (K segment ids: my own shard's, then each arrival
    // wave's shards a segment at a time - HeadModel::segment_order) [segments]
    ArgTable shard_order_table;
    // then the gather's ports: their count, their "x loaded" word, (NoC x, y) a port, my x-loaded semaphore id
    uint32_t ports;
    uint32_t x_loaded_word;
    ArgTable port_table;
    uint32_t x_loaded_semaphore_id;
    // (then the router-done word and y's address: not mine) the reduce-scatter hand-offs: count, the mailbox word,
    // (NoC x, y) a hand-off; the last deferred_handoffs are deferred relays'
    uint32_t handoffs;
    uint32_t deferred_handoffs;
    uint32_t handoff_mailbox_word;
    ArgTable handoff_table;
    // then the latent's destinations (latent_enabled only): count, their word, (NoC x, y) a destination
    uint32_t latent_destinations;
    uint32_t latent_word;
    ArgTable latent_table;
    // (skip_padding_chunks only) common args from skip_padding_args_offset (head_chip_program.hpp live_args)
    LiveChunkArgs live_chunk_args;

    uint32_t family_0_column(uint32_t i) const { return family_table[i]; }
    uint32_t family_1_column(uint32_t i) const { return family_table[family_0_columns + i]; }
    uint32_t column_owned_steps(uint32_t column_index) const {
        return family_table[family_0_columns + family_1_columns + 2 * column_index];
    }
    uint32_t column_family_1_base(uint32_t column_index) const {
        return family_table[family_0_columns + family_1_columns + 2 * column_index + 1];
    }
    uint32_t column_noc_x(uint32_t column_index) const {
        return family_table[family_0_columns + family_1_columns + 2 * engine_columns + column_index];
    }
    uint32_t shard_order(uint32_t rank) const { return shard_order_table[rank]; }
    uint32_t port_noc_x(uint32_t port) const { return port_table[2 * port]; }
    uint32_t port_noc_y(uint32_t port) const { return port_table[2 * port + 1]; }
    uint32_t handoff_noc_x(uint32_t handoff) const { return handoff_table[2 * handoff]; }
    uint32_t handoff_noc_y(uint32_t handoff) const { return handoff_table[2 * handoff + 1]; }
    uint32_t latent_noc_x(uint32_t destination) const { return latent_table[2 * destination]; }
    uint32_t latent_noc_y(uint32_t destination) const { return latent_table[2 * destination + 1]; }
};
RowDataflowArgs read_row_dataflow_args() {
    RowDataflowArgs args;
    args.phase_words_address = moe_block_args::common(0);
    args.column = moe_block_args::arg(0);
    args.row = moe_block_args::arg(1);
    args.family_0_index = moe_block_args::arg(2);
    args.family_1_index = moe_block_args::arg(3);
    args.row_noc_y = moe_block_args::arg(4);
    args.x_address = moe_block_args::arg(5);
    args.x_k_tiles = moe_block_args::arg(6);
    args.x_first_k_tile = moe_block_args::arg(7);
    args.x_own_address = moe_block_args::arg(8);
    args.x_in_address = moe_block_args::arg(9);
    args.row_first_noc_x = moe_block_args::arg(10);
    args.row_last_noc_x = moe_block_args::arg(11);
    constexpr uint32_t family_table_at = 12;
    args.family_table = moe_block_args::arg_pointer(family_table_at);
    const uint32_t shard_order_at =
        family_table_at + family_0_columns + family_1_columns + 2 * engine_columns + engine_columns;
    args.shard_order_table = moe_block_args::arg_pointer(shard_order_at);
    const uint32_t ports_at = shard_order_at + shards;
    args.ports = moe_block_args::arg(ports_at);
    args.x_loaded_word = moe_block_args::arg(ports_at + 1);
    args.port_table = moe_block_args::arg_pointer(ports_at + 2);
    args.x_loaded_semaphore_id = moe_block_args::arg(ports_at + 2 + 2 * args.ports);
    const uint32_t handoffs_at = ports_at + 5 + 2 * args.ports;  // (past the router-done word and y's address)
    args.handoffs = moe_head_reduce_scatter_words::kHandoffCount.get(moe_block_args::arg(handoffs_at));
    args.deferred_handoffs = moe_head_reduce_scatter_words::kHandoffsDeferred.get(moe_block_args::arg(handoffs_at));
    args.handoff_mailbox_word = moe_block_args::arg(handoffs_at + 1);
    args.handoff_table = moe_block_args::arg_pointer(handoffs_at + 2);
    if constexpr (latent_enabled) {
        const uint32_t latent_at = handoffs_at + 2 + 2 * args.handoffs;
        args.latent_destinations = moe_block_args::arg(latent_at);
        args.latent_word = moe_block_args::arg(latent_at + 1);
        args.latent_table = moe_block_args::arg_pointer(latent_at + 2);
    }
    if constexpr (skip_padding_chunks) {
        args.live_chunk_args = read_live_chunk_args(moe_block_args::common_pointer(skip_padding_args_offset));
    }
    return args;
}

// A chunk's hand-off pages, popped one at a time (a multi-page pop wraps only on landing on the CB's end)
FORCE_INLINE void pop_handoffs(uint32_t handoffs) {
    for (uint32_t handoff = 0; handoff < handoffs; ++handoff) {
        cb_pop_front(reduce_scatter_final_counter_cb, 1);
    }
}

// Deferred hand-offs [next, end): sent as the compute finishes them (all of them if wait)
FORCE_INLINE void send_deferred_handoffs(const RowDataflowArgs& args, uint32_t& next, uint32_t end, bool wait) {
    while (next < end && (wait || cb_pages_available_at_front(reduce_scatter_final_counter_cb, next + 1))) {
        cb_wait_front(reduce_scatter_final_counter_cb, next + 1);
        noc_semaphore_inc(
            get_noc_addr(args.handoff_noc_x(next), args.handoff_noc_y(next), args.handoff_mailbox_word), 1);
        ++next;
    }
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
void process_row_block(const RowDataflowArgs& args, uint32_t block) {
    const uint32_t x_address = args.x_address + block * row_block::kXStrideBytes;  // (block b's x)
    // (position j's K step: its segment's K segment id in the order, its step there)
    auto step_of = [&](uint32_t position) {
        return args.shard_order(position / steps_per_shard) * steps_per_shard + position % steps_per_shard;
    };
    // (my steps a chunk)
    const uint32_t owned_steps_per_chunk = (args.family_0_index < engine_columns ? family_0_steps_per_owner : 0) +
                                           (args.family_1_index < engine_columns ? family_1_steps_per_owner : 0);
    auto is_mine = [&](uint32_t position) {
        return (position & 1) ? ((position / 2) % family_1_columns == args.family_1_index)
                              : ((position / 2) % family_0_columns == args.family_0_index);
    };
    // my steps' x-own slot: [chunk][family 0 slots, then family 1][row_tiles_per_core][k_step_tiles]
    auto own_address = [&](uint32_t chunk, uint32_t position) {  // (every row chunk's x own resident)
        const uint32_t slot = (position & 1) ? (args.family_0_index < engine_columns ? family_0_steps_per_owner : 0) +
                                                   owner_slot(position)
                                             : owner_slot(position);
        return args.x_own_address + ((chunk * owned_steps_per_chunk + slot) * row_tiles_per_core) * k_step_tiles *
                                        moe_block_tiles::kBf16TileBytes;
    };
    constexpr bool x_by_step = get_named_compile_time_arg_val(names::kRouterXByStep);
    constexpr bool send_first_step = x_by_step && row_chunks > 1;
    auto send_router_x = [&](bool first_step_only) {
        DeviceZoneScopedN("SE-RTRX");
        constexpr uint32_t router_x_pages = router_k_chunk_tiles * router_core_row_tiles;
        constexpr uint32_t router_x_round_bytes = router_x_pages * moe_block_tiles::kBf16TileBytes;
        constexpr uint32_t router_k_chunks = router_k_tiles / router_k_chunk_tiles;
        constexpr uint32_t router_rounds = router_k_chunks * router_iterations;
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + router_x_ready_flag_id);
        auto* x_ack_word =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + x_acknowledge_flag_id);
        auto* router_x_sent_word =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + router_x_sent_flag_id);
        if (args.column == 0) {
            // Column zero owns step zero and can multicast it immediately after
            // its DRAM read. Every other round can depend on a remote owner.
            if (!first_step_only) {
                volatile tt_l1_ptr uint32_t* x_read_local_word =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + x_read_local_flag_id);
                while (*x_read_local_word < engine_columns) {
                    invalidate_l1_cache();
                }
                *x_read_local_word = 0;  // (re-armed: one count a row core a call, all in)
            }
        }
        const uint32_t first = !first_step_only && send_first_step ? 1 : 0;
        const uint32_t end = first_step_only ? 1 : router_rounds;
        for (uint32_t round = first; round < end; ++round) {
            // The row processor owns both the X multicast and its receiver credits.
            // Refill a slot only after every core has popped its previous contents.
            cb_reserve_back(router_x_cb, router_x_pages);
            if (round >= 2) {
                noc_semaphore_inc(
                    get_noc_addr(
                        args.row_first_noc_x, args.row_noc_y, args.phase_words_address + x_acknowledge_flag_id),
                    1);
                if (args.column == 0) {
                    noc_semaphore_wait_min(x_ack_word, (round - 1) * engine_columns);
                }
            }
            if (args.column == 0) {
                const uint32_t k_chunk = round % router_k_chunks, iteration = round / router_k_chunks;
                const uint32_t router_x_buffer = get_write_ptr(router_x_cb);
                // The gather stores [chunk, owned step, row, K] at each owner.
                // Send whole steps directly, or gather individual tiles in [K, row] order.
                uint32_t source = router_x_buffer;
                constexpr uint32_t rows = x_by_step ? 1 : router_core_row_tiles;
                constexpr uint32_t columns = x_by_step ? 1 : router_k_chunk_tiles;
                for (uint32_t row = 0; row < rows; ++row) {
                    const uint32_t call_row = iteration * router_core_row_tiles + row;
                    for (uint32_t k = 0; k < columns; ++k) {
                        const uint32_t k_tile = k_chunk * router_k_chunk_tiles + k;
                        const uint32_t position = k_tile / k_step_tiles, family_step = position / 2;
                        const uint32_t owner = (position & 1) ? args.family_1_column(family_step % family_1_columns)
                                                              : args.family_0_column(family_step % family_0_columns);
                        const uint32_t slot =
                            owner_slot(position) + ((position & 1) ? args.column_family_1_base(owner) : 0);
                        const uint32_t step = (call_row / row_tiles_per_core) * args.column_owned_steps(owner) + slot;
                        const uint32_t tile =
                            (step * row_tiles_per_core + call_row % row_tiles_per_core) * k_step_tiles +
                            k_tile % k_step_tiles;
                        const uint32_t address = args.x_own_address + tile * moe_block_tiles::kBf16TileBytes;
                        if (x_by_step && owner == args.column) {
                            source = address;
                        } else {
                            noc_async_read(
                                get_noc_addr(args.column_noc_x(owner), args.row_noc_y, address),
                                router_x_buffer + (k * router_core_row_tiles + row) * moe_block_tiles::kBf16TileBytes,
                                x_by_step ? router_x_round_bytes : moe_block_tiles::kBf16TileBytes);
                        }
                    }
                }
                if (source == router_x_buffer) {
                    noc_async_read_barrier();
                }
                noc_async_write_multicast_loopback_src(
                    source,
                    get_noc_multicast_addr(
                        args.row_first_noc_x, args.row_noc_y, args.row_last_noc_x, args.row_noc_y, router_x_buffer),
                    router_x_round_bytes,
                    engine_columns);
                noc_async_writes_flushed();
                *router_x_sent_word = round + 1;
                noc_semaphore_set_multicast_loopback_src(
                    args.phase_words_address + router_x_sent_flag_id,
                    get_noc_multicast_addr(
                        args.row_first_noc_x,
                        args.row_noc_y,
                        args.row_last_noc_x,
                        args.row_noc_y,
                        args.phase_words_address + router_x_ready_flag_id),
                    engine_columns);
                noc_async_writes_flushed();
            }
            noc_semaphore_wait_min(ready, round + 1);
            cb_push_back(router_x_cb, router_x_pages);
        }
        if (!first_step_only) {
            *ready = 0;
            if (args.column == 0 && router_rounds > 2) {
                noc_semaphore_inc(
                    get_noc_addr(args.phase_words_address + x_acknowledge_flag_id),
                    0u - (router_rounds - 2) * engine_columns);
                noc_async_atomic_barrier();
            }
        }
    };
    // Multi-chunk blocks have two streaming slots outside the H gather and reduce-scatter
    // buffers. After the final H exchange, use one per X family for the next block's first chunk.
    constexpr uint32_t stream_slots = 2;
    constexpr bool prefetch_x = row_block::BLOCKS > 1 && row_chunks > 1 && x_steps_cached >= stream_slots;
    constexpr uint32_t step_bytes = row_tiles_per_core * k_step_tiles * moe_block_tiles::kBf16TileBytes;
    // (one owned step of chunk `chunk` from DRAM x [rows, x_k_tiles])
    auto load_owned_step = [&](const auto& x_accessor, uint32_t chunk, uint32_t position, bool ahead) {
        const uint32_t step = step_of(position);
        if (!(is_mine(position) && step * k_step_tiles >= args.x_first_k_tile &&
              step * k_step_tiles < args.x_first_k_tile + args.x_k_tiles)) {
            return;
        }
        uint32_t destination = own_address(chunk, position);
        if constexpr (prefetch_x) {
            if (chunk == 0 && owner_slot(position) == 0 && (ahead || block > 0)) {
                const uint32_t slot = x_steps_cached - stream_slots + (position & 1);
                const uint32_t scratch = args.x_in_address + slot * step_bytes;
                if (!ahead) {
                    // The block barrier drained the reads. Move X to its normal home before
                    // announcing it to the ports or reusing the streaming slots for gate/up.
                    noc_async_read(get_noc_addr(scratch), destination, step_bytes);
                    return;
                }
                destination = scratch;
            } else if (ahead) {
                return;
            }
        }
        for (uint32_t row_tile = 0; row_tile < row_tiles_per_core; ++row_tile) {
            for (uint32_t k_tile = 0; k_tile < k_step_tiles; ++k_tile) {
                noc_async_read(
                    x_accessor.get_noc_addr(
                        global_row_tile(chunk, args.row * row_tiles_per_core + row_tile) * args.x_k_tiles +
                        step * k_step_tiles + k_tile - args.x_first_k_tile),
                    destination + (row_tile * k_step_tiles + k_tile) * moe_block_tiles::kBf16TileBytes,
                    moe_block_tiles::kBf16TileBytes);
            }
        }
    };
    // Post the first chunk to the gather as soon as its reads land. The
    // remaining chunks and the router share the original completion fence.
    auto announce_x = [&](uint32_t word) {
        for (uint32_t port = 0; port < args.ports; ++port) {
            noc_semaphore_inc(get_noc_addr(args.port_noc_x(port), args.port_noc_y(port), word), 1);
        }
    };
    {
        DeviceZoneScopedN("SE-XLOAD");
        const auto x_accessor = TensorAccessor(x_args, x_address, moe_block_tiles::kBf16TileBytes);
        for (uint32_t chunk = 0; chunk < row_chunks; ++chunk) {
            if (args.x_k_tiles) {
                for (uint32_t position = 0; position < gate_up_k_steps; ++position) {
                    load_owned_step(x_accessor, chunk, position, /*ahead=*/false);
                }
            }
            if constexpr (row_chunks > 1) {
                if (chunk == 0) {
                    noc_async_read_barrier();
                    announce_x(args.x_loaded_word + sizeof(uint32_t));
                    if constexpr (send_first_step) {
                        send_router_x(/*first_step_only=*/true);
                    }
                }
            }
        }
        noc_async_read_barrier();
    }
    {
        announce_x(args.x_loaded_word);
        noc_semaphore_inc(
            get_noc_addr(args.column_noc_x(0), args.row_noc_y, args.phase_words_address + x_read_local_flag_id),
            1);  // (and on my row's lead: the router's x)
        noc_async_atomic_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(args.x_loaded_semaphore_id)) = 1;
    }
    // (skip_padding_chunks, a padded forward: the row chunks up to the last with a real row only (the rest are
    // padding: no x, no shared expert, no reduce-scatter) - for my NCRISC and compute too (ewords +
    // live_chunks_flag_id, zeroed at my end). After my x load and its count on the gather's ports (they go first),
    // before the router's x (my NCRISC's weights wait on it))
    uint32_t live_chunks = row_chunks;
    if constexpr (skip_padding_chunks) {
        live_chunks = padded_live_chunks(
            args.live_chunk_args,
            args.live_chunk_args.first_row + block * row_block::kPaddedRowStride,
            padded_metadata_slot(args.live_chunk_args.metadata_scratch));
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + live_chunks_flag_id) = live_chunks;
    }
    send_router_x(/*first_step_only=*/false);
    constexpr auto x_family_0_multicast =
        McastArgs<get_named_compile_time_arg_val("x0_ct_offset"), get_named_compile_time_arg_val("x0_rt_offset")>();
    constexpr auto x_family_1_multicast =
        McastArgs<get_named_compile_time_arg_val("x1_ct_offset"), get_named_compile_time_arg_val("x1_rt_offset")>();
    Noc noc;
    auto x_family_0_sender = x_family_0_multicast.optional_sender(noc);
    auto x_family_0_receiver = x_family_0_multicast.optional_receiver(noc);
    auto x_family_1_sender = x_family_1_multicast.optional_sender(noc);
    auto x_family_1_receiver = x_family_1_multicast.optional_receiver(noc);
    volatile tt_l1_ptr uint32_t* x_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(x_ready_semaphore_id));
    uint32_t remote_groups = 0;
    uint32_t deferred_next = 0, deferred_end = 0;  // (the last chunk's deferred hand-offs still to send)
    for (uint32_t chunk = 0; chunk < live_chunks; ++chunk) {
        // Columns that project the latent first can hand it off while feeding
        // the last shard. The H exchange drains any remaining handoffs.
        bool latent_pending = latent_enabled;
        auto send_latent = [&]() {
            DeviceZoneScopedN("SE-LHAND");
            cb_wait_front(latent_cb, (chunk + 1) * latent_pages);
            for (uint32_t destination = 0; destination < args.latent_destinations; ++destination) {
                noc_semaphore_inc(
                    get_noc_addr(args.latent_noc_x(destination), args.latent_noc_y(destination), args.latent_word), 1);
            }
            latent_pending = false;
        };
        {
            DeviceZoneScopedN("SE-XROUNDS");
            if constexpr (x_steps_cached > 2 && row_chunks > 1) {
                // A previous down projection may still read H. Wait for its last H
                // page before the next segment can borrow any part of these slots.
                cb_reserve_back(
                    cb_h_gathered, shared_expert_h_slots * engine_columns * row_tiles_per_core * max_column_pairs);
            }
            // segment-major: each segment (own first, then as each lands) through every pass before the next
            for (uint32_t shard = 0; shard < shards; ++shard) {
                bool need_ready = false;
                for (uint32_t pass = 0; pass < gate_up_passes; ++pass) {
                    if constexpr (latent_enabled && gate_up_holds_dest) {
                        if (shard + 1 == shards && latent_pending &&
                            cb_pages_available_at_front(latent_cb, (chunk + 1) * latent_pages)) {
                            send_latent();
                        }
                    }
                    // Poll while feeding the second shard. The H exchange
                    // drains any handoff that is still pending.
                    if constexpr (gate_up_holds_dest && row_chunks > 1) {
                        if (shard == 1) {
                            send_deferred_handoffs(args, deferred_next, deferred_end, false);
                        }
                    }
                    for (uint32_t step = 0; step < steps_per_shard; ++step) {
                        // (position; its family position % 2 = step % 2: a block's rounds are even)
                        const uint32_t position = shard * steps_per_shard + step;
                        cb_reserve_back(cb_x, row_tiles_per_core * k_step_tiles);
                        const uint32_t x_destination = args.x_in_address + (position % x_steps_cached) *
                                                                               row_tiles_per_core * k_step_tiles *
                                                                               moe_block_tiles::kBf16TileBytes;
                        // The UNPACK thread consumes the segment once per pass, wrapping
                        // back to its first page. The data stays resident through all passes.
                        if (pass && x_steps_cached == steps_per_shard) {
                            cb_push_back(cb_x, row_tiles_per_core * k_step_tiles);
                            continue;
                        }
                        if (pass == 0 && step % x_gather_steps == 0) {
                            need_ready = shard >= x_segments_per_shard;
                        }
                        if (is_mine(position)) {
                            // The watcher credits each owner once, even if it supplies several steps.
                            if (need_ready) {
                                noc_semaphore_wait_min(x_ready, ++remote_groups);
                                need_ready = false;
                            }
                            constexpr uint32_t x_step_bytes =
                                row_tiles_per_core * k_step_tiles * moe_block_tiles::kBf16TileBytes;
                            if (position & 1) {
                                x_family_1_sender->send(own_address(chunk, position), x_destination, x_step_bytes);
                            } else {
                                x_family_0_sender->send(own_address(chunk, position), x_destination, x_step_bytes);
                            }
                        } else {
                            // (the owner to ack: its family step over the whole K. The x families use Flag
                            // readiness, where the round only picks the sender (round % NUM_SENDERS), so a
                            // position's round repeating across chunks is safe; Counter readiness would release early)
                            if (position & 1) {
                                x_family_1_receiver->receive(position / 2);
                            } else {
                                x_family_0_receiver->receive(position / 2);
                            }
                        }
                        cb_push_back(cb_x, row_tiles_per_core * k_step_tiles);
                    }
                }
            }
        }
        {  // (its own zone: the hand-offs below are not h exchange)
            DeviceZoneScopedN("SE-HX");
            // Every receiver reserves the whole row, so only the first sender needs credits.
            // The CB write pointer tracks the H slot across chunks and padded row blocks.
            constexpr uint32_t tiles = row_tiles_per_core * max_column_pairs;
            constexpr uint32_t bytes = tiles * moe_block_tiles::kBf16TileBytes;
            // Only the sender needs its local H. A receiver can credit the row
            // once UNPACK has released the X pages that borrow the tail of H.
            // With no cached prefix, drain X to retire any overlapping router buffers.
            constexpr uint32_t release_steps =
                x_steps_cached > stream_slots ? x_steps_cached - stream_slots : x_steps_cached;
            cb_reserve_back(cb_x, release_steps * row_tiles_per_core * k_step_tiles);
            cb_reserve_back(cb_h_gathered, engine_columns * tiles);
            const uint32_t destination = get_write_ptr(cb_h_gathered);
            if constexpr (engine_columns == 1) {
                cb_wait_front(cb_h_local, tiles);
                noc_async_write(get_read_ptr(cb_h_local), get_noc_addr(destination), bytes);
                noc_async_write_barrier();
                cb_push_back(cb_h_gathered, tiles);
            } else {
                const uint32_t credit = args.phase_words_address + get_named_compile_time_arg_val(names::kHCreditFlag);
                noc_semaphore_inc(get_noc_addr(args.row_first_noc_x, args.row_noc_y, credit), 1);
                if (args.column == 0) {
                    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit);
                    noc_semaphore_wait_min(count, engine_columns);
                    *count = 0;
                }
                auto row = [&](uint32_t address) {
                    return get_noc_multicast_addr(
                        args.row_first_noc_x, args.row_noc_y, args.row_last_noc_x, args.row_noc_y, address);
                };
                const uint32_t signals = args.phase_words_address + get_named_compile_time_arg_val(names::kHReadyFlags);
                auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signals);
                const uint32_t sent = args.phase_words_address + get_named_compile_time_arg_val(names::kHSentFlags) +
                                      args.column * sizeof(uint32_t);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sent) = 1;
                // Link each payload to its own flag. The next sender waits for that flag,
                // and every receiver clears all flags before crediting the next exchange.
                for (uint32_t column = 0; column < engine_columns; ++column) {
                    send_deferred_handoffs(args, deferred_next, deferred_end, false);
                    if (latent_pending && cb_pages_available_at_front(latent_cb, (chunk + 1) * latent_pages)) {
                        send_latent();
                    }
                    if (column == args.column) {
                        cb_wait_front(cb_h_local, tiles);
                        noc_async_write_multicast_loopback_src(
                            get_read_ptr(cb_h_local),
                            row(destination + column * bytes),
                            bytes,
                            engine_columns,
                            /*linked=*/true);
                        noc_semaphore_set_multicast_loopback_src(
                            sent, row(signals + column * sizeof(uint32_t)), engine_columns);
                        noc_async_writes_flushed();
                    }
                    noc_semaphore_wait_min(ready + column, 1);
                    ready[column] = 0;
                    cb_push_back(cb_h_gathered, tiles);
                }
            }
            cb_pop_front(cb_h_local, tiles);
            if (latent_pending) {
                send_latent();
            }
            if constexpr (prefetch_x) {
                if (chunk + 1 == live_chunks && block + 1 < row_block::BLOCKS && args.x_k_tiles) {
                    const auto next_x =
                        TensorAccessor(x_args, x_address + row_block::kXStrideBytes, moe_block_tiles::kBf16TileBytes);
                    for (uint32_t position = 0; position < gate_up_k_steps; ++position) {
                        load_owned_step(next_x, 0, position, /*ahead=*/true);
                    }
                }
            }
        }
        {  // (down + reduce-scatter) each finished sub-block's hand-off: +1 on its port's mailbox word of mine (the
           // words count up over the chunks: the port's targets do)
            DeviceZoneScopedN("SE-HAND");
            if (deferred_end) {
                send_deferred_handoffs(args, deferred_next, deferred_end, true);
                pop_handoffs(args.handoffs);
                deferred_next = deferred_end = 0;
            }
            const uint32_t deferred = chunk + 1 < live_chunks ? args.deferred_handoffs : 0;
            for (uint32_t handoff = 0; handoff < args.handoffs - deferred; ++handoff) {
                cb_wait_front(reduce_scatter_final_counter_cb, handoff + 1);
                noc_semaphore_inc(
                    get_noc_addr(args.handoff_noc_x(handoff), args.handoff_noc_y(handoff), args.handoff_mailbox_word),
                    1);
            }
            if (deferred) {
                deferred_next = args.handoffs - deferred;
                deferred_end = args.handoffs;
            } else if constexpr (row_chunks > 1 || row_block::BLOCKS > 1) {
                pop_handoffs(args.handoffs);
            }
        }
    }
    if constexpr (latent_enabled && row_block::BLOCKS > 1) {
        // (row blocks: the latent's whole region popped - the compute pads the skipped chunks - so the next block's
        // packs start at its start, where the ports read them)
        cb_wait_front(latent_cb, row_chunks * latent_pages);
        cb_pop_front(latent_cb, row_chunks * latent_pages);
    }
    noc_async_atomic_barrier();
    if constexpr (skip_padding_chunks) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + live_chunks_flag_id) =
            0;  // (re-arm: my NCRISC and compute read it)
    }
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const RowDataflowArgs args = read_row_dataflow_args();
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, block);
        row_block::end(block);
    }
}
