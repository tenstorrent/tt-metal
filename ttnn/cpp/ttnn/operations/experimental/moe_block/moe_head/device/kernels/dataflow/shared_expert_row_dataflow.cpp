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
//    sub-block done (reduce_scatter_final_counter_cb); publishes the live row chunks to its NCRISC and compute
// Note: row multicasts on NoC 0, column multicasts (shared_expert_column_dataflow) on NoC 1: same-NoC row and column
//  multicasts stall each other
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/shared_expert.hpp"

#include <cstdint>
#ifndef LOCAL_XOWN_RING
#define LOCAL_XOWN_RING 0  // LOCAL EXPERIMENT: x own chunks alias mod 2 (timing only)
#endif
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#define LOCAL_MCAST_SKIP_LOOPBACK_FENCE ((get_named_compile_time_arg_val("local_exp") & 4096) != 0)  // LOCAL PROBE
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
constexpr uint32_t gate_up_k_steps = get_named_compile_time_arg_val(names::kGateUpKSteps);
constexpr uint32_t gate_up_passes = get_named_compile_time_arg_val(names::kGateUpPasses);
constexpr uint32_t row_chunks = get_named_compile_time_arg_val(names::kRowChunks);
// (the x families: family 0 / 1 - the even / odd K step positions - each spread over its subset of the row's columns)
constexpr uint32_t max_column_pairs = get_named_compile_time_arg_val(names::kMaxColumnPairs);
constexpr uint32_t family_0_columns = get_named_compile_time_arg_val(names::kFamily0Columns);
constexpr uint32_t family_1_columns = get_named_compile_time_arg_val(names::kFamily1Columns);
constexpr uint32_t x_ready_semaphore_id = get_named_compile_time_arg_val(names::kXReadySemaphoreId);
// a shard's segments: the first x_segments_per_shard of the order are my own shard's, each later one is counted in on
// XREADY (x_gather_watcher) as it lands
constexpr uint32_t x_segments_per_shard = get_named_compile_time_arg_val(names::kXSegmentsPerShard);
// the router phase (router_iterations of it, 1: one) and the router's x rounds over the row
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
// owner = the family's subset[(j / 2) % family columns] (the family's columns divide a shard's steps / 2, so the
// rotation over (shard, pass, step) rounds keeps every position on one owner), its local index (j / 2) / family columns
constexpr uint32_t x_group = get_named_compile_time_arg_val("local_x_group");  // LOCAL EXPERIMENT (steps a round)
FORCE_INLINE uint32_t owner_slot(uint32_t position) {
    const uint32_t group = (position / 2) / x_group;
    return ((position & 1) ? group / family_1_columns : group / family_0_columns) * x_group + (position / 2) % x_group;
}
FORCE_INLINE uint32_t owner_index(uint32_t position) {  // (the owner's index in its family's columns)
    return ((position / 2) / x_group) % ((position & 1) ? family_1_columns : family_0_columns);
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
    uint32_t h_local_address;      // [10] CB 2 (my h columns)
    uint32_t h_gathered_address;   // [11] CB 3 (the row's h)
    uint32_t row_first_noc_x;      // [12] the row's first core's NoC x
    uint32_t row_last_noc_x;       // [13] its last core's
    uint32_t router_x_address;     // [14] RX (the router's x buffers)
    // [15 ..] family 0's columns [family_0_columns], family 1's [family_1_columns]; per column (its owned steps, its
    // family-1 base slot); then the row's NoC x [engine_columns]
    ArgTable family_table;
    // then: K steps a segment, the segments, the segment order (K segment ids: my own shard's, then each arrival
    // wave's shards a segment at a time - HeadModel::segment_order) [segments]
    uint32_t steps_per_shard;
    uint32_t shards;
    ArgTable shard_order_table;
    // then the gather's ports: their count, their "x loaded" word, (NoC x, y) a port, my x-loaded semaphore id
    uint32_t ports;
    uint32_t x_loaded_word;
    ArgTable port_table;
    uint32_t x_loaded_semaphore_id;
    // (then the router-done word and y's address: not mine) the reduce-scatter hand-offs: count, the mailbox word,
    // (NoC x, y) a hand-off
    uint32_t handoffs;
    uint32_t handoff_mailbox_word;
    uint32_t deferred_handoffs;  // (the last of them: relay finishes after the next chunk's gate / up)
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
    args.h_local_address = moe_block_args::arg(10);
    args.h_gathered_address = moe_block_args::arg(11);
    args.row_first_noc_x = moe_block_args::arg(12);
    args.row_last_noc_x = moe_block_args::arg(13);
    args.router_x_address = moe_block_args::arg(14);
    constexpr uint32_t family_table_at = 15;
    args.family_table = moe_block_args::arg_pointer(family_table_at);
    const uint32_t shard_order_at =
        family_table_at + family_0_columns + family_1_columns + 2 * engine_columns + engine_columns;
    args.steps_per_shard = moe_block_args::arg(shard_order_at);
    args.shards = moe_block_args::arg(shard_order_at + 1);
    args.shard_order_table = moe_block_args::arg_pointer(shard_order_at + 2);
    const uint32_t ports_at = shard_order_at + 2 + args.shards;
    args.ports = moe_block_args::arg(ports_at);
    args.x_loaded_word = moe_block_args::arg(ports_at + 1);
    args.port_table = moe_block_args::arg_pointer(ports_at + 2);
    args.x_loaded_semaphore_id = moe_block_args::arg(ports_at + 2 + 2 * args.ports);
    const uint32_t handoffs_at = ports_at + 5 + 2 * args.ports;  // (past the router-done word and y's address)
    args.handoffs = moe_block_args::arg(handoffs_at);
    args.handoff_mailbox_word = moe_block_args::arg(handoffs_at + 1);
    args.handoff_table = moe_block_args::arg_pointer(handoffs_at + 2);
    args.deferred_handoffs = moe_block_args::arg(handoffs_at + 2 + 2 * args.handoffs);
    if constexpr (latent_enabled) {
        const uint32_t latent_at = handoffs_at + 3 + 2 * args.handoffs;
        args.latent_destinations = moe_block_args::arg(latent_at);
        args.latent_word = moe_block_args::arg(latent_at + 1);
        args.latent_table = moe_block_args::arg_pointer(latent_at + 2);
    }
    if constexpr (skip_padding_chunks) {
        args.live_chunk_args = read_live_chunk_args(moe_block_args::common_pointer(skip_padding_args_offset));
    }
    return args;
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
// chunks_before_block: the row chunks of the earlier blocks - the h-all slots alternate over every chunk of the call,
// the blocks' one after another (the compute pops cb_h_gathered a chunk at a time)
void process_row_block(const RowDataflowArgs& args, uint32_t block, uint32_t& chunks_before_block) {
    const uint32_t x_address = args.x_address + block * row_block::kXStrideBytes;  // (block b's x)
    const uint32_t steps_per_shard = args.steps_per_shard, shards = args.shards;
    // (position j's K step: its segment's K segment id in the order, its step there)
    auto step_of = [&](uint32_t position) {
        return args.shard_order(position / steps_per_shard) * steps_per_shard + position % steps_per_shard;
    };
    // (my steps a chunk)
    const uint32_t owned_steps_per_chunk = (args.family_0_index < engine_columns ? family_0_steps_per_owner : 0) +
                                           (args.family_1_index < engine_columns ? family_1_steps_per_owner : 0);
    auto is_mine = [&](uint32_t position) {
        return owner_index(position) == ((position & 1) ? args.family_1_index : args.family_0_index);
    };
    // my steps' x-own slot: [chunk][family 0 slots, then family 1][row_tiles_per_core][k_step_tiles]
    auto own_address = [&](uint32_t chunk, uint32_t position) {  // (every row chunk's x own resident)
        const uint32_t slot = (position & 1) ? (args.family_0_index < engine_columns ? family_0_steps_per_owner : 0) +
                                                   owner_slot(position)
                                             : owner_slot(position);
        return args.x_own_address +
               (((LOCAL_XOWN_RING ? chunk & 1 : chunk) * owned_steps_per_chunk + slot) * row_tiles_per_core) *
                   k_step_tiles * moe_block_tiles::kBf16TileBytes;
    };
    auto send_router_x = [&]() {  // (called after my own-shard x load: the gather's ports wait on every matmul core's
        // - a row lead's x load behind its ~20 us of router x held the gather back that long: GLM-5.3 ring 640 235.8
        // -> 219.2 us)
        if (args.column == 0) {  // the router's x: the row's first core reads the row's x (row_tiles_per_core row
                                 // tiles, the chip's K slice) a K chunk
            // a round into RX and multicasts it along the row on NOC0 (the NCRISC's W_r^T goes down the columns on
            // NOC1), then sets the round on the row's RX-ready word (from my own source word, router_x_sent_flag_id:
            // the NCRISC re-arms the ready word)
            DeviceZoneScopedN("SE-RTRX");
            constexpr uint32_t router_x_round_bytes =
                router_k_chunk_tiles * router_core_row_tiles *
                moe_block_tiles::kBf16TileBytes;  // (router_core_row_tiles: my row_tiles_per_core rows of every chunk
                                                  // - row tile t of chunk t / row_tiles_per_core)
            volatile tt_l1_ptr uint32_t* router_x_sent_word =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + router_x_sent_flag_id);
            constexpr uint32_t router_k_chunks = router_k_tiles / router_k_chunk_tiles;
            // (router iterations: router_core_row_tiles of the row's rows each)
            constexpr uint32_t router_rounds =
                router_k_chunks * router_iterations;  // (the rounds of every iteration: their counts run on)
            volatile tt_l1_ptr uint32_t* x_ack_word =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + x_acknowledge_flag_id);
            {  // (the row's x is the own shard the row's cores just loaded into x own: read from their L1, not the 2 MB
               // again from DRAM beside the own-x loads and W_r^T - once every row core counted its load on my
               // x_read_local_flag_id word)
                volatile tt_l1_ptr uint32_t* x_read_local_word =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + x_read_local_flag_id);
                while (*x_read_local_word < engine_columns) {
                    invalidate_l1_cache();
                }
                *x_read_local_word = 0;  // (re-armed: one count a row core a call, all in)
            }
            for (uint32_t round = 0; round < router_rounds; ++round) {
                // (round k_chunk of iteration `iteration`)
                const uint32_t k_chunk = round % router_k_chunks, iteration = round / router_k_chunks;
                // (two buffers, alternating over every round of the call - the blocks' one after another: the receivers
                // push a round each, the compute pops; past two rounds of a block the row's acks first)
                const uint32_t router_x_buffer =
                    args.router_x_address + ((block * router_rounds + round) & 1) * router_x_round_bytes;
                if (router_rounds > 2 && round >= 2) {
                    while (*x_ack_word < (round - 1) * engine_columns) {
                        invalidate_l1_cache();
                    }
                }
                DeviceTimestampedData(
                    "XL-A",
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                for (uint32_t row_tile = 0; row_tile < router_core_row_tiles; ++row_tile) {
                    for (uint32_t chunk_k_tile = 0; chunk_k_tile < router_k_chunk_tiles; ++chunk_k_tile) {
                        // (the row's row tile call_row_tile of the call)
                        const uint32_t call_row_tile = iteration * router_core_row_tiles + row_tile;
                        // (K tile k_tile of the chip's slice: own-shard position k_tile / k_step_tiles - its owner
                        // column and x-own slot as x_gather.hpp's XGatherDestinationTables::destination; row tile t:
                        // chunk t / row_tiles_per_core, local row tile t % row_tiles_per_core)
                        const uint32_t k_tile = k_chunk * router_k_chunk_tiles + chunk_k_tile,
                                       position = k_tile / k_step_tiles, family_step = position / 2;
                        (void)family_step;
                        const uint32_t owner_column = (position & 1) ? args.family_1_column(owner_index(position))
                                                                     : args.family_0_column(owner_index(position));
                        const uint32_t owner_steps = args.column_owned_steps(owner_column),
                                       owner_family_1_base = args.column_family_1_base(owner_column);
                        const uint32_t slot =
                            (position & 1) ? owner_family_1_base + owner_slot(position) : owner_slot(position);
                        const uint32_t source_address =
                            args.x_own_address +
                            (((((call_row_tile / row_tiles_per_core) & (LOCAL_XOWN_RING ? 1u : ~0u)) * owner_steps +
                               slot) *
                                  row_tiles_per_core +
                              call_row_tile % row_tiles_per_core) *
                                 k_step_tiles +
                             k_tile % k_step_tiles) *
                                moe_block_tiles::kBf16TileBytes;
                        noc_async_read(
                            get_noc_addr(args.column_noc_x(owner_column), args.row_noc_y, source_address),
                            router_x_buffer +
                                (chunk_k_tile * router_core_row_tiles + row_tile) * moe_block_tiles::kBf16TileBytes,
                            moe_block_tiles::kBf16TileBytes);
                    }
                }
                noc_async_read_barrier();
                DeviceTimestampedData(
                    "XL-R",
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                // (hand-rolled, not kernel_lib's McastArgs pipe: its send() / receive() block, credit a round at a time
                // and pick the sender by round % NUM_SENDERS; here column 0's NCRISC receives its own BRISC's send
                // (router_x_sent_flag_id the source word) and the row acks only past two rounds)
                noc_async_write_multicast_loopback_src(
                    router_x_buffer,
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
                DeviceTimestampedData(
                    "XL-M",
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
            }
            if (router_rounds > 2) {  // (re-arm: every ack landed - the last were waited for)
                noc_semaphore_inc(
                    get_noc_addr(args.phase_words_address + x_acknowledge_flag_id),
                    0u - (router_rounds - 2) * engine_columns);
                noc_async_atomic_barrier();
            }
        }
    };
    const auto x_accessor = TensorAccessor(x_args, x_address, moe_block_tiles::kBf16TileBytes);
    // (one owned step of chunk `chunk` from DRAM x [rows, x_k_tiles])
    auto load_owned_step = [&](uint32_t chunk, uint32_t position) {
        const uint32_t step = step_of(position);
        if (!(is_mine(position) && step * k_step_tiles >= args.x_first_k_tile &&
              step * k_step_tiles < args.x_first_k_tile + args.x_k_tiles)) {
            return;
        }
        for (uint32_t row_tile = 0; row_tile < row_tiles_per_core; ++row_tile) {
            for (uint32_t k_tile = 0; k_tile < k_step_tiles; ++k_tile) {
                noc_async_read(
                    x_accessor.get_noc_addr(
                        global_row_tile(chunk, args.row * row_tiles_per_core + row_tile) * args.x_k_tiles +
                        step * k_step_tiles + k_tile - args.x_first_k_tile),
                    own_address(chunk, position) + (row_tile * k_step_tiles + k_tile) * moe_block_tiles::kBf16TileBytes,
                    moe_block_tiles::kBf16TileBytes);
            }
        }
    };
    if (args.x_k_tiles) {  // (alone) my steps of every chunk from DRAM x [rows, x_k_tiles]: columns x_first_k_tile ..
        DeviceZoneScopedN("SE-XLOAD");
        for (uint32_t chunk = 0; chunk < row_chunks; ++chunk) {
            for (uint32_t position = 0; position < gate_up_k_steps; ++position) {
                load_owned_step(chunk, position);
            }
        }
        noc_async_read_barrier();
    }
    {  // (my own-shard x is loaded: count it on the gather's ports - they send it from here - and let my W load start)
        for (uint32_t port = 0; port < args.ports; ++port) {
            noc_semaphore_inc(get_noc_addr(args.port_noc_x(port), args.port_noc_y(port), args.x_loaded_word), 1);
        }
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
    send_router_x();  // (the router's x after my own x)
    constexpr auto x_family_0_multicast =
        McastArgs<get_named_compile_time_arg_val("x0_ct_offset"), get_named_compile_time_arg_val("x0_rt_offset")>();
    constexpr auto x_family_1_multicast =
        McastArgs<get_named_compile_time_arg_val("x1_ct_offset"), get_named_compile_time_arg_val("x1_rt_offset")>();
    constexpr auto h_multicast =
        McastArgs<get_named_compile_time_arg_val("h_ct_offset"), get_named_compile_time_arg_val("h_rt_offset")>();
    Noc noc;
    auto h_sender = h_multicast.optional_sender(noc);
    auto h_receiver = h_multicast.optional_receiver(noc);
    auto x_family_0_sender = x_family_0_multicast.optional_sender(noc);
    auto x_family_0_receiver = x_family_0_multicast.optional_receiver(noc);
    auto x_family_1_sender = x_family_1_multicast.optional_sender(noc);
    auto x_family_1_receiver = x_family_1_multicast.optional_receiver(noc);
    volatile tt_l1_ptr uint32_t* x_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(x_ready_semaphore_id));
    auto xwall = []() {  // LOCAL PROFILE
        return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    };
    for (uint32_t chunk = 0; chunk < live_chunks; ++chunk) {
        uint32_t x_send_cycles = 0, x_recv_cycles = 0, x_reserve_cycles = 0, x_ready_cycles = 0, x_sends = 0;  // LOCAL
        {
            DeviceZoneScopedN("SE-XROUNDS");
            if constexpr (x_group == 2) {
                // LOCAL EXPERIMENT: a family's x round carries 2 K steps (positions p, p + 2: one owner, adjacent x-own
                // slots); the receivers ack the pair's owner and wait once; x in: >= 4 step slots
                constexpr uint32_t step_tiles = row_tiles_per_core * k_step_tiles;
                constexpr uint32_t x_step_bytes = step_tiles * moe_block_tiles::kBf16TileBytes;
                constexpr uint32_t xin_bytes = get_named_compile_time_arg_val("local_xin_slots") * x_step_bytes;
                static_assert(
                    x_group != 2 || get_named_compile_time_arg_val("local_xin_slots") >= 4, "pairs: x in >= 4 steps");
                ASSERT(steps_per_shard % 4 == 0);  // (whole pairs a (segment, pass): the host's x_group check)
                for (uint32_t shard = 0; shard < shards; ++shard) {
                    for (uint32_t pass = 0; pass < gate_up_passes; ++pass) {
                        for (uint32_t step = 0; step < steps_per_shard; ++step) {
                            const uint32_t position = shard * steps_per_shard + step;
                            const bool first = ((step / 2) % 2) == 0;
                            if (first) {
                                const uint32_t tr = xwall();            // LOCAL PROFILE
                                cb_reserve_back(cb_x, 3 * step_tiles);  // (p, p + 1, p + 2)
                                x_reserve_cycles += xwall() - tr;       // LOCAL PROFILE
                                const uint32_t destination_a = get_write_ptr(cb_x);
                                uint32_t destination_b = destination_a + 2 * x_step_bytes;
                                if (destination_b >= args.x_in_address + xin_bytes) {
                                    destination_b -= xin_bytes;
                                }
                                const uint32_t pair_round =
                                    ((chunk * shards + shard) * gate_up_passes + pass) * (steps_per_shard / 4) +
                                    step / 4;  // (the family's pair rounds, in order)
                                if (is_mine(position)) {
                                    const uint32_t tw = xwall();  // LOCAL PROFILE
                                    if (shard >= x_segments_per_shard) {
                                        noc_semaphore_wait_min(
                                            x_ready,
                                            chunk * (shards - x_segments_per_shard) + shard - x_segments_per_shard + 1);
                                    }
                                    const uint32_t ts = xwall();  // LOCAL PROFILE
                                    x_ready_cycles += ts - tw;    // LOCAL PROFILE
                                    if (position & 1) {
                                        x_family_1_sender->send2(
                                            own_address(chunk, position),
                                            destination_a,
                                            own_address(chunk, position + 2),
                                            destination_b,
                                            x_step_bytes);
                                    } else {
                                        x_family_0_sender->send2(
                                            own_address(chunk, position),
                                            destination_a,
                                            own_address(chunk, position + 2),
                                            destination_b,
                                            x_step_bytes);
                                    }
                                    x_send_cycles += xwall() - ts;  // LOCAL PROFILE
                                    ++x_sends;                      // LOCAL PROFILE
                                } else {
                                    const uint32_t tv = xwall();  // LOCAL PROFILE
                                    if (position & 1) {
                                        x_family_1_receiver->signal_ready(owner_index(position));
                                        x_family_1_receiver->wait_data(pair_round);
                                    } else {
                                        x_family_0_receiver->signal_ready(owner_index(position));
                                        x_family_0_receiver->wait_data(pair_round);
                                    }
                                    x_recv_cycles += xwall() - tv;  // LOCAL PROFILE
                                }
                            } else {
                                cb_reserve_back(cb_x, step_tiles);  // (landed with its pair's first)
                            }
                            cb_push_back(cb_x, step_tiles);
                        }
                    }
                }
            } else if constexpr ((get_named_compile_time_arg_val("local_exp") & 32) != 0) {
                // LOCAL EXPERIMENT: ack the next round (the other family's pipe) before waiting on this one - its
                // owner then finds every ack in when it is through this round (x in: 4 step slots)
                constexpr uint32_t step_tiles = row_tiles_per_core * k_step_tiles;
                constexpr uint32_t x_step_bytes =  // LOCAL PROBE (bit 6): half the bytes a round
                    step_tiles * moe_block_tiles::kBf16TileBytes /
                    (((get_named_compile_time_arg_val("local_exp") & 64) != 0) ? 2 : 1);
                const uint32_t total = shards * gate_up_passes * steps_per_shard;
                auto at = [&](uint32_t i, uint32_t& shard, uint32_t& position, uint32_t& round) {
                    shard = i / (gate_up_passes * steps_per_shard);
                    const uint32_t rest = i % (gate_up_passes * steps_per_shard);
                    const uint32_t pass = rest / steps_per_shard, step = rest % steps_per_shard;
                    position = shard * steps_per_shard + step;
                    round = ((chunk * shards + shard) * gate_up_passes + pass) * (steps_per_shard / 2) + step / 2;
                };
                auto ack = [&](uint32_t position, uint32_t round) {
                    if (!is_mine(position)) {
                        if (position & 1) {
                            x_family_1_receiver->signal_ready(round);
                        } else {
                            x_family_0_receiver->signal_ready(round);
                        }
                    }
                };
                uint32_t shard0, position0, round0;
                at(0, shard0, position0, round0);
                cb_reserve_back(cb_x, step_tiles);
                ack(position0, round0);
                for (uint32_t i = 0; i < total; ++i) {
                    uint32_t shard, position, round;
                    at(i, shard, position, round);
                    const uint32_t tr = xwall();  // LOCAL PROFILE
                    cb_reserve_back(cb_x, (i + 1 < total ? 2 : 1) * step_tiles);
                    x_reserve_cycles += xwall() - tr;  // LOCAL PROFILE
                    const uint32_t x_destination = get_write_ptr(cb_x);
                    if (i + 1 < total) {
                        uint32_t shard1, position1, round1;
                        at(i + 1, shard1, position1, round1);
                        ack(position1, round1);
                    }
                    if (is_mine(position)) {
                        const uint32_t tw = xwall();  // LOCAL PROFILE
                        if (shard >= x_segments_per_shard) {
                            noc_semaphore_wait_min(
                                x_ready, chunk * (shards - x_segments_per_shard) + shard - x_segments_per_shard + 1);
                        }
                        const uint32_t ts = xwall();  // LOCAL PROFILE
                        x_ready_cycles += ts - tw;    // LOCAL PROFILE
                        if (position & 1) {
                            x_family_1_sender->send(own_address(chunk, position), x_destination, x_step_bytes);
                        } else {
                            x_family_0_sender->send(own_address(chunk, position), x_destination, x_step_bytes);
                        }
                        x_send_cycles += xwall() - ts;  // LOCAL PROFILE
                        ++x_sends;                      // LOCAL PROFILE
                    } else {
                        const uint32_t tv = xwall();  // LOCAL PROFILE
                        if (position & 1) {
                            x_family_1_receiver->wait_data(round);
                        } else {
                            x_family_0_receiver->wait_data(round);
                        }
                        x_recv_cycles += xwall() - tv;  // LOCAL PROFILE
                    }
                    cb_push_back(cb_x, step_tiles);
                }
            } else {
                // segment-major: each segment (own first, then as each lands) through every pass before the next
                for (uint32_t shard = 0; shard < shards; ++shard) {
                    for (uint32_t pass = 0; pass < gate_up_passes; ++pass) {
                        for (uint32_t step = 0; step < steps_per_shard; ++step) {
                            // (position; its family position % 2 = step % 2: a block's rounds are even)
                            const uint32_t position = shard * steps_per_shard + step;
                            const uint32_t round =
                                ((chunk * shards + shard) * gate_up_passes + pass) * (steps_per_shard / 2) +
                                step / 2;                 // (the family's)
                            const uint32_t tr = xwall();  // LOCAL PROFILE
                            cb_reserve_back(cb_x, row_tiles_per_core * k_step_tiles);
                            x_reserve_cycles += xwall() - tr;  // LOCAL PROFILE
                            const uint32_t trace_i = (shard * gate_up_passes + pass) * steps_per_shard + step;  // LOCAL
                            const bool trace = chunk == 1 && args.row == 4 && trace_i >= 32 && trace_i < 64;    // LOCAL
                            if (trace) {
                                DeviceTimestampedData("XR-T", (trace_i << 8) | 1);  // LOCAL: reserved (1)
                            }
                            // LOCAL EXPERIMENT: the CB's write slot (the same on every row core: one push sequence;
                            // with 2 slots it is x_in + (position & 1) steps)
                            const uint32_t x_destination = get_write_ptr(cb_x);
                            if (is_mine(position)) {  // (position: segment position / steps_per_shard must be in - my
                                                      // own shard's always are)
                                const uint32_t tw = xwall();  // LOCAL PROFILE
                                if (shard >= x_segments_per_shard) {
                                    // (XREADY counts the peer segments in this order, a chunk's after the last's)
                                    noc_semaphore_wait_min(
                                        x_ready,
                                        chunk * (shards - x_segments_per_shard) + shard - x_segments_per_shard + 1);
                                }
                                constexpr uint32_t x_step_bytes =
                                    row_tiles_per_core * k_step_tiles * moe_block_tiles::kBf16TileBytes;
                                const uint32_t ts = xwall();  // LOCAL PROFILE
                                x_ready_cycles += ts - tw;    // LOCAL PROFILE
                                if (position & 1) {
                                    x_family_1_sender->send(own_address(chunk, position), x_destination, x_step_bytes);
                                } else {
                                    x_family_0_sender->send(own_address(chunk, position), x_destination, x_step_bytes);
                                }
                                x_send_cycles += xwall() - ts;  // LOCAL PROFILE
                                ++x_sends;                      // LOCAL PROFILE
                            } else {
                                const uint32_t tv = xwall();  // LOCAL PROFILE
                                if (position & 1) {
                                    x_family_1_receiver->receive(round);
                                } else {
                                    x_family_0_receiver->receive(round);
                                }
                                x_recv_cycles += xwall() - tv;  // LOCAL PROFILE
                            }
                            if (trace) {
                                DeviceTimestampedData("XR-T", (trace_i << 8) | (is_mine(position) ? 3 : 2));  // LOCAL
                            }
                            cb_push_back(cb_x, row_tiles_per_core * k_step_tiles);
                        }
                    }
                }
            }
        }
        DeviceTimestampedData("XR-SEND", x_send_cycles);         // LOCAL PROFILE
        DeviceTimestampedData("XR-RECV", x_recv_cycles);         // LOCAL PROFILE
        DeviceTimestampedData("XR-RSV", x_reserve_cycles);       // LOCAL PROFILE
        DeviceTimestampedData("XR-XRDY", x_ready_cycles);        // LOCAL PROFILE
        DeviceTimestampedData("XR-NSEND", x_sends);              // LOCAL PROFILE
        DeviceTimestampedData("XR-SACK", local_send_cycles[0]);  // LOCAL PROFILE (all of this core's sends so far)
        DeviceTimestampedData("XR-SMC", local_send_cycles[1]);   // LOCAL PROFILE
        DeviceTimestampedData("XR-SFEN", local_send_cycles[2]);  // LOCAL PROFILE
        local_send_cycles[0] = local_send_cycles[1] = local_send_cycles[2] = 0;  // LOCAL PROFILE
        if constexpr (latent_enabled) {
            // (the latent's all-to-all: once it is packed, +1 on each destination's port word of mine)
            DeviceZoneScopedN("SE-LHAND");
            // (chunk `chunk`'s block; the words count up over the chunks)
            cb_wait_front(latent_cb, (chunk + 1) * latent_pages);
            for (uint32_t destination = 0; destination < args.latent_destinations; ++destination) {
                noc_semaphore_inc(
                    get_noc_addr(args.latent_noc_x(destination), args.latent_noc_y(destination), args.latent_word), 1);
            }
        }
        {  // (its own zone: the hand-offs below are not h exchange)
            DeviceZoneScopedN("SE-HXR");
            // h: every core's h block [row_tiles_per_core][max_column_pairs] into every row core's h-all slot
            // (chunk % 2) as block `column` ([engine_columns][row_tiles_per_core][max_column_pairs]): one kernel_lib
            // rotating round a column; the receivers' readiness ack is the slot's credit
            constexpr uint32_t h_gathered_tiles = engine_columns * row_tiles_per_core * max_column_pairs;
            cb_wait_front(cb_h_local, row_tiles_per_core * max_column_pairs);
            cb_reserve_back(cb_h_gathered, h_gathered_tiles);
            const uint32_t h_slot_address =
                args.h_gathered_address + (shared_expert_h_slots > 1 ? ((chunks_before_block + chunk) & 1) : 0) *
                                              h_gathered_tiles *
                                              moe_block_tiles::kBf16TileBytes;  // (h-all slots: shared_expert_h_slots)
            // LOCAL EXPERIMENT (local_h_all): every core multicasts its block at once - a "ready" count (my slot is
            // free) and an "arrived" count (a block landed) a core, in the ewords at 176 / 192
            constexpr bool h_all = get_named_compile_time_arg_val("local_h_all") != 0;
            if constexpr (h_all) {
                volatile tt_l1_ptr uint32_t* h_ready_word =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + 176);
                volatile tt_l1_ptr uint32_t* h_arrived_word =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + 192);
                const uint32_t base = (chunks_before_block + chunk) * engine_columns;
                // (my slot is free: +1 on every row core's ready count, mine locally)
                noc_semaphore_inc_multicast(
                    get_noc_multicast_addr(
                        args.row_first_noc_x,
                        args.row_noc_y,
                        args.row_last_noc_x,
                        args.row_noc_y,
                        args.phase_words_address + 176),
                    1,
                    engine_columns - 1);
                noc_semaphore_inc(get_noc_addr(args.phase_words_address + 176), 1);
                noc_async_atomic_barrier();
                while (*h_ready_word < base + engine_columns) {
                    invalidate_l1_cache();
                }
                noc_async_write_multicast_loopback_src(
                    args.h_local_address,
                    get_noc_multicast_addr(
                        args.row_first_noc_x,
                        args.row_noc_y,
                        args.row_last_noc_x,
                        args.row_noc_y,
                        h_slot_address +
                            args.column * row_tiles_per_core * max_column_pairs * moe_block_tiles::kBf16TileBytes),
                    row_tiles_per_core * max_column_pairs * moe_block_tiles::kBf16TileBytes,
                    engine_columns);
                noc_async_write_barrier();  // (the block landed everywhere before its count)
                noc_semaphore_inc_multicast(
                    get_noc_multicast_addr(
                        args.row_first_noc_x,
                        args.row_noc_y,
                        args.row_last_noc_x,
                        args.row_noc_y,
                        args.phase_words_address + 192),
                    1,
                    engine_columns - 1);
                noc_semaphore_inc(get_noc_addr(args.phase_words_address + 192), 1);
                noc_async_atomic_barrier();
                while (*h_arrived_word < base + engine_columns) {
                    invalidate_l1_cache();
                }
                cb_push_back(cb_h_gathered, h_gathered_tiles);
            }
            for (uint32_t column = 0; column < engine_columns && !h_all; ++column) {
                if (column == args.column) {
                    h_sender->send(
                        args.h_local_address,
                        h_slot_address +
                            column * row_tiles_per_core * max_column_pairs * moe_block_tiles::kBf16TileBytes,
                        row_tiles_per_core * max_column_pairs * moe_block_tiles::kBf16TileBytes);
                } else {
                    h_receiver->receive(chunk * engine_columns + column);
                }
                cb_push_back(
                    cb_h_gathered,
                    row_tiles_per_core *
                        max_column_pairs);  // (column `column`'s block: the down's first pass starts on its K tiles)
            }
            cb_pop_front(cb_h_local, row_tiles_per_core * max_column_pairs);
        }
        {  // (down + reduce-scatter) each finished sub-block's hand-off: +1 on its port's mailbox word of mine (the
           // words count up over the chunks: the port's targets do), a counter page each. The last
           // deferred_handoffs of a chunk but the last (relay finishes: after the next chunk's gate / up) go after the
           // next chunk's h exchange
            DeviceZoneScopedN("SE-HAND");
            auto hand_off = [&](uint32_t handoff) {
                cb_wait_front(reduce_scatter_final_counter_cb, 1);
                noc_semaphore_inc(
                    get_noc_addr(args.handoff_noc_x(handoff), args.handoff_noc_y(handoff), args.handoff_mailbox_word),
                    1);
                cb_pop_front(reduce_scatter_final_counter_cb, 1);
            };
            if (chunk > 0) {  // (the last chunk's deferred ones)
                for (uint32_t handoff = args.handoffs - args.deferred_handoffs; handoff < args.handoffs; ++handoff) {
                    hand_off(handoff);
                }
            }
            const uint32_t now = chunk + 1 < live_chunks ? args.handoffs - args.deferred_handoffs : args.handoffs;
            for (uint32_t handoff = 0; handoff < now; ++handoff) {
                hand_off(handoff);
            }
        }
    }
    if constexpr (latent_enabled && row_block::BLOCKS > 1) {
        // (row blocks: the latent's whole region popped - the compute pads the skipped chunks - so the next block's
        // packs start at its start, where the ports read them)
        cb_wait_front(latent_cb, row_chunks * latent_pages);
        cb_pop_front(latent_cb, row_chunks * latent_pages);
    }
    chunks_before_block += live_chunks;
    noc_async_atomic_barrier();
    if constexpr (skip_padding_chunks) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + live_chunks_flag_id) =
            0;  // (re-arm: my NCRISC and compute read it)
    }
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const RowDataflowArgs args = read_row_dataflow_args();
    uint32_t chunks_before_block = 0;  // (a launch starts the count)
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, block, chunks_before_block);
        row_block::end(block);
    }
    if constexpr (get_named_compile_time_arg_val("local_h_all") != 0) {  // LOCAL EXPERIMENT: re-arm (every count
                                                                         // landed)
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + 176) = 0;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + 192) = 0;
    }
}
