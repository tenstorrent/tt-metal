// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// shared_expert_column_dataflow: the shared expert's column-direction dataflow on a matmul core (W, outputs)
// Runs on: matmul cores (the shared expert's engine_columns x engine_rows grid), RISCV_1 (NCRISC), NoC 1
// Responsibilities:
//  - router: the column lead reads W_r^T expert tiles from DRAM and multicasts them down the column; pushes the x / W
//    rounds to the compute; writes its partial logits to the router core's HOLD or the port's sub-block (+ counter);
//    then +1 on every port's "router done" word
//  - after its BRISC's x load: reads its W blocks from DRAM (windowed prefetch) and multicasts each down the column
//    into the W slots (CB 1, the W-valid / W-free semaphores)
//  - reduce-scatter: pushes the fabric-landed arrival zones to the compute, credits the ports' zone-free words, writes
//    the final tiles to y in DRAM, frees the final block once the ports read it; latent arrivals counted ->
//    latent_ready_cb
//  - dispatch prep: the compute's rows into the dispatch buffer in DRAM (posted writes, a fence at the end)
// Note: column multicasts on NoC 1, row multicasts (shared_expert_row_dataflow) on NoC 0: same-NoC row and column
//  multicasts stall each other
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/shared_expert.hpp"

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#define LOCAL_HOLD 1  // LOCAL PROFILE (experiment: 0 = no down W hold)
#ifndef LOCAL_W_EARLY
#define LOCAL_W_EARLY 0  // LOCAL EXPERIMENT (1: first W window read under the router phase)
#endif
// Named compile-time args (head_engine_program.cpp engine(), head_named_args.hpp; the engine's three kernels take the
// same list of the shared expert's values)
namespace names = moe_head_named_args;
constexpr uint32_t engine_rows = get_named_compile_time_arg_val(names::kEngineRows);
constexpr uint32_t row_tiles_per_core = get_named_compile_time_arg_val(names::kRowTilesPerCore);
constexpr uint32_t k_step_tiles = get_named_compile_time_arg_val(names::kKStepTiles);
constexpr uint32_t gate_up_k_steps = get_named_compile_time_arg_val(names::kGateUpKSteps);
constexpr uint32_t gate_up_passes = get_named_compile_time_arg_val(names::kGateUpPasses);
constexpr uint32_t row_chunks = get_named_compile_time_arg_val(names::kRowChunks);
constexpr uint32_t down_k_step_tiles = get_named_compile_time_arg_val(names::kDownKStepTiles);
constexpr uint32_t down_k_steps = get_named_compile_time_arg_val(names::kDownKSteps);
constexpr uint32_t down_passes = get_named_compile_time_arg_val(names::kDownPasses);
constexpr uint32_t w_slots = get_named_compile_time_arg_val(names::kWSlots);
constexpr uint32_t w_slot_tiles = get_named_compile_time_arg_val(names::kWSlotTiles);
constexpr uint32_t w_tile_bytes = get_named_compile_time_arg_val(names::kWTileBytes);
// (the W slots' semaphores: slot s's W-valid and W-free semaphore ids, from these on)
constexpr uint32_t w_valid_semaphore_id = get_named_compile_time_arg_val(names::kWValidSemaphoreId);
constexpr uint32_t w_free_semaphore_id = get_named_compile_time_arg_val(names::kWFreeSemaphoreId);
// the router phase (the router cores' logits on the engine; router_iterations of it, 1: one)
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr bool iterating = router_iterations > 1;
constexpr uint32_t router_go_flag_id = get_named_compile_time_arg_val(names::kRouterGoFlagId);
constexpr uint32_t router_depth = get_named_compile_time_arg_val(names::kRouterDepth);
constexpr uint32_t router_k_tiles = get_named_compile_time_arg_val(names::kRouterKTiles);
constexpr uint32_t router_k_chunk_tiles = get_named_compile_time_arg_val(names::kRouterKChunkTiles);
constexpr uint32_t router_core_row_tiles = get_named_compile_time_arg_val(names::kRouterCoreRowTiles);
constexpr uint32_t router_expert_tiles_per_column = get_named_compile_time_arg_val(names::kRouterExpertTilesPerColumn);
constexpr uint32_t router_x_cb = get_named_compile_time_arg_val(names::kRouterXCb);
constexpr uint32_t router_w_cb = get_named_compile_time_arg_val(names::kRouterWCb);
constexpr uint32_t router_out_cb = get_named_compile_time_arg_val(names::kRouterOutCb);
constexpr uint32_t x_acknowledge_flag_id = get_named_compile_time_arg_val(names::kXAcknowledgeFlagId);
constexpr uint32_t w_acknowledge_flag_id = get_named_compile_time_arg_val(names::kWAcknowledgeFlagId);
constexpr uint32_t router_x_ready_flag_id = get_named_compile_time_arg_val(names::kRouterXReadyFlagId);
constexpr uint32_t router_w_ready_flag_id = get_named_compile_time_arg_val(names::kRouterWReadyFlagId);
// 1: the router's buffers overlay the arrival zones: this core's "router done" count goes to the ports
constexpr bool router_done_credit = get_named_compile_time_arg_val(names::kRouterDoneCredit) != 0;
// (iterating, HeadSizing::router_out_deferred: the last iteration's partials from the W stream's loop)
constexpr bool router_out_deferred = iterating && get_named_compile_time_arg_val(names::kRouterOutDeferred) != 0;
// the W ring (one chunk: my W-own a ring of W block slots; 0: no ring)
constexpr uint32_t shared_expert_w_ring_slots = get_named_compile_time_arg_val(names::kSharedExpertWRingSlots);
constexpr bool w_ring = shared_expert_w_ring_slots > 0;
constexpr uint32_t w_ring_slots_divisor = w_ring ? shared_expert_w_ring_slots : 1;  // (never divided by 0)
// the reduce-scatter (the zones, the final rows' form, pass-major scatter passes; 0: none)
constexpr bool reduce_scatter_final_rows = get_named_compile_time_arg_val(names::kReduceScatterFinalRows) != 0;
constexpr uint32_t shared_expert_reduce_scatter_passes =
    get_named_compile_time_arg_val(names::kSharedExpertReduceScatterPasses);
constexpr uint32_t reduce_scatter_passes_divisor =
    shared_expert_reduce_scatter_passes ? shared_expert_reduce_scatter_passes : 1;  // (never divided by 0)
constexpr uint32_t reduce_scatter_arrival_forward_cb =
    get_named_compile_time_arg_val(names::kReduceScatterArrivalForwardCb);
constexpr uint32_t reduce_scatter_arrival_backward_cb =
    get_named_compile_time_arg_val(names::kReduceScatterArrivalBackwardCb);
constexpr uint32_t reduce_scatter_output_forward_cb =
    get_named_compile_time_arg_val(names::kReduceScatterOutputForwardCb);
constexpr uint32_t reduce_scatter_final_free_cb = get_named_compile_time_arg_val(names::kReduceScatterFinalFreeCb);
constexpr uint32_t reduce_scatter_zone_tiles_forward =
    get_named_compile_time_arg_val(names::kReduceScatterZoneTilesForward);
constexpr uint32_t reduce_scatter_zone_tiles_backward =
    get_named_compile_time_arg_val(names::kReduceScatterZoneTilesBackward);
// the latent (K3's all-to-all; 1: on, its CB and its "arrivals counted" CB)
constexpr bool latent_enabled = get_named_compile_time_arg_val(names::kLatentEnabled) != 0;
constexpr uint32_t latent_cb = get_named_compile_time_arg_val(names::kLatentCb);
constexpr uint32_t latent_ready_cb = get_named_compile_time_arg_val(names::kLatentReadyCb);
// the dispatch prep (the compute's rows into the dispatch buffer in DRAM)
constexpr uint32_t dispatch_prep_out_cb = get_named_compile_time_arg_val(names::kDispatchPrepOutCb);
constexpr uint32_t dispatch_prep_full_column_tiles =
    get_named_compile_time_arg_val(names::kDispatchPrepFullColumnTiles);
constexpr uint32_t dispatch_prep_row_bytes = get_named_compile_time_arg_val(names::kDispatchPrepRowBytes);
// a padded forward: the row chunks up to the last with a real row (my BRISC's, in ewords)
constexpr bool skip_padding_chunks = get_named_compile_time_arg_val(names::kSkipPaddingChunks) != 0;
constexpr uint32_t live_chunks_flag_id = get_named_compile_time_arg_val(names::kLiveChunksFlagId);
// (the accessors' positional compile-time args: W, y, then the named offsets' - the dispatch buffer [N S, W]
// row-major, the chip's x shard [rows, H / TP] (DRAM), W_r^T [E, H / TP])
constexpr auto w_args = TensorAccessorArgs<0>();
constexpr auto y_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto dispatch_buffer_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(names::kDispatchPrepAccessorOffset)>();
constexpr auto router_x_args = TensorAccessorArgs<get_named_compile_time_arg_val(names::kRouterAccessorOffset)>();
constexpr auto router_w_args =
    TensorAccessorArgs<router_x_args.next_compile_time_args_offset()>();  // (W_r^T [E, H / TP])
// Circular buffers
constexpr uint32_t cb_w = 1;
constexpr uint32_t w_blocks_per_chunk =
    gate_up_passes * gate_up_k_steps + down_passes * down_k_steps;          // (W blocks a chunk)
constexpr uint32_t down_k_steps_divisor = down_k_steps ? down_k_steps : 1;  // (never divided by 0)
FORCE_INLINE volatile tt_l1_ptr uint32_t* semaphore_word(uint32_t semaphore_id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(semaphore_id));
}
// (a row of an untilized dispatch-prep block: dispatch_prep_full_column_tiles tiles' bf16 columns)
constexpr uint32_t prep_row_bytes = dispatch_prep_full_column_tiles * tt::constants::TILE_WIDTH * sizeof(uint16_t);

using ArgTable = const volatile tt_l1_ptr uint32_t*;
// This kernel's args (head_engine_program.cpp engine(): the core's list, its block of the DRAM table -
// head_workload.cpp head_args_to_dram; common arg 0 is ewords), read once by kernel_main
struct ColumnDataflowArgs {
    uint32_t phase_words_address;  // common [0]: the router-phase words (ewords)
    uint32_t row;                  // [0] my row
    uint32_t column_noc_x;         // [1] my column's NoC x
    uint32_t w_own_offset;         // [2] my W-own region's offset in its DRAM bank (per-bank layout)
    uint32_t w_own_bank;           // [3] the DRAM bank holding it
    // the router logits' args, from [4]: x (not read here), W_r^T, my column's expert tiles (valid count, first), RX
    // (not read here), RW, the row's far NoC x (not read here), the row's x lead (NoC x, y), my column has experts;
    // then per row tile of mine (router_core_row_tiles x router_iterations of them) its destination: (NoC x | y << 16,
    // base, counter)
    uint32_t router_w_address;          // [5]
    uint32_t router_expert_tiles;       // [6]
    uint32_t router_first_expert_tile;  // [7]
    uint32_t router_w_buffer;           // [9] RW
    uint32_t router_x_lead_noc_x;       // [11]
    uint32_t router_x_lead_noc_y;       // [12]
    bool has_router_experts;            // [13]
    ArgTable router_destination_table;  // [14 ..]
    // then the column's pass widths: gate / up [gate_up_passes], down [down_passes]
    ArgTable gate_up_pass_width_table;
    ArgTable down_pass_width_table;
    uint32_t column_top_noc_y;     // then the column's first row's NoC y
    uint32_t column_bottom_noc_y;  // its last row's
    uint32_t w_address;            // W in DRAM
    uint32_t w_own_address;        // my W-own (L1)
    uint32_t w_in_address;         // CB 1 (the W slots)
    uint32_t w_valid_words;        // the W-valid source words (4, 16 B apart)
    uint32_t y_address;            // y (row block 0's)
    ArgTable row_noc_y_table;      // the column's NoC y [engine_rows]
    uint32_t steps_per_shard;      // K steps a shard, the shards, the shard order (own, then arrival) [shards]
    uint32_t shards;
    ArgTable shard_order_table;
    // then the gather's ports: their count, (their "x loaded" word: not read here), (NoC x, y) a port, my x-loaded
    // semaphore id, the "router done" word
    uint32_t ports;
    ArgTable port_table;
    uint32_t x_loaded_semaphore_id;
    uint32_t router_done_word;  // (router_done_credit only)
    // the reduce-scatter's arrivals per direction in zone-slot order (a slot's word: its counter threshold | its zone
    // pages << 16), then the final sub-block to y: its tiles, its first y tile (chunk 0's), its y row stride, its
    // width, the arrival counters' addresses
    uint32_t forward_arrival_slots;
    ArgTable forward_arrival_table;
    uint32_t backward_arrival_slots;
    ArgTable backward_arrival_table;
    uint32_t final_tiles;
    uint32_t final_first_y_tile;
    uint32_t final_y_row_stride;
    uint32_t final_width;
    uint32_t forward_arrival_counter_address;
    uint32_t backward_arrival_counter_address;
    // (row chunks: the counters count up over them - a chunk's thresholds + its index x the arrivals a chunk) then
    // the final sub-block's first y tile of chunks 1 .. [row_chunks - 1], the ports facing my forward / backward
    // upstream (NoC x | y << 16), their zone-free word, my final-block-free counter, the ports reading my final block;
    // reduce_scatter_final_rows: then each (chunk, row tile)'s own first y tile [row_chunks][row_tiles_per_core]
    ArgTable final_chunk_table;
    uint32_t forward_upstream_port;
    uint32_t backward_upstream_port;
    uint32_t zone_free_word;
    uint32_t final_free_counter_address;
    uint32_t final_block_readers;
    // then the latent (latent_enabled only): my rows of it, its sources (each other chip's slice of my rows), their
    // arrival counter
    uint32_t latent_rows;
    uint32_t latent_sources;
    uint32_t latent_counter_address;
    // then the dispatch prep: its units (chunk-major, as many a chunk), the dispatch buffer, per unit (buffer row,
    // column offset, row bytes)
    uint32_t prep_units;
    uint32_t dispatch_buffer_address;
    ArgTable prep_unit_table;

    volatile tt_l1_ptr uint32_t* phase_word(uint32_t offset) const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(phase_words_address + offset);
    }
    uint32_t router_destination_noc_xy(uint32_t call_row_tile) const {
        return router_destination_table[3 * call_row_tile];
    }
    uint32_t router_destination_base(uint32_t call_row_tile) const {
        return router_destination_table[3 * call_row_tile + 1];
    }
    uint32_t router_destination_counter(uint32_t call_row_tile) const {
        return router_destination_table[3 * call_row_tile + 2];
    }
    uint32_t gate_up_pass_width(uint32_t pass) const {
        return gate_up_pass_width_table[pass] & 0xFF;
    }  // (| latent << 8)
    uint32_t down_pass_width(uint32_t pass) const { return down_pass_width_table[pass]; }
    uint32_t row_noc_y(uint32_t row_index) const { return row_noc_y_table[row_index]; }
    uint32_t shard_order(uint32_t rank) const { return shard_order_table[rank]; }
    uint32_t port_noc_x(uint32_t port) const { return port_table[2 * port]; }
    uint32_t port_noc_y(uint32_t port) const { return port_table[2 * port + 1]; }
    uint32_t forward_arrival(uint32_t slot) const { return forward_arrival_table[slot]; }
    uint32_t backward_arrival(uint32_t slot) const { return backward_arrival_table[slot]; }
    uint32_t final_chunk_first_y_tile(uint32_t chunk) const { return final_chunk_table[chunk - 1]; }  // (chunk >= 1)
    uint32_t final_row_first_y_tile(uint32_t chunk, uint32_t row_tile) const {  // (reduce_scatter_final_rows only)
        return final_chunk_table[row_chunks + 4 + chunk * row_tiles_per_core + row_tile];
    }
    uint32_t prep_unit_row(uint32_t unit) const { return prep_unit_table[3 * unit]; }
    uint32_t prep_unit_column_offset(uint32_t unit) const { return prep_unit_table[3 * unit + 1]; }
    uint32_t prep_unit_row_bytes(uint32_t unit) const { return prep_unit_table[3 * unit + 2]; }
};
ColumnDataflowArgs read_column_dataflow_args() {
    ColumnDataflowArgs args;
    args.phase_words_address = moe_block_args::common(0);
    args.row = moe_block_args::arg(0);
    args.column_noc_x = moe_block_args::arg(1);
    args.w_own_offset = moe_block_args::arg(2);
    args.w_own_bank = moe_block_args::arg(3);
    constexpr uint32_t router_at = 4;
    args.router_w_address = moe_block_args::arg(router_at + 1);
    args.router_expert_tiles = moe_block_args::arg(router_at + 2);
    args.router_first_expert_tile = moe_block_args::arg(router_at + 3);
    args.router_w_buffer = moe_block_args::arg(router_at + 5);
    args.router_x_lead_noc_x = moe_block_args::arg(router_at + 7);
    args.router_x_lead_noc_y = moe_block_args::arg(router_at + 8);
    args.has_router_experts = moe_block_args::arg(router_at + 9);
    args.router_destination_table = moe_block_args::arg_pointer(router_at + 10);
    constexpr uint32_t pass_widths_at = router_at + 10 + router_depth * router_core_row_tiles * router_iterations;
    args.gate_up_pass_width_table = moe_block_args::arg_pointer(pass_widths_at);
    args.down_pass_width_table = moe_block_args::arg_pointer(pass_widths_at + gate_up_passes);
    constexpr uint32_t column_at = pass_widths_at + gate_up_passes + down_passes;
    args.column_top_noc_y = moe_block_args::arg(column_at);
    args.column_bottom_noc_y = moe_block_args::arg(column_at + 1);
    args.w_address = moe_block_args::arg(column_at + 2);
    args.w_own_address = moe_block_args::arg(column_at + 3);
    args.w_in_address = moe_block_args::arg(column_at + 4);
    args.w_valid_words = moe_block_args::arg(column_at + 5);
    args.y_address = moe_block_args::arg(column_at + 6);
    constexpr uint32_t row_noc_y_at = column_at + 7;
    args.row_noc_y_table = moe_block_args::arg_pointer(row_noc_y_at);
    args.steps_per_shard = moe_block_args::arg(row_noc_y_at + engine_rows);
    args.shards = moe_block_args::arg(row_noc_y_at + engine_rows + 1);
    args.shard_order_table = moe_block_args::arg_pointer(row_noc_y_at + engine_rows + 2);
    const uint32_t ports_at = row_noc_y_at + engine_rows + 2 + args.shards;  // (past the shard order: the tail)
    args.ports = moe_block_args::arg(ports_at);
    args.port_table = moe_block_args::arg_pointer(ports_at + 2);
    args.x_loaded_semaphore_id = moe_block_args::arg(ports_at + 2 + 2 * args.ports);
    if constexpr (router_done_credit) {
        args.router_done_word = moe_block_args::arg(ports_at + 3 + 2 * args.ports);
    }
    const uint32_t forward_arrivals_at = ports_at + 4 + 2 * args.ports;  // (past the tail)
    args.forward_arrival_slots = moe_block_args::arg(forward_arrivals_at);
    args.forward_arrival_table = moe_block_args::arg_pointer(forward_arrivals_at + 1);
    const uint32_t backward_arrivals_at = forward_arrivals_at + 1 + args.forward_arrival_slots;
    args.backward_arrival_slots = moe_block_args::arg(backward_arrivals_at);
    args.backward_arrival_table = moe_block_args::arg_pointer(backward_arrivals_at + 1);
    const uint32_t final_at = backward_arrivals_at + 1 + args.backward_arrival_slots;
    args.final_tiles = moe_block_args::arg(final_at);
    args.final_first_y_tile = moe_block_args::arg(final_at + 1);
    args.final_y_row_stride = moe_block_args::arg(final_at + 2);
    args.final_width = moe_block_args::arg(final_at + 3);
    args.forward_arrival_counter_address = moe_block_args::arg(final_at + 4);
    args.backward_arrival_counter_address = moe_block_args::arg(final_at + 5);
    const uint32_t final_chunk_at = final_at + 6;
    args.final_chunk_table = moe_block_args::arg_pointer(final_chunk_at);
    args.forward_upstream_port = row_chunks > 1 ? moe_block_args::arg(final_chunk_at + row_chunks - 1) : 0;
    args.backward_upstream_port = row_chunks > 1 ? moe_block_args::arg(final_chunk_at + row_chunks) : 0;
    args.zone_free_word = row_chunks > 1 ? moe_block_args::arg(final_chunk_at + row_chunks + 1) : 0;
    args.final_free_counter_address = row_chunks > 1 ? moe_block_args::arg(final_chunk_at + row_chunks + 2) : 0;
    args.final_block_readers = row_chunks > 1 ? moe_block_args::arg(final_chunk_at + row_chunks + 3) : 0;
    // (reduce_scatter_final_rows: a core's row_tiles_per_core rows straddle owner blocks: each (chunk, row tile)'s own
    // y base)
    constexpr uint32_t final_chunk_args = reduce_scatter_final_rows ? row_chunks + 4 + row_chunks * row_tiles_per_core
                                                                    : (row_chunks > 1 ? row_chunks + 4 : 0);
    const uint32_t latent_at = final_chunk_at + final_chunk_args;
    if constexpr (latent_enabled) {
        args.latent_rows = moe_block_args::arg(latent_at);
        args.latent_sources = moe_block_args::arg(latent_at + 1);
        args.latent_counter_address = moe_block_args::arg(latent_at + 2);
    }
    const uint32_t prep_at = latent_enabled ? final_chunk_at + 3 + final_chunk_args : final_chunk_at + final_chunk_args;
    args.prep_units = moe_block_args::arg(prep_at);
    args.dispatch_buffer_address = moe_block_args::arg(prep_at + 1);
    args.prep_unit_table = moe_block_args::arg_pointer(prep_at + 2);
    return args;
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
// w_rounds_before_block: the W rounds of the earlier blocks - a round's slot (and its W-valid / W-free semaphore) is
// its index over every round of the call, the blocks' one after another (the compute pops cb_w a round at a time; the
// semaphores start at 0 every block)
void process_row_block(const ColumnDataflowArgs& args, uint32_t block, uint32_t& w_rounds_before_block) {
    auto w_slot_of = [&](uint32_t round) { return (w_rounds_before_block + round) % w_slots; };
    const uint32_t y_address = args.y_address + block * row_block::kYStrideBytes;  // (block b's y)
    const uint32_t steps_per_shard = args.steps_per_shard;
    // the column's W stream: W block w of a chunk (gate / up pass w / gate_up_k_steps, step w % gate_up_k_steps; then
    // down) held by row w % engine_rows, multicast down the column into W slot (round % w_slots); every core pushes
    // what lands and credits the slot's next holder. A round's W block (natural index): a gate / up pass's steps in
    // this chip's processing order, then down's
    auto w_block_tiles = [&](uint32_t w_block) {  // (tiles)
        return w_block < gate_up_passes * gate_up_k_steps
                   ? k_step_tiles * args.gate_up_pass_width(w_block / gate_up_k_steps)
                   : down_k_step_tiles *
                         args.down_pass_width((w_block - gate_up_passes * gate_up_k_steps) / down_k_steps_divisor);
    };
    // (a chunk's round -> W block, and my W blocks' offsets in my W-own, tabled once: computed in place, the round's
    // W block (4 runtime divisions - steps_per_shard is a runtime arg) and the offset's walk over my W blocks ran on
    // every pass of the stream's loop below (the prefetch scan, the send's skip, the credit) - ~340 cycles a pass, a W
    // round ~2.7 passes; tabled ~285 (K3 head handshake-only gate / up 48.8 -> 41.1 us, traced head ~-4 us; GLM-5.3
    // -5.6 us))
    static_assert(w_blocks_per_chunk <= 1024, "W rounds a chunk");
    uint16_t round_w_block[w_blocks_per_chunk], my_w_block_offset[w_blocks_per_chunk / engine_rows + 1];
    for (uint32_t round = 0; round < w_blocks_per_chunk; ++round) {
        uint32_t w_block = round;
        if (round < gate_up_passes * gate_up_k_steps) {
            const uint32_t shard_rank = round / (gate_up_passes * steps_per_shard),
                           shard_round = round % (gate_up_passes * steps_per_shard),
                           pass = shard_round / steps_per_shard, step = shard_round % steps_per_shard;
            // (shard-major: shard, pass, step)
            w_block = pass * gate_up_k_steps + args.shard_order(shard_rank) * steps_per_shard + step;
        }
        round_w_block[round] = w_block;
    }
    for (uint32_t my_index = 0, offset = 0; args.row + my_index * engine_rows < w_blocks_per_chunk;
         ++my_index) {  // (my W blocks: row, row + engine_rows, ..)
        my_w_block_offset[my_index] = offset;
        offset += w_block_tiles(args.row + my_index * engine_rows);
    }
    auto w_block_of_round = [&](uint32_t round) -> uint32_t { return round_w_block[round % w_blocks_per_chunk]; };
    const auto y_accessor = TensorAccessor(y_args, y_address, moe_block_tiles::kBf16TileBytes);
    // my W blocks from DRAM, once: my W-own is one contiguous region in one bank (per-bank layout, w_own_offset its
    // offset), read W block by W block in large bursts, every read issued now - the k-th W block's under transaction
    // id min(k, 14) + 1; a W block is sent once its reads landed (the column streams while the weights are still
    // arriving)
    // the router's logits on the engine: the row's first core reads the row's x (row_tiles_per_core row tiles, the
    // chip's K slice) and multicasts it along the row; the column's first core reads the column's W_r^T expert tiles
    // and multicasts them down the column; then the compute's partial logits go to the router cores' HOLD (the main
    // loop below)
    // my partial logits of router iteration `iteration` (the compute's, a few us later) to their router cores' HOLD
    auto send_router_out = [&](uint32_t iteration) {
        cb_wait_front(router_out_cb, router_expert_tiles_per_column * router_core_row_tiles);
        // (row tile `row_tile` of mine: my own owner's block into its router core's HOLD, another owner's straight
        // into the port sub-block it leaves from - (NoC, base, count) a row tile; the count router_expert_tiles
        // tiles, after they landed)
        const uint32_t router_out_address = get_read_ptr(router_out_cb);
        for (uint32_t row_tile = 0; row_tile < router_core_row_tiles; ++row_tile) {
            const uint32_t call_row_tile =
                iteration * router_core_row_tiles + row_tile;  // (my row tile call_row_tile of the call)
            const uint32_t destination_noc_xy = args.router_destination_noc_xy(call_row_tile),
                           destination_noc_x = moe_head_port_words::kNocXyX.get(destination_noc_xy),
                           destination_noc_y = moe_head_port_words::kNocXyY.get(destination_noc_xy);
            const uint32_t destination_base = args.router_destination_base(call_row_tile),
                           destination_counter = args.router_destination_counter(call_row_tile);
            for (uint32_t expert_tile = 0; expert_tile < args.router_expert_tiles; ++expert_tile) {
                noc_async_write(
                    router_out_address +
                        (expert_tile * router_core_row_tiles + row_tile) * moe_block_tiles::kFp32TileBytes,
                    get_noc_addr(
                        destination_noc_x,
                        destination_noc_y,
                        destination_base +
                            (args.router_first_expert_tile + expert_tile) * moe_block_tiles::kFp32TileBytes),
                    moe_block_tiles::kFp32TileBytes);
            }
            noc_async_write_barrier();  // (landed before the count)
            if (args.router_expert_tiles) {
                noc_semaphore_inc(
                    get_noc_addr(destination_noc_x, destination_noc_y, destination_counter), args.router_expert_tiles);
            }
        }
        cb_pop_front(router_out_cb, router_expert_tiles_per_column * router_core_row_tiles);
    };
    {  // (after my core's x load: the DRAM serves the x first - the gather is waiting on it)
        while (*semaphore_word(args.x_loaded_semaphore_id) == 0) {
            invalidate_l1_cache();
        }
    }
    uint32_t live_chunks = row_chunks;
    if constexpr (skip_padding_chunks) {
        // (a padded forward: the row chunks up to the last with a real row - my BRISC's, in ewords)
        volatile tt_l1_ptr uint32_t* live_chunks_word = args.phase_word(live_chunks_flag_id);
        while ((live_chunks = *live_chunks_word) == 0) {
            invalidate_l1_cache();
        }
    }
    // the weights' DRAM reads go in stream order a window ahead of the sends (w_reads_in_flight_max of my W blocks in
    // flight): spread over gate / up at the rate the stream uses them - a burst of all 35 MB at the start starved the
    // gather
    constexpr uint8_t w_read_noc = noc_index;  // (the W DRAM reads: the NCRISC's own NoC)
    constexpr uint32_t w_reads_in_flight_max = 3;
    constexpr uint32_t w_lookahead_rounds =
        6;  // (the window in rounds: K3 head traced 440 -> 397 us at 6, flat over 5-8)
    uint8_t transaction_id_of[w_blocks_per_chunk / engine_rows + 1];  // (a core's W blocks: every engine_rows-th of
                                                                      // the chunk's w_blocks_per_chunk)
    // (prefetch cursor over the first chunk's rounds; W blocks issued; issued unsent)
    uint32_t prefetch_round = 0, w_blocks_issued = 0, w_blocks_pending = 0;
    // (w_ring, one chunk: my W-own a ring of shared_expert_w_ring_slots W block slots - a W block read into slot (its
    // issue index % shared_expert_w_ring_slots) once the W block shared_expert_w_ring_slots before it was sent
    // (multicast flushed); the DRAM region keeps every W block)
    uint8_t ring_slot_of[w_ring ? w_blocks_per_chunk / engine_rows + 1 : 1];
    uint32_t w_blocks_sent = 0;
    // (rounds the prefetch walks: with the ring every chunk reads its W blocks again; else the first chunk's: resident
    // after it)
    uint32_t prefetch_rounds = w_ring ? live_chunks * w_blocks_per_chunk : w_blocks_per_chunk;
    auto w_own_offset_of = [&](uint32_t w_block) {  // (w_block: one of mine)
        return static_cast<uint32_t>(my_w_block_offset[w_block / engine_rows]);
    };
    uint32_t rounds_landed = 0;                           // (rounds landed here - the window's base)
    auto prefetch_w_blocks = [&](uint32_t until_round) {  // (issue my W blocks of rounds < until_round, and the window)
        // (the window in the column's rounds, not my W blocks - a W block only once its round is within
        // w_lookahead_rounds of the stream; 3 of mine in flight on every core put ~30 rounds of the whole grid in the
        // DRAM queues at once, and the first-needed W block landed ~50 us after the burst was issued)
        while (prefetch_round < prefetch_rounds &&
               (prefetch_round < until_round ||
                (w_blocks_pending < w_reads_in_flight_max && prefetch_round < rounds_landed + w_lookahead_rounds))) {
            const uint32_t w_block = w_block_of_round(prefetch_round);
            if (w_block % engine_rows != args.row) {
                ++prefetch_round;
                continue;
            }
            uint32_t ring_tile_offset = 0;  // (w_ring: the block's slot in the ring)
            if constexpr (w_ring) {
                if (w_blocks_issued >= w_blocks_sent + shared_expert_w_ring_slots) {
                    break;  // (its slot still sending)
                }
                ring_tile_offset = (w_blocks_issued % w_ring_slots_divisor) * w_slot_tiles;
                ring_slot_of[w_block / engine_rows] = w_blocks_issued % w_ring_slots_divisor;
            }
            ++prefetch_round;
            const uint32_t transaction_id = (w_blocks_issued++ % 14) + 1, offset = w_own_offset_of(w_block);
            const uint32_t w_own_tile_offset = w_ring ? ring_tile_offset : offset;
            transaction_id_of[w_block / engine_rows] = transaction_id;
            if constexpr ((get_named_compile_time_arg_val("local_w_fast") & 4) != 0) {
                noc_async_writes_flushed();  // (lazy: the ring slot's last send read out before its next read)
            }
            noc_async_read_set_trid(transaction_id, w_read_noc);
            if constexpr ((get_named_compile_time_arg_val("local_exp") & 256) == 0) {  // LOCAL PROBE (bit 8): no W read
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(
                        args.w_own_bank, args.w_address + args.w_own_offset + offset * w_tile_bytes, w_read_noc),
                    args.w_own_address + w_own_tile_offset * w_tile_bytes,
                    w_block_tiles(w_block) * w_tile_bytes,
                    w_read_noc);
            }
            ++w_blocks_pending;
        }
    };
#if LOCAL_W_EARLY
    {
        DeviceZoneScopedN("SE-WEARLY");
        prefetch_w_blocks(0);  // (the first window: lands under the router phase)
    }
#endif
    // LOCAL PROBE (bit 131072): ack round + 1 (round - 1 popped) while waiting for round's x / W, not after it landed
    constexpr bool early_ack = (get_named_compile_time_arg_val("local_exp") & 131072) != 0;
    uint32_t acked_ahead = 0;
    for (uint32_t iteration = 0; iteration < router_iterations;
         ++iteration) {  // (router iterations: my rows iteration x router_core_row_tiles ..)
        {
            // K chunks of router_k_chunk_tiles tiles, at most two rounds, a buffer each (no slot reused: no acks): the
            // row's first core's BRISC multicasts the row's x along the row (NOC0), the column's first core multicasts
            // its W_r^T expert tiles down the column (here, NOC1 - same-NoC row and column multicasts stall each
            // other); a lead reads round k_chunk + 1 while round k_chunk's multicast goes; every core pushes a round
            // once its words say it landed
            DeviceZoneScopedN("SE-RTRLD");
            // (the column's W_r^T lead on row NoC x % engine_rows, not row 0: the NOC1 read responses come back along
            // the lead's row (-y, then -x), and 11 leads on one row shared its links - ~3 us a round's reads vs ~0.6
            // for the x leads, who sit on different rows)
            const uint32_t router_w_lead_noc_y = args.row_noc_y(args.column_noc_x % engine_rows);
            const bool is_router_w_lead = args.router_expert_tiles && args.row == args.column_noc_x % engine_rows;
            const auto router_w_accessor =
                TensorAccessor(router_w_args, args.router_w_address, moe_block_tiles::kBf16TileBytes);
            constexpr uint32_t router_k_chunks = router_k_tiles / router_k_chunk_tiles,
                               router_w_round_bytes = router_expert_tiles_per_column * router_k_chunk_tiles *
                                                      moe_block_tiles::kBf16TileBytes;
            constexpr uint32_t router_rounds =
                router_k_chunks *
                router_iterations;  // (the rounds of every iteration: their counts run on across them)
            // (two buffers: past two rounds a buffer is reused - every receiver acks a round once its compute popped it
            // (its next reserve went through): +1 on the row's x lead and the column's W lead, who wait for all of
            // them)
            bool w_prefetched = false;  // LOCAL PROBE (bit 65536)
            for (uint32_t k_chunk = 0; k_chunk < router_k_chunks; ++k_chunk) {
                const uint32_t round = iteration * router_k_chunks + k_chunk;  // (the round over every iteration)
                cb_reserve_back(router_x_cb, router_k_chunk_tiles * router_core_row_tiles);
                cb_reserve_back(router_w_cb, router_expert_tiles_per_column * router_k_chunk_tiles);
                DeviceTimestampedData(
                    "RX-C",
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                auto send_acks = [&]() {
                    noc_semaphore_inc(
                        get_noc_addr(
                            args.router_x_lead_noc_x,
                            args.router_x_lead_noc_y,
                            args.phase_words_address + x_acknowledge_flag_id),
                        1);
                    if (args.has_router_experts) {
                        noc_semaphore_inc(
                            get_noc_addr(
                                args.column_noc_x,
                                router_w_lead_noc_y,
                                args.phase_words_address + w_acknowledge_flag_id),
                            1);
                    }
                };
                // (round + 1's ack: round - 1 popped from both CBs - round reserved, nothing past round - 1 pushed)
                auto try_ack_ahead = [&]() {
                    if constexpr (early_ack) {
                        if (router_rounds > 2 && round + 1 >= 2 && round + 1 < router_rounds &&
                            acked_ahead != round + 1 &&
                            cb_pages_reservable_at_back(
                                router_x_cb, 2 * router_k_chunk_tiles * router_core_row_tiles) &&
                            cb_pages_reservable_at_back(
                                router_w_cb, 2 * router_expert_tiles_per_column * router_k_chunk_tiles)) {
                            send_acks();
                            acked_ahead = round + 1;
                            DeviceTimestampedData("RX-E", round + 1);  // LOCAL PROFILE
                        }
                    }
                };
                if (router_rounds > 2 && round >= 2 && !(early_ack && acked_ahead == round)) {
                    send_acks();
                }
                if (is_router_w_lead) {  // (the column's first core: the chunk of its expert tiles of W_r^T down the
                                         // column)
                    const uint32_t router_w_buffer_address =
                        args.router_w_buffer +
                        ((block * router_rounds + round) & 1) * router_w_round_bytes;  // (over the call's rounds)
                    // LOCAL PROBE (bit 65536): round + 1's reads issued before this round's multicast when its buffer
                    // is free (round - 1 popped everywhere) - the reads overlap the multicast
                    constexpr bool w_prefetch = (get_named_compile_time_arg_val("local_exp") & 65536) != 0;
                    auto issue_w_reads = [&](uint32_t chunk, uint32_t buffer_address) {
                        noc_async_read_set_trid(15, noc_index);  // LOCAL EXPERIMENT (not the W blocks' 1..14)
                        for (uint32_t expert_tile = 0; expert_tile < args.router_expert_tiles; ++expert_tile) {
                            for (uint32_t chunk_k_tile = 0; chunk_k_tile < router_k_chunk_tiles; ++chunk_k_tile) {
                                noc_async_read(
                                    router_w_accessor.get_noc_addr(
                                        (args.router_first_expert_tile + expert_tile) * router_k_tiles +
                                        chunk * router_k_chunk_tiles + chunk_k_tile),
                                    buffer_address + (expert_tile * router_k_chunk_tiles + chunk_k_tile) *
                                                         moe_block_tiles::kBf16TileBytes,
                                    moe_block_tiles::kBf16TileBytes);
                            }
                        }
                    };
                    DeviceTimestampedData(
                        "RW-A0",
                        *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                            RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                    if (!(w_prefetch && w_prefetched)) {
                        if (router_rounds > 2 && round >= 2) {
                            while (*args.phase_word(w_acknowledge_flag_id) < (round - 1) * engine_rows) {
                                invalidate_l1_cache();
                            }
                        }
                        DeviceTimestampedData(
                            "RW-R0",
                            *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                                RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                        issue_w_reads(k_chunk, router_w_buffer_address);
                        if constexpr ((get_named_compile_time_arg_val("local_exp") & 2097152) != 0) {  // LOCAL PROBE
                            noc_async_read_barrier_with_trid(15, noc_index);
                            issue_w_reads(k_chunk, router_w_buffer_address);  // (2x W_r^T reads, same data)
                        }
                    }
                    w_prefetched = false;
                    noc_async_read_barrier_with_trid(15, noc_index);  // LOCAL EXPERIMENT
                    try_ack_ahead();
                    DeviceTimestampedData(
                        "RW-R1",
                        *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                            RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                    if constexpr (w_prefetch) {
                        invalidate_l1_cache();
                    }
                    if (w_prefetch && k_chunk + 1 < router_k_chunks &&
                        (!(router_rounds > 2 && round + 1 >= 2) ||
                         *args.phase_word(w_acknowledge_flag_id) >= round * engine_rows)) {
                        issue_w_reads(
                            k_chunk + 1,
                            args.router_w_buffer + ((block * router_rounds + round + 1) & 1) * router_w_round_bytes);
                        w_prefetched = true;
                    }
                    // (hand-rolled, not kernel_lib's McastArgs pipe: its send() / receive() block, credit a round at a
                    // time and pick the sender by round % NUM_SENDERS; here the W lead's NCRISC also receives its own
                    // multicast, and each core acks the x and W leads together, only past two rounds)
                    noc_async_write_multicast_loopback_src(
                        router_w_buffer_address,
                        get_noc_multicast_addr(
                            args.column_noc_x,
                            args.column_bottom_noc_y,
                            args.column_noc_x,
                            args.column_top_noc_y,
                            router_w_buffer_address),
                        args.router_expert_tiles * router_k_chunk_tiles * moe_block_tiles::kBf16TileBytes,
                        engine_rows);
                    noc_async_writes_flushed();
                    *args.phase_word(router_w_ready_flag_id) = round + 1;
                    noc_semaphore_set_multicast_loopback_src(
                        (args.phase_words_address + router_w_ready_flag_id),
                        get_noc_multicast_addr(
                            args.column_noc_x,
                            args.column_bottom_noc_y,
                            args.column_noc_x,
                            args.column_top_noc_y,
                            (args.phase_words_address + router_w_ready_flag_id)),
                        engine_rows);
                    DeviceTimestampedData(
                        "RW-M1",
                        *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                            RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                }
                while (*args.phase_word(router_x_ready_flag_id) < round + 1) {
                    invalidate_l1_cache();
                    try_ack_ahead();
                }
                cb_push_back(router_x_cb, router_k_chunk_tiles * router_core_row_tiles);
                DeviceTimestampedData(
                    "RX-X",
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
                while (args.has_router_experts && *args.phase_word(router_w_ready_flag_id) < round + 1) {
                    invalidate_l1_cache();
                    try_ack_ahead();
                }
                cb_push_back(router_w_cb, router_expert_tiles_per_column * router_k_chunk_tiles);
                DeviceTimestampedData(
                    "RX-W",
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L));  // LOCAL PROFILE
            }
            if (iteration + 1 == router_iterations) {
                noc_async_writes_flushed();  // (my sets' source words read: re-arm them)
                *args.phase_word(router_x_ready_flag_id) = 0;  // (re-armed: no more sets come this call - the x lead
                                                               // sets from its own word, router_x_sent_flag_id)
                *args.phase_word(router_w_ready_flag_id) = 0;
                if (router_rounds > 2 && is_router_w_lead) {  // (every ack landed: the last were waited for)
                    noc_semaphore_inc(
                        get_noc_addr(args.phase_words_address + w_acknowledge_flag_id),
                        0u - (router_rounds - 2) * engine_rows);
                    noc_async_atomic_barrier();
                }
            }
        }
        // (router_out_deferred: the last iteration's partials go from the W stream's loop below once router core 0's
        // go came - the W stream starts meanwhile; the go waits on every router core and logits port, ~45 us at 5k)
        if (!(router_out_deferred && iteration + 1 == router_iterations)) {
            DeviceZoneScopedN("SE-RTROUT");
            if (iterating && iteration > 0) {  // (router core 0's go: every router core and logits port of the chip is
                                               // done with iteration - 1)
                while (*args.phase_word(router_go_flag_id) < iteration) {
                    invalidate_l1_cache();
                }
            }
            send_router_out(iteration);
        }
    }  // (router iterations)
    bool router_out_pending = router_out_deferred;  // (the last iteration's partials: from the loop below)
    auto finish_router_phase = [&]() {
        if constexpr (iterating) {
            *args.phase_word(router_go_flag_id) =
                0;  // (re-armed: router core 0's last go came before my last iteration's sends)
        }
        if constexpr (router_done_credit) {
            // my router phase is over - x rows / W_r^T read, the partials out: +1 on every port's "router done" word
            // (the ports credit this chip's arrival zones / tell the latent's senders "started" once every core's is:
            // the router's buffers overlay them - rtr_overlay)
            for (uint32_t port = 0; port < args.ports; ++port) {
                noc_semaphore_inc(get_noc_addr(args.port_noc_x(port), args.port_noc_y(port), args.router_done_word), 1);
            }
        }
    };
    if (!router_out_pending) {
        finish_router_phase();
    }
    const uint32_t w_rounds = live_chunks * w_blocks_per_chunk;  // (W rounds a call)
    // (send, its offset in my W-own, pushed, credited)
    uint32_t send_round = 0, send_offset = 0, pushed_rounds = 0, credited_rounds = w_slots;
    uint32_t slot_reuses[w_slots] = {};  // (a slot's sends past its first: the W-free count it waits for)
    while (send_round < w_rounds && w_block_of_round(send_round) % engine_rows != args.row) {
        ++send_round;  // (skip rounds I do not hold)
    }
    // (down + reduce-scatter) arrivals per direction in zone-slot order: slot i credited (its pages pushed - the
    // word's high half: P, or with compact zones my tiles of its block) once my arrival counter reached its threshold
    // (the low half; 0: nothing comes - a block I hold no tile of); the final sub-block to y
    volatile tt_l1_ptr uint32_t* forward_arrival_counter =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.forward_arrival_counter_address);
    volatile tt_l1_ptr uint32_t* backward_arrival_counter =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.backward_arrival_counter_address);
    const uint32_t forward_arrival_slots = args.forward_arrival_slots,
                   backward_arrival_slots = args.backward_arrival_slots, final_tiles = args.final_tiles,
                   final_width = args.final_width;
    // (forward / backward slots credited; final tiles written to y)
    uint32_t forward_slots_done = 0, backward_slots_done = 0, final_tiles_written = 0;
    const uint32_t final_free_credits =
        reduce_scatter_final_rows ? live_chunks - 1 : (row_chunks > 1 ? live_chunks - 1 : 0);
    // (the thresholds' max; the zone pages my slots take)
    uint32_t forward_threshold_max = 0, backward_threshold_max = 0, forward_zone_pages = 0, backward_zone_pages = 0;
    for (uint32_t slot = 0; slot < forward_arrival_slots; ++slot) {
        const uint32_t arrival = args.forward_arrival(slot);
        const uint32_t threshold = moe_head_reduce_scatter_words::kArrivalThreshold.get(arrival);
        forward_threshold_max = threshold > forward_threshold_max ? threshold : forward_threshold_max;
        forward_zone_pages += moe_head_reduce_scatter_words::kArrivalZonePages.get(arrival);
    }
    for (uint32_t slot = 0; slot < backward_arrival_slots; ++slot) {
        const uint32_t arrival = args.backward_arrival(slot);
        const uint32_t threshold = moe_head_reduce_scatter_words::kArrivalThreshold.get(arrival);
        backward_threshold_max = threshold > backward_threshold_max ? threshold : backward_threshold_max;
        backward_zone_pages += moe_head_reduce_scatter_words::kArrivalZonePages.get(arrival);
    }
    // (zone-free signals sent a direction; final-block-free credits pushed)
    uint32_t forward_zone_free_signals = 0, backward_zone_free_signals = 0, final_free_pushed = 0;
    volatile tt_l1_ptr uint32_t* final_free_counter =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.final_free_counter_address);
    // (latent_enabled: once every other chip's slice of my rows has landed (latent_counter: latent_sources arrivals a
    // chunk), the compute's prep may untilize them)
    volatile tt_l1_ptr uint32_t* latent_counter =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.latent_counter_address);
    const uint32_t latent_chunks =
        !latent_enabled || args.latent_rows == 0 || args.latent_sources == 0 ? 0 : live_chunks;  // (chunks to signal)
    uint32_t latent_chunks_ready = 0;
    const uint32_t prep_units =
        args.prep_units / row_chunks * live_chunks;  // (prep units: chunk-major, as many a chunk)
    const auto dispatch_buffer_accessor =
        TensorAccessor(dispatch_buffer_args, args.dispatch_buffer_address, dispatch_prep_row_bytes);
    // (the last prep unit: the fence's source / rows - mine: nothing else writes them)
    uint32_t fence_source = 0, fence_row = 0, fence_column_offset = 0;
    uint32_t prep_units_written = 0;
    uint32_t lp_iter = 0, lp_final = 0, lp_prep = 0, lp_arr = 0, lp_t = 0;  // LOCAL PROFILE: the loop between my sends
    auto lp_wall = []() { return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    constexpr uint32_t w_fast = get_named_compile_time_arg_val("local_w_fast");  // LOCAL EXPERIMENT
    // LOCAL EXPERIMENT: my W send as a lambda (local_w_fast bit 8: checked with the W push / credit too)
    auto try_send = [&]() {
        if (send_round < w_rounds &&
            (send_round < w_slots || *semaphore_word(w_free_semaphore_id + w_slot_of(send_round)) >=
                                         engine_rows * (slot_reuses[w_slot_of(send_round)] + 1))) {  // my W block:
                                                                                                     // down the column
            if (send_round >= gate_up_passes * gate_up_k_steps && send_round < w_rounds / row_chunks + 24) {
                DeviceTimestampedData("SE-WSC", send_round);  // LOCAL PROFILE: the send's condition held
            }
            const uint32_t w_block = w_block_of_round(send_round), w_tiles = w_block_tiles(w_block),
                           my_index = w_block / engine_rows;  // (my_index: its index among my W blocks)
            send_offset = 0;                                  // (its offset in my W-own: my W blocks before it)
            if constexpr (w_ring) {
                send_offset = ring_slot_of[my_index] * w_slot_tiles;
            } else {
                send_offset = w_own_offset_of(w_block);
            }
            if (send_round < prefetch_rounds) {  // (first chunk, or every chunk with the ring: its reads issued and
                                                 // landed)
                prefetch_w_blocks(send_round + 1);
                if (send_round >= gate_up_passes * gate_up_k_steps &&
                    send_round < w_rounds / row_chunks + 24) {  // LOCAL: + chunk 1's first rounds
                    DeviceZoneScopedN("SE-WRB");                // LOCAL PROFILE
                    noc_async_read_barrier_with_trid(transaction_id_of[my_index], w_read_noc);
                } else {
                    noc_async_read_barrier_with_trid(transaction_id_of[my_index], w_read_noc);
                }
                --w_blocks_pending;
            }
            const uint32_t slot_address = args.w_in_address + w_slot_of(send_round) * w_slot_tiles * w_tile_bytes,
                           w_valid_word = args.w_valid_words + (send_round & 3) * 16;
            if constexpr ((get_named_compile_time_arg_val("local_w_fast") & 4) != 0) {
                noc_async_writes_flushed();  // (lazy: the valid word 4 rounds back read out)
            }
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_valid_word) = send_round + 1;
            // (hand-rolled, not kernel_lib's McastArgs pipe: its send() / receive() block, credit a round at a time and
            // pick the sender by round % NUM_SENDERS; this NCRISC polls in one loop (W prefetch, RS arrivals, y
            // writes), credits w_slots slots ahead, sends block w from row w % engine_rows, rotates the valid word)
            noc_async_write_multicast_loopback_src(
                args.w_own_address + send_offset * w_tile_bytes,
                get_noc_multicast_addr(
                    args.column_noc_x,
                    args.column_bottom_noc_y,
                    args.column_noc_x,
                    args.column_top_noc_y,
                    slot_address),
                ((get_named_compile_time_arg_val("local_exp") & 512) ? 1u : w_tiles) *
                    w_tile_bytes,  // LOCAL PROBE bit 9
                engine_rows,
                (w_fast & 1) != 0);  // LOCAL EXPERIMENT: linked to the valid word's multicast (no flush between)
            if constexpr ((w_fast & 1) == 0) {
                noc_async_writes_flushed();
            }
            noc_semaphore_set_multicast_loopback_src(
                w_valid_word,
                get_noc_multicast_addr(
                    args.column_noc_x,
                    args.column_bottom_noc_y,
                    args.column_noc_x,
                    args.column_top_noc_y,
                    get_semaphore(w_valid_semaphore_id + w_slot_of(send_round))),
                engine_rows);
            if constexpr ((get_named_compile_time_arg_val("local_w_fast") & 4) == 0) {
                noc_async_writes_flushed();
            }
            if (send_round >= gate_up_passes * gate_up_k_steps &&
                send_round < w_rounds / row_chunks + 24) {          // LOCAL: + chunk 1's first rounds
                DeviceTimestampedData("SE-WSEND", send_round);      // LOCAL PROFILE
                DeviceTimestampedData("SE-LPI", lp_iter);           // LOCAL PROFILE
                DeviceTimestampedData("SE-LPP", lp_prep);           // LOCAL PROFILE
                DeviceTimestampedData("SE-LPA", lp_arr);            // LOCAL PROFILE
                DeviceTimestampedData("SE-LPF", lp_final);          // LOCAL PROFILE
                DeviceTimestampedData("SE-LPT", lp_wall() - lp_t);  // LOCAL PROFILE
            }
            if (send_round >= w_slots) {
                ++slot_reuses[w_slot_of(send_round)];
            }
            lp_iter = lp_prep = lp_arr = lp_final = 0;  // LOCAL PROFILE
            lp_t = lp_wall();                           // LOCAL PROFILE
            ++send_round;
            if constexpr (w_ring) {
                ++w_blocks_sent;  // (flushed: its slot may take a later W block)
            }
            while (send_round < w_rounds && w_block_of_round(send_round) % engine_rows != args.row) {
                ++send_round;
            }
        }
    };
    // LOCAL EXPERIMENT: the W push / credit as a lambda (local_w_fast bit 1: also between the loop's other jobs)
    auto service_w = [&]() {
        if constexpr ((get_named_compile_time_arg_val("local_w_fast") & 8) != 0) {
            try_send();
        }
        // (a W round to the compute - the down pass's first held until my partials are out: ro may overlay the
        // regions the down pass writes)
        if (pushed_rounds < w_rounds &&
            !(LOCAL_HOLD && router_out_pending && pushed_rounds >= gate_up_passes * gate_up_k_steps) &&
            (*semaphore_word(w_valid_semaphore_id + w_slot_of(pushed_rounds)) >= pushed_rounds + 1)) {  // W round
                                                                                                        // landed here
            cb_reserve_back(cb_w, w_slot_tiles);
            cb_push_back(cb_w, w_slot_tiles);
            rounds_landed = ++pushed_rounds;
            if (pushed_rounds > gate_up_passes * gate_up_k_steps && pushed_rounds <= w_rounds / row_chunks + 24) {
                DeviceTimestampedData("SE-WPUSH", pushed_rounds);  // LOCAL PROFILE
            }
        }
        if (credited_rounds < w_rounds && credited_rounds < pushed_rounds + w_slots &&
            cb_pages_reservable_at_back(cb_w, w_slot_tiles * (credited_rounds - pushed_rounds + 1))) {  // its slot free
            noc_semaphore_inc(
                get_noc_addr(
                    args.column_noc_x,
                    args.row_noc_y(w_block_of_round(credited_rounds) % engine_rows),
                    get_semaphore(w_free_semaphore_id + w_slot_of(credited_rounds))),
                1);
            if (credited_rounds >= gate_up_passes * gate_up_k_steps &&
                credited_rounds < w_rounds / row_chunks + 24) {      // LOCAL: + chunk 1's first rounds
                DeviceTimestampedData("SE-WCRED", credited_rounds);  // LOCAL PROFILE
            }
            ++credited_rounds;
        }
    };
    while (router_out_pending || send_round < w_rounds || pushed_rounds < w_rounds || credited_rounds < w_rounds ||
           forward_slots_done < live_chunks * forward_arrival_slots ||
           backward_slots_done < live_chunks * backward_arrival_slots ||
           final_tiles_written < live_chunks * final_tiles || final_free_pushed < final_free_credits ||
           latent_chunks_ready < latent_chunks || prep_units_written < prep_units) {
        invalidate_l1_cache();
        if (router_out_pending && *args.phase_word(router_go_flag_id) >= router_iterations - 1) {
            DeviceZoneScopedN("SE-RTROUT");
            send_router_out(router_iterations - 1);
            finish_router_phase();
            router_out_pending = false;
        }
        if (latent_chunks_ready < latent_chunks && *latent_counter >= (latent_chunks_ready + 1) * args.latent_sources) {
            cb_reserve_back(latent_ready_cb, 1);  // (the compute's prep may untilize the arrivals)
            cb_push_back(latent_ready_cb, 1);
            ++latent_chunks_ready;
        }
        ++lp_iter;                       // LOCAL PROFILE
        const uint32_t lp0 = lp_wall();  // LOCAL PROFILE
        if (prep_units_written < prep_units &&
            cb_pages_available_at_front(
                dispatch_prep_out_cb, dispatch_prep_full_column_tiles)) {  // a prep unit's 32 rows to the buffer
            const uint32_t prep_source = get_read_ptr(dispatch_prep_out_cb);
            const uint32_t buffer_row = args.prep_unit_row(prep_units_written) + block * row_block::kDispatchRowStride,
                           column_offset = args.prep_unit_column_offset(prep_units_written),
                           unit_row_bytes = args.prep_unit_row_bytes(prep_units_written);
            // (posted: non-posted DRAM writes on NOC1 - their acks - under the W stream's NOC1 DRAM reads wedged a
            // chip's NOC1, ~1 in 200 calls with the prep in every chunk; landed by the fence at the end:
            // test_posted_fence)
            for (uint32_t i = 0; i < 32; ++i) {
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                    prep_source + i * prep_row_bytes,
                    dispatch_buffer_accessor.get_noc_addr(buffer_row + i) + column_offset,
                    unit_row_bytes);
            }
            noc_async_posted_writes_flushed();  // (the out page may be refilled once they left L1)
            fence_source = prep_source, fence_row = buffer_row, fence_column_offset = column_offset;
            cb_pop_front(dispatch_prep_out_cb, dispatch_prep_full_column_tiles);
            ++prep_units_written;
        }
        if constexpr (w_fast & 2) {
            service_w();
        }
        const uint32_t lp1 = lp_wall();  // LOCAL PROFILE
        lp_prep += lp1 - lp0;            // LOCAL PROFILE
        if (forward_slots_done < live_chunks * forward_arrival_slots) {
            const uint32_t slot = forward_slots_done % forward_arrival_slots,
                           arrival_chunk = forward_slots_done / forward_arrival_slots;
            if (row_chunks > 1 && slot == 0 &&
                arrival_chunk > forward_zone_free_signals) {  // (chunk arrival_chunk's first slot: chunk
                                                              // arrival_chunk - 1's zone all read (popped) - +1 on
                // the zone-free word of the port facing my forward upstream: it credits the upstream's sends)
                if (cb_pages_reservable_at_back(reduce_scatter_arrival_forward_cb, reduce_scatter_zone_tiles_forward)) {
                    // (only a core something lands on signals: one with only "nothing comes" slots runs ahead of
                    // the credit - its signals would count for a slower one's)
                    if (forward_threshold_max) {
                        noc_semaphore_inc(
                            get_noc_addr(
                                moe_head_port_words::kNocXyX.get(args.forward_upstream_port),
                                moe_head_port_words::kNocXyY.get(args.forward_upstream_port),
                                args.zone_free_word),
                            1);
                    }
                    ++forward_zone_free_signals;
                }
            } else {
                const uint32_t arrival = args.forward_arrival(slot),
                               threshold = moe_head_reduce_scatter_words::kArrivalThreshold.get(arrival),
                               zone_pages = moe_head_reduce_scatter_words::kArrivalZonePages.get(arrival);
                if (threshold == 0 || *forward_arrival_counter >= arrival_chunk * forward_threshold_max + threshold) {
                    if (zone_pages) {
                        cb_reserve_back(reduce_scatter_arrival_forward_cb, zone_pages);
                        cb_push_back(reduce_scatter_arrival_forward_cb, zone_pages);
                    }
                    ++forward_slots_done;
                    if ((row_chunks > 1 || row_block::BLOCKS > 1) && slot + 1 == forward_arrival_slots &&
                        reduce_scatter_zone_tiles_forward > forward_zone_pages) {  // (the chunk padded to the whole
                        // zone: the compute pops it all, the next chunk's slots from the zone's start again)
                        cb_reserve_back(
                            reduce_scatter_arrival_forward_cb, reduce_scatter_zone_tiles_forward - forward_zone_pages);
                        cb_push_back(
                            reduce_scatter_arrival_forward_cb, reduce_scatter_zone_tiles_forward - forward_zone_pages);
                    }
                }
            }
        }
        if constexpr (w_fast & 2) {
            service_w();
        }
        if (backward_slots_done < live_chunks * backward_arrival_slots) {
            const uint32_t slot = backward_slots_done % backward_arrival_slots,
                           arrival_chunk = backward_slots_done / backward_arrival_slots;
            if (row_chunks > 1 && slot == 0 && arrival_chunk > backward_zone_free_signals) {
                if (cb_pages_reservable_at_back(
                        reduce_scatter_arrival_backward_cb, reduce_scatter_zone_tiles_backward)) {
                    if (backward_threshold_max) {
                        noc_semaphore_inc(
                            get_noc_addr(
                                moe_head_port_words::kNocXyX.get(args.backward_upstream_port),
                                moe_head_port_words::kNocXyY.get(args.backward_upstream_port),
                                args.zone_free_word),
                            1);
                    }
                    ++backward_zone_free_signals;
                }
            } else {
                const uint32_t arrival = args.backward_arrival(slot),
                               threshold = moe_head_reduce_scatter_words::kArrivalThreshold.get(arrival),
                               zone_pages = moe_head_reduce_scatter_words::kArrivalZonePages.get(arrival);
                if (threshold == 0 || *backward_arrival_counter >= arrival_chunk * backward_threshold_max + threshold) {
                    if (zone_pages) {
                        cb_reserve_back(reduce_scatter_arrival_backward_cb, zone_pages);
                        cb_push_back(reduce_scatter_arrival_backward_cb, zone_pages);
                    }
                    ++backward_slots_done;
                    if ((row_chunks > 1 || row_block::BLOCKS > 1) && slot + 1 == backward_arrival_slots &&
                        reduce_scatter_zone_tiles_backward > backward_zone_pages) {
                        cb_reserve_back(
                            reduce_scatter_arrival_backward_cb,
                            reduce_scatter_zone_tiles_backward - backward_zone_pages);
                        cb_push_back(
                            reduce_scatter_arrival_backward_cb,
                            reduce_scatter_zone_tiles_backward - backward_zone_pages);
                    }
                }
            }
        }
        if constexpr (w_fast & 2) {
            service_w();
        }
        const uint32_t lp2 = lp_wall();  // LOCAL PROFILE
        lp_arr += lp2 - lp1;             // LOCAL PROFILE
        if (final_tiles_written < live_chunks * final_tiles &&
            cb_pages_available_at_front(reduce_scatter_output_forward_cb, 1)) {
            const uint32_t final_chunk = final_tiles_written / final_tiles,
                           final_tile = final_tiles_written % final_tiles;
            uint32_t y_tile;
            if constexpr (reduce_scatter_final_rows) {
                y_tile = args.final_row_first_y_tile(final_chunk, final_tile / final_width) + final_tile % final_width;
            } else if constexpr (shared_expert_reduce_scatter_passes > 0) {
                // (the rows scatter's pass-major sub-block: pass p's final_rows x pass_width tiles after the earlier
                // passes' - widths split_even(final_width, shared_expert_reduce_scatter_passes))
                const uint32_t chunk_first_y_tile =
                    final_chunk == 0 ? args.final_first_y_tile : args.final_chunk_first_y_tile(final_chunk);
                const uint32_t final_rows = final_tiles / final_width,
                               base_pass_width = final_width / reduce_scatter_passes_divisor,
                               wider_passes = final_width % reduce_scatter_passes_divisor;
                uint32_t pass = 0, pass_tile = final_tile, pass_first_column = 0;
                while (pass_tile >= final_rows * (base_pass_width + (pass < wider_passes ? 1 : 0))) {
                    pass_tile -= final_rows * (base_pass_width + (pass < wider_passes ? 1 : 0));
                    pass_first_column += base_pass_width + (pass < wider_passes ? 1 : 0);
                    ++pass;
                }
                const uint32_t pass_width = base_pass_width + (pass < wider_passes ? 1 : 0);
                y_tile = chunk_first_y_tile + (pass_tile / pass_width) * args.final_y_row_stride + pass_first_column +
                         pass_tile % pass_width;
            } else {
                const uint32_t chunk_first_y_tile =
                    final_chunk == 0 ? args.final_first_y_tile : args.final_chunk_first_y_tile(final_chunk);
                y_tile = chunk_first_y_tile + (final_tile / final_width) * args.final_y_row_stride +
                         final_tile % final_width;
            }
            cb_wait_front(reduce_scatter_output_forward_cb, 1);
            noc_async_write(
                get_read_ptr(reduce_scatter_output_forward_cb),
                y_accessor.get_noc_addr(y_tile),
                moe_block_tiles::kBf16TileBytes);
            noc_async_writes_flushed();  // (the page read out: free for the next final tiles - its ack is the kernel
                                         // end's barrier; a barrier a tile serialized ~35 DRAM round trips behind the
                                         // last final tile)
            cb_pop_front(reduce_scatter_output_forward_cb, 1);
            ++final_tiles_written;
        }
        lp_final += lp_wall() - lp2;  // LOCAL PROFILE
        if constexpr (w_fast & 2) {
            service_w();
        }
        if (final_free_pushed < final_free_credits &&
            *final_free_counter >= (final_free_pushed + 1) * args.final_block_readers) {  // (the ports read chunk
            // final_free_pushed's final block: the compute may write it again)
            cb_reserve_back(reduce_scatter_final_free_cb, 1);
            cb_push_back(reduce_scatter_final_free_cb, 1);
            ++final_free_pushed;
        }
        if (prefetch_round < prefetch_rounds) {
            prefetch_w_blocks(0);  // (keep the window full)
        }
        try_send();
        service_w();
    }
    if constexpr (latent_enabled && row_block::BLOCKS > 1) {
        for (; latent_chunks_ready < live_chunks;
             ++latent_chunks_ready) {  // (row blocks: a page a chunk in every block - the compute pops live_chunks -
                                       // fillers past mine)
            cb_reserve_back(latent_ready_cb, 1);
            cb_push_back(latent_ready_cb, 1);
        }
    }
    w_rounds_before_block += w_rounds;
    if (prep_units_written) {  // (the prep's fence: a non-posted rewrite of 4 B in every DRAM bank - the last unit's
                               // rows, one a bank - after the posted writes on the same VC: its ack means they all
                               // landed)
        for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
            noc_async_write(
                fence_source + i * prep_row_bytes,
                dispatch_buffer_accessor.get_noc_addr(fence_row + i) + fence_column_offset,
                4);
        }
    }
    noc_async_write_barrier();
    {  // re-arm my arrival counters (every increment of the call landed: each was waited to its final count)
        if (forward_threshold_max) {
            noc_semaphore_inc(
                get_noc_addr(reinterpret_cast<uint32_t>(forward_arrival_counter)),
                0u - live_chunks * forward_threshold_max);
        }
        if (backward_threshold_max) {
            noc_semaphore_inc(
                get_noc_addr(reinterpret_cast<uint32_t>(backward_arrival_counter)),
                0u - live_chunks * backward_threshold_max);
        }
        if (final_free_credits && args.final_block_readers) {
            noc_semaphore_inc(
                get_noc_addr(reinterpret_cast<uint32_t>(final_free_counter)),
                0u - final_free_credits * args.final_block_readers);
        }
    }
    if (latent_enabled && args.latent_rows && args.latent_sources) {
        noc_semaphore_inc(
            get_noc_addr(reinterpret_cast<uint32_t>(latent_counter)),
            0u - live_chunks * args.latent_sources);  // (re-arm)
    }
    noc_async_atomic_barrier();
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const ColumnDataflowArgs args = read_column_dataflow_args();
    uint32_t w_rounds_before_block = 0;  // (a launch starts the count)
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, block, w_rounds_before_block);
        row_block::end(block);
    }
}
