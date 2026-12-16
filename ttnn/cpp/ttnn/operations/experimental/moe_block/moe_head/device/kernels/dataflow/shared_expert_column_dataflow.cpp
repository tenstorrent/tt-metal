// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// shared_expert_column_dataflow: the shared expert's column-direction dataflow on a matmul core (W, outputs)
// Runs on: matmul cores (the shared expert's engine_columns x engine_rows grid), RISCV_1 (NCRISC), NoC 1
// Responsibilities:
//  - router: the column lead reads W_r^T expert tiles from DRAM and multicasts them down the column; pushes the W
//    rounds to the compute; writes its partial logits to the router core's HOLD or the port's sub-block (+ counter);
//    then +1 on every port's "router done" word
//  - after its BRISC's x load: reads its W blocks from DRAM (windowed prefetch) and multicasts each down the column
//    into the W slots with one ready signal per multicast
//  - reduce-scatter: pushes the fabric-landed arrival zones to the compute, credits the ports' zone-free words, writes
//    the final tiles to y in DRAM, frees the final block once the ports read it; latent arrivals counted ->
//    latent_ready_cb
//  - dispatch prep: the compute's rows into the dispatch buffer in DRAM (posted writes, a fence at the end)
// Note: column multicasts on NoC 1, row multicasts (shared_expert_row_dataflow) on NoC 0: same-NoC row and column
//  multicasts stall each other
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/owner_down.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/paired_down.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/shared_expert.hpp"

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
// Named compile-time args (head_engine_program.cpp engine(), head_named_args.hpp; the engine's three kernels take the
// same list of the shared expert's values)
namespace owner = moe_head_owner;
constexpr bool separate_down = get_named_compile_time_arg_val(owner::separate) != 0;
constexpr bool owner_down = get_named_compile_time_arg_val(owner::enabled) != 0;
namespace pair = moe_head_pair;
constexpr bool paired_down = get_named_compile_time_arg_val(pair::enabled) != 0;
constexpr uint32_t pair_base = get_named_compile_time_arg_val(pair::cb_base);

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
// One arrival count and one credit count per core cover all W slots.
constexpr uint32_t w_valid_semaphore_id = get_named_compile_time_arg_val(names::kWValidSemaphoreId);
constexpr uint32_t w_free_semaphore_id = get_named_compile_time_arg_val(names::kWFreeSemaphoreId);
// the router phase (the router cores' logits on the engine; router_iterations of it, 1: one)
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr bool iterating = router_iterations > 1;
constexpr uint32_t router_go_flag_id = get_named_compile_time_arg_val(names::kRouterGoFlagId);
constexpr uint32_t router_destinations = get_named_compile_time_arg_val(names::kRouterDestinations);
constexpr uint32_t router_k_tiles = get_named_compile_time_arg_val(names::kRouterKTiles);
constexpr bool cache_router_weights = get_named_compile_time_arg_val(names::kCacheRouterWeights) != 0;
constexpr uint32_t router_k_chunk_tiles = get_named_compile_time_arg_val(names::kRouterKChunkTiles);
constexpr uint32_t router_core_row_tiles = get_named_compile_time_arg_val(names::kRouterCoreRowTiles);
constexpr uint32_t router_expert_tiles_per_column = get_named_compile_time_arg_val(names::kRouterExpertTilesPerColumn);
constexpr bool retain_router_weights = get_named_compile_time_arg_val(names::kRetainRouterWeights);
constexpr uint32_t router_w_cb = get_named_compile_time_arg_val(names::kRouterWCb);
constexpr uint32_t router_out_cb = get_named_compile_time_arg_val(names::kRouterOutCb);
constexpr uint32_t w_acknowledge_flag_id = get_named_compile_time_arg_val(names::kWAcknowledgeFlagId);
constexpr uint32_t router_w_ready_flag_id = get_named_compile_time_arg_val(names::kRouterWReadyFlagId);
// 1: the router's buffers overlay the arrival zones: this core's "router done" count goes to the ports
constexpr bool router_done_credit = get_named_compile_time_arg_val(names::kRouterDoneCredit) != 0;
// Separate local and port slots let both iterations publish immediately.
// With shared slots the last send can wait for the credit in the W stream.
constexpr bool buffered_logits = get_named_compile_time_arg_val(names::kBufferedLogits);
constexpr bool router_out_deferred =
    iterating && !buffered_logits && get_named_compile_time_arg_val(names::kRouterOutDeferred) != 0;
// A zero slot count means all local weights fit in L1.
constexpr uint32_t shared_expert_w_ring_slots = get_named_compile_time_arg_val(names::kSharedExpertWRingSlots);
constexpr bool w_ring = shared_expert_w_ring_slots > 0;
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
// row-major and the router weights W_r^T [E, H / TP])
constexpr auto w_args = TensorAccessorArgs<0>();
constexpr auto y_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto dispatch_buffer_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(names::kDispatchPrepAccessorOffset)>();
constexpr auto router_w_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(names::kRouterAccessorOffset)>();  // (W_r^T [E, H / TP])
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
    ArgTable paired = nullptr;
    uint32_t phase_words_address;       // common [0]: the router-phase words (ewords)
    uint32_t weight_row;                // [0] logical row in the weight stream
    uint32_t column_noc_x;              // [1] my column's NoC x
    uint32_t w_own_offset;              // [2] my W-own region's offset in its DRAM bank (per-bank layout)
    uint32_t w_own_bank;                // [3] the DRAM bank holding it
    uint32_t router_w_address;          // [4]
    uint32_t router_expert_tiles;       // [5]
    uint32_t router_first_expert_tile;  // [6]
    ArgTable router_destination_table;  // [7 ..] NoC xy, base and counter per row tile
    // then the column's pass widths: gate / up [gate_up_passes], down [down_passes]
    ArgTable gate_up_pass_width_table;
    ArgTable down_pass_width_table;
    uint32_t column_top_noc_y;     // then the column's first row's NoC y
    uint32_t column_bottom_noc_y;  // its last row's
    uint32_t down_address;
    uint32_t w_address;               // W in DRAM
    uint32_t w_own_address;           // my W-own (L1)
    uint32_t w_in_address;            // CB 1 (the W slots)
    uint32_t w_valid_word;            // source of the W-valid multicast
    uint32_t y_address;               // y (row block 0's)
    ArgTable weight_row_noc_y_table;  // NoC y by logical weight row [engine_rows]
    ArgTable shard_order_table;
    // then the gather's ports: their count, (their "x loaded" word: not read here), (NoC x, y) a port, my x-loaded
    // semaphore id, the "router done" word
    uint32_t ports;
    ArgTable port_table;
    uint32_t x_loaded_semaphore_id;
    uint32_t router_done_word;  // (router_done_credit only)
    // Tiles received per chunk before the final output mapping and counter addresses.
    uint32_t forward_tiles;
    uint32_t backward_tiles;
    uint32_t final_tiles;
    uint32_t final_first_y_tile;
    uint32_t final_y_row_stride;
    uint32_t final_width;
    uint32_t forward_arrival_counter_address;
    uint32_t backward_arrival_counter_address;
    // With multiple chunks, read the first output tile for each subsequent chunk, the ports facing my forward /
    // backward upstream (NoC x | y << 16), their zone-free word, my final-block-free counter, the ports reading my
    // final block; reduce_scatter_final_rows: then each (chunk, row tile)'s own first y tile
    // [row_chunks][row_tiles_per_core]
    ArgTable final_chunk_table;
    uint32_t forward_upstream_port;
    uint32_t backward_upstream_port;
    uint32_t zone_free_word;
    uint32_t final_free_counter_address;
    uint32_t final_block_readers;
    // Remote slices assigned to this worker and their arrival counter.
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
    // (a pass word: width | latent tiles << 8)
    uint32_t gate_up_pass_width(uint32_t pass) const { return gate_up_pass_width_table[pass] & 0xFF; }
    uint32_t down_pass_width(uint32_t pass) const { return down_pass_width_table[pass]; }
    uint32_t weight_row_noc_y(uint32_t row_index) const { return weight_row_noc_y_table[row_index]; }
    uint32_t shard_order(uint32_t rank) const { return shard_order_table[rank]; }
    uint32_t port_noc_x(uint32_t port) const { return port_table[2 * port]; }
    uint32_t port_noc_y(uint32_t port) const { return port_table[2 * port + 1]; }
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
    args.weight_row = moe_block_args::arg(0);
    args.column_noc_x = moe_block_args::arg(1);
    args.w_own_offset = moe_block_args::arg(2);
    args.w_own_bank = moe_block_args::arg(3);
    args.router_w_address = moe_block_args::arg(4);
    args.router_expert_tiles = moe_block_args::arg(5);
    args.router_first_expert_tile = moe_block_args::arg(6);
    constexpr uint32_t destinations_at = 7;
    args.router_destination_table = moe_block_args::arg_pointer(destinations_at);
    constexpr uint32_t pass_widths_at = destinations_at + 3 * router_destinations;
    args.gate_up_pass_width_table = moe_block_args::arg_pointer(pass_widths_at);
    args.down_pass_width_table = moe_block_args::arg_pointer(pass_widths_at + gate_up_passes);
    constexpr uint32_t column_at = pass_widths_at + gate_up_passes + down_passes;
    args.column_top_noc_y = moe_block_args::arg(column_at);
    args.column_bottom_noc_y = moe_block_args::arg(column_at + 1);
    args.w_address = moe_block_args::arg(column_at + 2);
    args.w_own_address = moe_block_args::arg(column_at + 3);
    args.w_in_address = moe_block_args::arg(column_at + 4);
    args.w_valid_word = moe_block_args::arg(column_at + 5);
    args.y_address = moe_block_args::arg(column_at + 6);
    constexpr uint32_t row_noc_y_at = column_at + 7;
    args.weight_row_noc_y_table = moe_block_args::arg_pointer(row_noc_y_at);
    args.shard_order_table = moe_block_args::arg_pointer(row_noc_y_at + engine_rows);
    constexpr uint32_t ports_at = row_noc_y_at + engine_rows + get_named_compile_time_arg_val(names::kKShards);
    args.ports = moe_block_args::arg(ports_at);
    args.port_table = moe_block_args::arg_pointer(ports_at + 2);
    args.x_loaded_semaphore_id = moe_block_args::arg(ports_at + 2 + 2 * args.ports);
    if constexpr (router_done_credit) {
        args.router_done_word = moe_block_args::arg(ports_at + 3 + 2 * args.ports);
    }
    const uint32_t forward_arrivals_at = ports_at + 4 + 2 * args.ports;  // (past the tail)
    args.forward_tiles = moe_block_args::arg(forward_arrivals_at);
    args.backward_tiles = moe_block_args::arg(forward_arrivals_at + 1);
    const uint32_t final_at = forward_arrivals_at + 2;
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
    uint32_t prep_at = final_chunk_at + final_chunk_args;
    if constexpr (latent_enabled) {
        args.latent_sources = moe_block_args::arg(prep_at++);
        args.latent_counter_address = moe_block_args::arg(prep_at++);
    }
    if constexpr (separate_down) {
        args.down_address = moe_block_args::arg(prep_at++);
    }
    if constexpr (paired_down) {
        args.paired = moe_block_args::arg_pointer(prep_at);
        prep_at += 5;
    }
    if constexpr (owner_down) {
        args.paired = moe_block_args::arg_pointer(prep_at++);
    }
    args.prep_units = moe_block_args::arg(prep_at);
    args.dispatch_buffer_address = moe_block_args::arg(prep_at + 1);
    args.prep_unit_table = moe_block_args::arg_pointer(prep_at + 2);
    return args;
}

// One ordered stream per direction. The peer counts tiles across chunks. Publish each
// new prefix once and pad the last push so compute can release the entire zone at once.
template <uint32_t cb, uint32_t zone_tiles>
struct ArrivalStream {
    volatile tt_l1_ptr uint32_t* counter;
    uint32_t tiles;
    uint32_t consumed = 0;
    uint32_t published = 0;
    bool needs_credit = false;

    bool pending(uint32_t chunks) const { return consumed < chunks * tiles; }

    void poll(uint32_t chunks, uint32_t upstream, uint32_t zone_free_word) {
        if (!pending(chunks)) {
            return;
        }
        if (needs_credit) {
            if (!cb_pages_reservable_at_back(cb, zone_tiles)) {
                return;
            }
            noc_semaphore_inc(
                get_noc_addr(
                    moe_head_port_words::kNocXyX.get(upstream),
                    moe_head_port_words::kNocXyY.get(upstream),
                    zone_free_word),
                1);
            needs_credit = false;
        }
        const uint32_t arrived = *counter;
        if (arrived > consumed + published) {
            const bool complete = arrived >= consumed + tiles;
            const uint32_t pages = complete ? zone_tiles : arrived - consumed;
            cb_reserve_back(cb, pages - published);
            cb_push_back(cb, pages - published);
            if (complete) {
                consumed += tiles;
                published = 0;
                needs_credit = true;
            } else {
                published = pages;
            }
        }
    }

    void reset() const {
        if (consumed) {
            noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(counter)), 0u - consumed);
        }
    }
};

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
// The CB and both weight semaphores run continuously across row blocks. WVALID counts every
// multicast in this column. WFREE counts one credit per receiver only for rounds sent by this core.
struct WeightProgress {
    uint32_t rounds = 0;
    uint32_t next_credits = engine_rows;
};

// Send complete down panels as soon as the last gate/up weight has
// reached this column. Consecutive panel leaders follow one another in Y.
static void paired_column(const ColumnDataflowArgs& args) {
    constexpr uint32_t w = pair_base + pair::Weights;
    const uint32_t n = args.paired[0], rank = args.paired[1];

    const uint32_t x = args.column_noc_x, ymin = args.column_top_noc_y, ymax = args.column_bottom_noc_y,
                   next_y = args.paired[4];
    const uint32_t rows = engine_rows;
    const uint32_t turn = get_semaphore(pair::turn), ready = get_semaphore(pair::column_ready);
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);

    constexpr uint32_t blocks = pair::panels;
    const uint32_t tiles = n * pair::panel;
    static_assert(NUM_DRAM_BANKS == pair::banks);
    const uint32_t bytes = tiles * get_tile_size(w);
    const uint32_t addr = get_write_ptr(w) + rank * bytes;
    constexpr uint32_t ahead = 3;
    auto read = [&]() {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(args.paired[2], args.w_address + args.paired[3], noc_index), addr, bytes);
    };
    if (rank < ahead) {
        read();
    }
    for (uint32_t i = 0; i < blocks; i++) {
        cb_reserve_back(w, tiles);
        if (i == rank) {
            noc_async_read_barrier();

            if (i) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(turn), 1);
            }
            noc_async_write_multicast(addr, get_noc_multicast_addr(x, ymax, x, ymin, addr), bytes, rows - 1);
            noc_async_write_barrier();
            *flag = i + 1;
            noc_semaphore_set_multicast(ready, get_noc_multicast_addr(x, ymax, x, ymin, ready), rows - 1);
            noc_async_write_barrier();
            if (i + 1 < blocks) {
                noc_semaphore_inc(get_noc_addr(x, next_y, turn), 1);
            }
        } else {
            noc_semaphore_wait_min(flag, i + 1);
        }
        if (rank < blocks && rank == i + ahead) {
            read();
        }
        cb_push_back(w, tiles);
    }

    noc_async_atomic_barrier();
}

void process_row_block(const ColumnDataflowArgs& args, uint32_t block, WeightProgress& weights) {
    auto w_slot_of = [&](uint32_t round) { return (weights.rounds + round) % w_slots; };
    const uint32_t y_address = args.y_address + block * row_block::kYStrideBytes;  // (block b's y)
    constexpr uint32_t steps_per_shard = get_named_compile_time_arg_val(names::kKStepsPerShard);
    // Row w % engine_rows owns weight block w. The column consumes gate/up steps
    // in the chip's processing order, followed by down steps. Receivers may
    // reserve the following slot while the current multicast is in flight.
    auto w_block_tiles = [&](uint32_t w_block) {  // (tiles)
        return w_block < gate_up_passes * gate_up_k_steps
                   ? k_step_tiles * args.gate_up_pass_width(w_block / gate_up_k_steps)
                   : down_k_step_tiles *
                         args.down_pass_width((w_block - gate_up_passes * gate_up_k_steps) / down_k_steps_divisor);
    };
    // Every receiver returns a credit each round, but only the owner reads
    // and multicasts W. List its rounds once for both prefetch and send.
    static_assert(w_blocks_per_chunk <= 1024, "W rounds a chunk");
    constexpr uint32_t max_owned = (w_blocks_per_chunk + engine_rows - 1) / engine_rows;
    struct WeightRound {
        uint16_t round;  // when the engine consumes it, relative to the chunk
        uint16_t block;  // where it lives in the original weight stream
    };
    WeightRound owned[max_owned];
    // A single-row engine returns all credits to itself. Keep its schedule
    // compact even when the one row owns every weight block.
    constexpr uint32_t credit_period = engine_rows == 1 ? 1 : w_blocks_per_chunk;
    uint8_t credit_y[credit_period];
    uint16_t my_w_block_offset[max_owned];
    uint32_t mapped = 0, owned_count = 0;
    auto append_round = [&](uint32_t block) {
        const uint32_t owner = block % engine_rows;
        credit_y[engine_rows == 1 ? 0 : mapped] = static_cast<uint8_t>(args.weight_row_noc_y(owner));
        if (owner == args.weight_row) {
            owned[owned_count++] = {static_cast<uint16_t>(mapped), static_cast<uint16_t>(block)};
        }
        ++mapped;
    };
    for (uint32_t visit = 0; visit < gate_up_k_steps / steps_per_shard + (owner_down ? 2 : 0); ++visit) {
        const auto [rank, first_pass, stop] = owner::gate_visit(visit, gate_up_passes, owner_down);
        const uint32_t first = args.shard_order(rank) * steps_per_shard;
        for (uint32_t pass = first_pass; pass < stop; ++pass) {
            for (uint32_t step = 0; step < steps_per_shard; ++step) {
                append_round(pass * gate_up_k_steps + first + step);
            }
        }
    }
    while (mapped < w_blocks_per_chunk) {
        append_round(mapped);  // down projection uses natural weight order
    }
    for (uint32_t my_index = 0, offset = 0; args.weight_row + my_index * engine_rows < w_blocks_per_chunk;
         ++my_index) {  // (my W blocks: row, row + engine_rows, ..)
        my_w_block_offset[my_index] = offset;
        offset += w_block_tiles(args.weight_row + my_index * engine_rows);
    }
    // Keep the round absolute for the prefetch window, W slots and credits.
    // A cursor wraps only its local list when it crosses a chunk boundary.
    auto advance_round = [&](uint32_t& index, uint32_t round) {
        uint32_t base = round - owned[index].round;
        if (++index == owned_count) {
            index = 0;
            base += w_blocks_per_chunk;
        }
        return base + owned[index].round;
    };
    // the weights' DRAM reads go in stream order a window ahead of the sends (w_reads_in_flight_max of my W blocks in
    // flight): spread over gate / up at the rate the stream uses them - a burst of all 35 MB at the start starved the
    // gather
    constexpr uint8_t w_read_noc = noc_index;  // (the W DRAM reads: the NCRISC's own NoC)
    constexpr uint32_t w_reads_in_flight_max = 3;
    constexpr uint32_t w_lookahead_rounds =
        6;  // (the window in rounds: K3 head traced 440 -> 397 us at 6, flat over 5-8)
    const uint32_t first_round = owned_count ? owned[0].round : row_chunks * w_blocks_per_chunk;
    // With several chunks, keep the first local blocks and double buffer the rest.
    // The router borrows this storage between row blocks, so each block starts cold.
    constexpr uint32_t double_buffer = 2;
    constexpr uint32_t resident =
        row_chunks > 1 && shared_expert_w_ring_slots > double_buffer ? shared_expert_w_ring_slots - double_buffer : 0;
    constexpr uint32_t stream_slots = w_ring ? shared_expert_w_ring_slots - resident : 1;
    auto needs_read = [](uint32_t round, uint32_t index) { return round < w_blocks_per_chunk || index >= resident; };
    // Both cursors advance on a cache hit. The local index selects a resident block,
    // while the absolute ordinal rotates through the streaming slots and read IDs.
    auto read_id = [](uint32_t ordinal) { return ordinal % 14 + 1; };
    auto ring_offset = [](uint32_t ordinal, uint32_t index) {
        return (index < resident ? index : resident + ordinal % stream_slots) * w_slot_tiles;
    };
    uint32_t read_index = 0, prefetch_round = first_round, w_blocks_issued = 0, w_blocks_sent = 0;
    // The first chunk is always live. Extend the ring's read window once
    // the row processor has reported any trailing padding. Without a ring
    // the first chunk's weights stay resident for all later chunks.
    uint32_t prefetch_rounds = (paired_down || owner_down) ? gate_up_passes * gate_up_k_steps : w_blocks_per_chunk;
    auto w_own_offset_of = [&](uint32_t w_block) {  // (w_block: one of mine)
        return static_cast<uint32_t>(my_w_block_offset[w_block / engine_rows]);
    };
    uint32_t pushed_rounds = 0;  // The most recent W arrivals set the prefetch window.
    // Fill the lookahead window and include any earlier rounds needed by the sender.
    auto prefetch_w_blocks = [&](uint32_t until_round, bool reclaim_router = false) {
        // (the window in the column's rounds, not my W blocks - a W block only once its round is within
        // w_lookahead_rounds of the stream; 3 of mine in flight on every core put ~30 rounds of the whole grid in the
        // DRAM queues at once, and the first-needed W block landed ~50 us after the burst was issued)
        while (prefetch_round < prefetch_rounds &&
               (prefetch_round < until_round || (w_blocks_issued < w_blocks_sent + w_reads_in_flight_max &&
                                                 prefetch_round < pushed_rounds + w_lookahead_rounds))) {
            if (w_ring && w_blocks_issued >= w_blocks_sent + stream_slots) {
                break;  // The next ring slot is still in use by a multicast.
            }
            const uint32_t w_block = owned[read_index].block;
            const uint32_t offset = w_own_offset_of(w_block);
            const uint32_t w_own_tile_offset = w_ring ? ring_offset(w_blocks_issued, read_index) : offset;
            const uint32_t bytes = w_block_tiles(w_block) * w_tile_bytes;
            if (retain_router_weights && reclaim_router) {
                // The final router traversal frees the W storage in increasing page order.
                // Wait only for the prefix this read can overwrite. The full traversal
                // still gates incoming multicasts, which can overlap the remaining pages.
                constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
                constexpr uint32_t pages = router_expert_tiles_per_column * router_k_tiles;
                const uint32_t end = w_own_tile_offset * w_tile_bytes + bytes;
                cb_reserve_back(router_w_cb, std::min(pages, (end + tile_bytes - 1) / tile_bytes));
            }
            if (needs_read(prefetch_round, read_index)) {
                const uint32_t base = separate_down && w_block >= gate_up_passes * gate_up_k_steps
                                          ? args.down_address
                                          : args.w_address + args.w_own_offset;
                noc_async_read_set_trid(read_id(w_blocks_issued), w_read_noc);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(args.w_own_bank, base + offset * w_tile_bytes, w_read_noc),
                    args.w_own_address + w_own_tile_offset * w_tile_bytes,
                    bytes,
                    w_read_noc);
            }
            ++w_blocks_issued;
            prefetch_round = advance_round(read_index, prefetch_round);
        }
    };
    const auto y_accessor = TensorAccessor(y_args, y_address, moe_block_tiles::kBf16TileBytes);
    // Router and shared-expert weights use the same column in consecutive phases.
    // Link the payload to its ready word so receivers see the data first. Keep
    // the source word separate from the sender's own loopback notification.
    auto multicast_weights =
        [&](uint32_t source, uint32_t destination, uint32_t bytes, uint32_t ready, uint32_t round)
            __attribute__((always_inline)) {
                auto column = [&](uint32_t address) {
                    return get_noc_multicast_addr(
                        args.column_noc_x, args.column_bottom_noc_y, args.column_noc_x, args.column_top_noc_y, address);
                };
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.w_valid_word) = round + 1;
                noc_async_write_multicast_loopback_src(
                    source, column(destination), bytes, engine_rows, /*linked=*/true);
                noc_semaphore_set_multicast_loopback_src(args.w_valid_word, column(ready), engine_rows);
            };
    // Publish the local partial logits to the owner or to the fabric port serving it.
    auto send_router_out = [&](uint32_t iteration) {
        constexpr uint32_t pages = router_expert_tiles_per_column * router_core_row_tiles;
        constexpr uint32_t row_bytes = router_expert_tiles_per_column * moe_block_tiles::kFp32TileBytes;
        cb_wait_front(router_out_cb, pages);
        if (args.router_expert_tiles) {
            const uint32_t source = get_read_ptr(router_out_cb);
            const uint32_t offset = args.router_first_expert_tile * moe_block_tiles::kFp32TileBytes;
            const uint32_t bytes = args.router_expert_tiles * moe_block_tiles::kFp32TileBytes;
            // A trimmed engine sends an extra copy to each omitted, masked
            // router row. A zero counter marks a core with no extra destination.
            constexpr bool trimmed = router_destinations > router_core_row_tiles * router_iterations;
            static_assert(
                !trimmed || (router_core_row_tiles == 1 && router_iterations == 1 && router_destinations == 2));
            const uint32_t count = trimmed && args.router_destination_counter(1) ? 2 : router_core_row_tiles;
            uint64_t counters[trimmed ? 2 : router_core_row_tiles];
            // Rotate the first destination so adjacent columns can start on different ports.
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t row = (args.column_noc_x + i) % router_core_row_tiles;
                const uint32_t index = trimmed ? i : iteration * router_core_row_tiles + row;
                const uint32_t xy = args.router_destination_noc_xy(index);
                const uint32_t x = moe_head_port_words::kNocXyX.get(xy);
                const uint32_t y = moe_head_port_words::kNocXyY.get(xy);
                // Even a narrow final column reserves a full row in the CB.
                noc_async_write(
                    source + row * row_bytes, get_noc_addr(x, y, args.router_destination_base(index) + offset), bytes);
                counters[i] = get_noc_addr(x, y, args.router_destination_counter(index));
            }
            // Wait once for the entire iteration before publishing any row.
            noc_async_write_barrier();
            for (uint32_t i = 0; i < count; ++i) {
                noc_semaphore_inc(counters[i], args.router_expert_tiles);
            }
        }
        cb_pop_front(router_out_cb, pages);
    };
    // With resident router weights every receiver can release the first
    // shared slot as soon as the router has popped the last K chunk. Let
    // the first owner multicast W before sending its own partial logits.
    constexpr bool early_credit = retain_router_weights && !iterating;
    const bool weights_first = early_credit && first_round == 0;
    const bool defer_logits = router_out_deferred || weights_first;
    for (uint32_t iteration = 0; iteration < router_iterations;
         ++iteration) {  // (router iterations: my rows iteration x router_core_row_tiles ..)
        {
            // The row processor supplies X independently. Only streamed weights require
            // fresh multicasts and receiver credits after the first iteration.
            DeviceZoneScopedN("SE-RTRLD");
            // The router uses the same logical row numbering as the shared weights.
            // Its lead advances one logical row per NoC column.
            const uint32_t router_w_lead_noc_y = args.weight_row_noc_y(args.column_noc_x % engine_rows);
            const bool is_router_w_lead =
                args.router_expert_tiles && args.weight_row == args.column_noc_x % engine_rows;
            const auto router_w_accessor =
                TensorAccessor(router_w_args, args.router_w_address, moe_block_tiles::kBf16TileBytes);
            constexpr uint32_t router_k_chunks = router_k_tiles / router_k_chunk_tiles,
                               router_w_round_bytes = router_expert_tiles_per_column * router_k_chunk_tiles *
                                                      moe_block_tiles::kBf16TileBytes;
            constexpr uint32_t router_rounds =
                router_k_chunks *
                router_iterations;  // (the rounds of every iteration: their counts run on across them)
            // Use one read transaction ID per chunk (zero is the default). A smaller arena, or more chunks
            // than IDs, requires streaming into the receiver slots after their credits arrive.
            constexpr bool prefetch = cache_router_weights && router_k_chunks <= NOC_MAX_TRANSACTION_ID;
            auto read_weights = [&](uint32_t k_chunk, uint32_t destination) {
                for (uint32_t expert_tile = 0; expert_tile < args.router_expert_tiles; ++expert_tile) {
                    for (uint32_t chunk_k_tile = 0; chunk_k_tile < router_k_chunk_tiles; ++chunk_k_tile) {
                        noc_async_read(
                            router_w_accessor.get_noc_addr(
                                (args.router_first_expert_tile + expert_tile) * router_k_tiles +
                                k_chunk * router_k_chunk_tiles + chunk_k_tile),
                            destination +
                                (expert_tile * router_k_chunk_tiles + chunk_k_tile) * moe_block_tiles::kBf16TileBytes,
                            moe_block_tiles::kBf16TileBytes);
                    }
                }
            };
            // Give the first X step a head start on DRAM. In this layout the first
            // router round can run before the row finishes loading the other steps.
            constexpr bool stagger = get_named_compile_time_arg_val(names::kRouterXByStep);
            auto prefetch_weights = [&](uint32_t k_chunk) {
                noc_async_read_set_trid(k_chunk + 1);
                read_weights(k_chunk, args.w_own_address + k_chunk * router_w_round_bytes);
                noc_async_read_set_trid(0);
            };
            if (prefetch && is_router_w_lead && iteration == 0) {
                for (uint32_t k_chunk = 0; k_chunk < (stagger ? 1 : router_k_chunks); ++k_chunk) {
                    prefetch_weights(k_chunk);
                }
            }
            const uint32_t chunks_to_send = retain_router_weights && iteration ? 0 : router_k_chunks;
            for (uint32_t k_chunk = 0; k_chunk < chunks_to_send; ++k_chunk) {
                const uint32_t round = iteration * router_k_chunks + k_chunk;
                cb_reserve_back(router_w_cb, router_expert_tiles_per_column * router_k_chunk_tiles);
                if (!retain_router_weights && round >= 2 && args.router_expert_tiles) {
                    noc_semaphore_inc(
                        get_noc_addr(
                            args.column_noc_x, router_w_lead_noc_y, args.phase_words_address + w_acknowledge_flag_id),
                        1);
                    if (is_router_w_lead) {
                        noc_semaphore_wait_min(args.phase_word(w_acknowledge_flag_id), (round - 1) * engine_rows);
                    }
                }
                if (is_router_w_lead) {
                    const uint32_t router_w_buffer_address = get_write_ptr(router_w_cb);
                    uint32_t router_source = router_w_buffer_address;
                    if constexpr (prefetch) {
                        router_source = args.w_own_address + k_chunk * router_w_round_bytes;
                        if (iteration == 0) {
                            noc_async_read_barrier_with_trid(k_chunk + 1);
                        }
                    } else {
                        read_weights(k_chunk, router_source);
                        noc_async_read_barrier();
                    }
                    multicast_weights(
                        router_source,
                        router_w_buffer_address,
                        args.router_expert_tiles * router_k_chunk_tiles * moe_block_tiles::kBf16TileBytes,
                        args.phase_words_address + router_w_ready_flag_id,
                        round);
                    if (stagger && prefetch && iteration == 0 && k_chunk + 1 < router_k_chunks) {
                        prefetch_weights(k_chunk + 1);
                    }
                }
                // The sender waits for its own notification before reusing the source word.
                while (args.router_expert_tiles && *args.phase_word(router_w_ready_flag_id) < round + 1) {
                    invalidate_l1_cache();
                }
                cb_push_back(router_w_cb, router_expert_tiles_per_column * router_k_chunk_tiles);
            }
            if constexpr (retain_router_weights) {
                // The full K slice occupies one CB traversal. Republish the same pages
                // after each traversal, then reclaim the storage for the W stream.
                constexpr uint32_t pages = router_expert_tiles_per_column * router_k_tiles;
                // Short columns finish the router first. Keep their shared reads out of the way
                // of the longer columns. Only the first sender in each full column gets a head
                // start on the single iteration path. Later iterations reuse resident weights.
                const bool start_column =
                    first_round == 0 && args.router_expert_tiles == router_expert_tiles_per_column;
                if ((iterating || start_column) && iteration + 1 == router_iterations) {
                    prefetch_w_blocks(0, /*reclaim_router=*/true);
                }
                cb_reserve_back(router_w_cb, pages);
                if (iteration + 1 < router_iterations) {
                    cb_push_back(router_w_cb, pages);
                }
            }
            if (iteration + 1 == router_iterations) {
                noc_async_writes_flushed();
                *args.phase_word(router_w_ready_flag_id) = 0;
                if (!retain_router_weights && router_rounds > 2 &&
                    is_router_w_lead) {  // (every ack landed: the last were waited for)
                    noc_semaphore_inc(
                        get_noc_addr(args.phase_words_address + w_acknowledge_flag_id),
                        0u - (router_rounds - 2) * engine_rows);
                    noc_async_atomic_barrier();
                }
            }
        }
        if constexpr (early_credit) {
            cb_reserve_back(cb_w, w_slot_tiles);
            noc_semaphore_inc(get_noc_addr(args.column_noc_x, credit_y[0], get_semaphore(w_free_semaphore_id)), 1);
        }
        if (!(defer_logits && iteration + 1 == router_iterations)) {
            DeviceZoneScopedN("SE-RTROUT");
            if (iterating && !buffered_logits && iteration > 0) {
                while (*args.phase_word(router_go_flag_id) < iteration) {
                    invalidate_l1_cache();
                }
            }
            send_router_out(iteration);
        }
    }  // (router iterations)
    bool router_out_pending = defer_logits;  // (the last iteration's partials: from the loop below)
    auto finish_router_phase = [&]() {
        if constexpr (iterating && !buffered_logits) {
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
    {  // (after my core's x load: the DRAM serves the x first - the gather is waiting on it)
        while (*semaphore_word(args.x_loaded_semaphore_id) < block + 1) {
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
    const uint32_t w_rounds =
        (paired_down || owner_down) ? gate_up_passes * gate_up_k_steps : live_chunks * w_blocks_per_chunk;
    if constexpr (w_ring) {
        prefetch_rounds = w_rounds;
    }
    uint32_t send_index = 0, send_round = first_round, credited_rounds = early_credit ? 1 : 0;
    ArrivalStream<reduce_scatter_arrival_forward_cb, reduce_scatter_zone_tiles_forward> forward{
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.forward_arrival_counter_address), args.forward_tiles};
    ArrivalStream<reduce_scatter_arrival_backward_cb, reduce_scatter_zone_tiles_backward> backward{
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.backward_arrival_counter_address), args.backward_tiles};
    const uint32_t final_tiles = args.final_tiles, final_width = args.final_width;
    const uint32_t final_free_credits =
        reduce_scatter_final_rows ? live_chunks - 1 : (row_chunks > 1 ? live_chunks - 1 : 0);
    uint32_t final_tiles_written = 0, final_free_pushed = 0;
    volatile tt_l1_ptr uint32_t* final_free_counter =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.final_free_counter_address);
    // (latent_enabled: once every other chip's slice of my rows has landed (latent_counter: latent_sources arrivals a
    // chunk), the compute's prep may untilize them)
    volatile tt_l1_ptr uint32_t* latent_counter =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.latent_counter_address);
    const uint32_t latent_chunks = !latent_enabled || args.latent_sources == 0 ? 0 : live_chunks;  // (chunks to signal)
    uint32_t latent_chunks_ready = 0;
    const uint32_t prep_units =
        args.prep_units / row_chunks * live_chunks;  // (prep units: chunk-major, as many a chunk)
    const auto dispatch_buffer_accessor =
        TensorAccessor(dispatch_buffer_args, args.dispatch_buffer_address, dispatch_prep_row_bytes);
    // (the last prep unit: the fence's source / rows - mine: nothing else writes them)
    uint32_t fence_source = 0, fence_row = 0, fence_column_offset = 0;
    // (y's fence: each bank's last y tile - its NoC address, and its first word in the words region past the W-valid
    // word, 16 B a bank - rewritten non-posted at the end, on the posted writes' VC: its ack means the bank's posted y
    // writes all landed)
    uint64_t y_fence_address[NUM_DRAM_BANKS] = {};
    static_assert(64 + NUM_DRAM_BANKS * 16 <= 256, "y's fence words: the words region (head_sizing.cpp)");
    const uint32_t y_fence_words = args.w_valid_word + 64;
    uint32_t prep_units_written = 0;
    constexpr uint32_t first_down_round = gate_up_passes * gate_up_k_steps;
    auto service_outputs = [&]() {
        if (latent_chunks_ready < latent_chunks && *latent_counter >= (latent_chunks_ready + 1) * args.latent_sources) {
            cb_reserve_back(latent_ready_cb, 1);  // (the compute's prep may untilize the arrivals)
            cb_push_back(latent_ready_cb, 1);
            ++latent_chunks_ready;
        }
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
        if constexpr (paired_down || owner_down) {
            return;
        }
        forward.poll(live_chunks, args.forward_upstream_port, args.zone_free_word);
        backward.poll(live_chunks, args.backward_upstream_port, args.zone_free_word);
        auto output_tile = [&](uint32_t index) {
            const uint32_t final_chunk = index / final_tiles, final_tile = index % final_tiles;
            uint32_t row, column;
            if constexpr (shared_expert_reduce_scatter_passes > 0) {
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
                row = pass_tile / pass_width;
                column = pass_first_column + pass_tile % pass_width;
            } else {
                row = final_tile / final_width;
                column = final_tile % final_width;
            }
            if constexpr (reduce_scatter_final_rows) {
                return args.final_row_first_y_tile(final_chunk, row) + column;
            } else {
                const uint32_t chunk_first_y_tile =
                    final_chunk == 0 ? args.final_first_y_tile : args.final_chunk_first_y_tile(final_chunk);
                return chunk_first_y_tile + row * args.final_y_row_stride + column;
            }
        };
        constexpr uint32_t output_cb = reduce_scatter_output_forward_cb;
        if (final_tiles_written < live_chunks * final_tiles && cb_pages_available_at_front(output_cb, 1)) {
            // Drain the contiguous pages already packed. Waiting for a full batch here can
            // stall the arrival and weight traffic serviced by this same loop.
            constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
            const auto& output = get_local_cb_interface(output_cb);
            const uint32_t until_wrap = (output.fifo_limit - output.fifo_rd_ptr) / tile_bytes;
            uint32_t pages = 1;
            while (pages < until_wrap && cb_pages_available_at_front(output_cb, pages + 1)) {
                ++pages;
            }
            cb_wait_front(output_cb, pages);
            const uint32_t source = get_read_ptr(output_cb);
            invalidate_l1_cache();
            for (uint32_t page = 0; page < pages; ++page) {
                const uint32_t y_tile = output_tile(final_tiles_written + page);
                // Non-posted DRAM acknowledgments can deadlock with weight multicasts on NoC1.
                // Preserve the last address and first word per bank for the final write fence.
                const uint32_t y_source = source + page * tile_bytes;
                const uint64_t y_noc_address = y_accessor.get_noc_addr(y_tile);
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(y_source, y_noc_address, tile_bytes);
                const uint32_t y_bank = y_tile % NUM_DRAM_BANKS;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(y_fence_words + y_bank * 16) =
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(y_source);
                y_fence_address[y_bank] = y_noc_address;
            }
            // All sources must have left L1 before the packer can reuse this span.
            noc_async_posted_writes_flushed();
            cb_pop_front(output_cb, pages);
            final_tiles_written += pages;
        }
        if (final_free_pushed < final_free_credits &&
            *final_free_counter >= (final_free_pushed + 1) * args.final_block_readers) {  // (the ports read chunk
            // final_free_pushed's final block: the compute may write it again)
            cb_reserve_back(reduce_scatter_final_free_cb, 1);
            cb_push_back(reduce_scatter_final_free_cb, 1);
            ++final_free_pushed;
        }
    };

    // There are no outputs to service before the first down projection.
    // Keep polling during later gate/up projections because the previous
    // chunk can still have a relay waiting for its input.
    while (router_out_pending || send_round < w_rounds || pushed_rounds < w_rounds || credited_rounds < w_rounds ||
           (!paired_down && !owner_down &&
            (forward.pending(live_chunks) || backward.pending(live_chunks) ||
             final_tiles_written < live_chunks * final_tiles || final_free_pushed < final_free_credits ||
             latent_chunks_ready < latent_chunks || prep_units_written < prep_units))) {
        invalidate_l1_cache();
        if (router_out_pending &&
            (iterating ? *args.phase_word(router_go_flag_id) >= router_iterations - 1 : send_round > 0)) {
            DeviceZoneScopedN("SE-RTROUT");
            send_router_out(router_iterations - 1);
            finish_router_phase();
            router_out_pending = false;
        }
        if (prefetch_round < prefetch_rounds) {
            prefetch_w_blocks(0);  // (keep the window full)
        }
        // A round needs one credit from every receiver, including the previous sender.
        // That sender advances only after the whole column has acknowledged its multicast.
        if (send_round < w_rounds && *semaphore_word(w_free_semaphore_id) >= weights.next_credits) {
            const uint32_t w_block = owned[send_index].block, w_tiles = w_block_tiles(w_block);
            if (send_round < prefetch_rounds) {
                prefetch_w_blocks(send_round + 1);
                if (needs_read(send_round, send_index)) {
                    noc_async_read_barrier_with_trid(read_id(w_blocks_sent), w_read_noc);
                }
            }
            const uint32_t send_offset = w_ring ? ring_offset(w_blocks_sent, send_index) : w_own_offset_of(w_block);
            const uint32_t slot_address = args.w_in_address + w_slot_of(send_round) * w_slot_tiles * w_tile_bytes;
            multicast_weights(
                args.w_own_address + send_offset * w_tile_bytes,
                slot_address,
                w_tiles * w_tile_bytes,
                get_semaphore(w_valid_semaphore_id),
                weights.rounds + send_round);
            noc_async_write_barrier();  // Keep path reservations on the same column disjoint.
            send_round = advance_round(send_index, send_round);
            ++w_blocks_sent;
            weights.next_credits += engine_rows;
        }
        // A single iteration may reuse the logits area for H or latent.
        // Publish no weights on the first owner until its logits have left.
        // With several iterations only the down projection needs to wait.
        if (pushed_rounds < w_rounds && (!router_out_pending || (iterating && pushed_rounds < first_down_round)) &&
            *semaphore_word(w_valid_semaphore_id) >= weights.rounds + pushed_rounds + 1) {
            cb_reserve_back(cb_w, w_slot_tiles);
            cb_push_back(cb_w, w_slot_tiles);
            ++pushed_rounds;
        }
        // Never credit past our own next multicast. Other receivers can credit one
        // round ahead when the two owners differ. A repeated owner shares a credit
        // counter, so a later credit could otherwise stand in for a missing receiver.
        if (credited_rounds < w_rounds && credited_rounds <= send_round) {
            const uint32_t owner_y = credit_y[credited_rounds % credit_period];
            const uint32_t outstanding = credited_rounds - pushed_rounds;
            const bool can_credit_ahead = outstanding == 1 && owner_y != credit_y[pushed_rounds % credit_period];
            if ((outstanding == 0 || can_credit_ahead) &&
                cb_pages_reservable_at_back(cb_w, (outstanding + 1) * w_slot_tiles)) {
                noc_semaphore_inc(get_noc_addr(args.column_noc_x, owner_y, get_semaphore(w_free_semaphore_id)), 1);
                ++credited_rounds;
            }
        }
        if (!paired_down && pushed_rounds >= first_down_round) {
            service_outputs();
        }
    }
    if constexpr (latent_enabled && row_block::BLOCKS > 1) {
        for (; latent_chunks_ready < live_chunks;
             ++latent_chunks_ready) {  // (row blocks: a page a chunk in every block - the compute pops live_chunks -
                                       // fillers past mine)
            cb_reserve_back(latent_ready_cb, 1);
            cb_push_back(latent_ready_cb, 1);
        }
    }
    if constexpr (paired_down) {
        paired_column(args);
        while (prep_units_written < prep_units) {
            service_outputs();
        }
    }
    if constexpr (owner_down) {
        constexpr uint32_t w = pair_base + pair::Weights;
        const uint32_t x = args.paired[0];
        const uint32_t n = owner::width(x);
        const uint32_t rank = args.weight_row;
        const uint32_t nx = args.column_noc_x;
        const uint32_t ymax = args.column_bottom_noc_y, ymin = args.column_top_noc_y;
        const uint32_t credit = get_semaphore(owner::credit), ready = get_semaphore(owner::ready);
        constexpr uint32_t slots = owner::slots, tiles = owner::slot_tiles;
        noc_async_write_barrier();

        cb_reserve_back(w, slots * tiles);
        const uint32_t base = get_write_ptr(w);
        auto request = [&](uint32_t i) {
            if (rank == i % engine_rows) {
                const uint32_t dst = base + (i % slots) * tiles * w_tile_bytes;
                const uint32_t page = owner::page(x, i);
                const uint32_t bytes = owner::stripe_rows * n * w_tile_bytes;
                for (uint32_t j = 0; j < owner::stripes; j++) {
                    uint32_t bank = owner::bank(x, i, j);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, args.down_address + page * w_tile_bytes, noc_index),
                        dst + j * bytes,
                        bytes);
                }
            }
            noc_semaphore_inc(get_noc_addr(nx, args.weight_row_noc_y(i % engine_rows), credit), 1);
        };
        request(0);
        request(1);
        // Only the first two panels fit before the gate/up W queue.
        cb_reserve_back(cb_w, w_slots * w_slot_tiles);
        for (uint32_t i = 0; i < owner::visits; ++i) {
            if (i > 0 && i + 1 < owner::visits) {
                cb_reserve_back(w, 2 * tiles);
                request(i + 1);
            }
            if (rank == i % engine_rows) {
                noc_async_read_barrier();
                noc_semaphore_wait_min(semaphore_word(owner::credit), engine_rows * (i / engine_rows + 1));
                const uint32_t dst = get_write_ptr(w);
                noc_async_write_multicast(
                    dst,
                    get_noc_multicast_addr(nx, ymax, nx, ymin, dst),
                    n * owner::k_step * w_tile_bytes,
                    engine_rows - 1,
                    true);
                *semaphore_word(owner::ready) = i + 1;
                noc_semaphore_set_multicast(ready, get_noc_multicast_addr(nx, ymax, nx, ymin, ready), engine_rows - 1);
                noc_async_write_barrier();
            } else {
                noc_semaphore_wait_min(semaphore_word(owner::ready), i + 1);
            }
            cb_push_back(w, tiles);
        }
        while (latent_chunks_ready < latent_chunks || prep_units_written < prep_units) {
            invalidate_l1_cache();
            service_outputs();
        }
    }
    weights.rounds += w_rounds;
    for (uint32_t bank = 0; bank < NUM_DRAM_BANKS; ++bank) {  // (y's fence: the barrier below waits for its acks)
        if (y_fence_address[bank]) {
            noc_async_write(y_fence_words + bank * 16, y_fence_address[bank], 4);
        }
    }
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
    if constexpr (!paired_down) {  // re-arm my arrival counters (every increment of the call landed: each was waited to
                                   // its final count)
        forward.reset();
        backward.reset();
        if (final_free_credits && args.final_block_readers) {
            noc_semaphore_inc(
                get_noc_addr(reinterpret_cast<uint32_t>(final_free_counter)),
                0u - final_free_credits * args.final_block_readers);
        }
    }
    if (latent_enabled && args.latent_sources) {
        noc_semaphore_inc(
            get_noc_addr(reinterpret_cast<uint32_t>(latent_counter)),
            0u - live_chunks * args.latent_sources);  // (re-arm)
    }
    noc_async_atomic_barrier();
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const ColumnDataflowArgs args = read_column_dataflow_args();
    WeightProgress weights;
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, block, weights);
        row_block::end(block);
    }
}
