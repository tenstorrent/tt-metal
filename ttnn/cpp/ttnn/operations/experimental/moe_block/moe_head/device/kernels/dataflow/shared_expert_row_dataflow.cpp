// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// shared_expert_row_dataflow: the shared expert's row-direction dataflow on a matmul core (x in, x / h along the row)
// Runs on: matmul cores (the shared expert's engine_columns x engine_rows grid), RISCV_0 (BRISC), NoC 0
// Responsibilities:
//  - reads this core's steps of the chip's own x shard from DRAM into x-own L1; then +1 on every port core's
//    "x loaded" word and lets its NCRISC's W load start
//  - multicasts router X from each owner for whole steps or from the row lead for transposed gathers
//  - multicasts each ready X step from its owner and gathers H for the down projection
//  - hand-offs to the port cores (+1 on their mailbox words): the latent block packed (latent_cb), each reduce-scatter
//    sub-block done (reduce_scatter_final_counter_cb; deferred relays during the next X or H exchange); publishes
//    the live row chunks to its NCRISC and compute
// Note: row multicasts on NoC 0, column multicasts (shared_expert_column_dataflow) on NoC 1: same-NoC row and column
//  multicasts stall each other
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/owner_down.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/paired_down.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/shared_expert.hpp"

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
// Named compile-time args (head_engine_program.cpp engine(), head_named_args.hpp; the engine's three kernels take the
// same list of the shared expert's values)
namespace owner = moe_head_owner;
constexpr bool separate_down = get_named_compile_time_arg_val(owner::separate) != 0;
constexpr bool owner_down = get_named_compile_time_arg_val(owner::enabled) != 0;
namespace pair = moe_head_pair;
constexpr bool paired_down = get_named_compile_time_arg_val(pair::enabled) != 0;
constexpr uint32_t pair_base = get_named_compile_time_arg_val(pair::cb_base);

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
constexpr uint32_t h_step_tiles = row_tiles_per_core * get_named_compile_time_arg_val(names::kDownKStepTiles);
constexpr uint32_t h_gathered_tiles = h_step_tiles * get_named_compile_time_arg_val(names::kDownKSteps);
constexpr uint32_t family_0_columns = get_named_compile_time_arg_val(names::kFamily0Columns);
constexpr uint32_t family_1_columns = get_named_compile_time_arg_val(names::kFamily1Columns);
constexpr uint32_t x_ready_semaphore_id = get_named_compile_time_arg_val(names::kXReadySemaphoreId);
// Local segments come first. XREADY counts only the remote groups this core starts,
// in consumption order (x_gather_watcher).
constexpr uint32_t x_gather_steps = get_named_compile_time_arg_val(names::kXGatherSteps);
constexpr uint32_t x_segments_per_shard = get_named_compile_time_arg_val(names::kXSegmentsPerShard);
// the router phase (router_iterations of it, 1: one) and the router's x rounds over the row
constexpr uint32_t router_x_cb = get_named_compile_time_arg_val(names::kRouterXCb);
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr uint32_t router_k_tiles = get_named_compile_time_arg_val(names::kRouterKTiles);
constexpr uint32_t router_k_chunk_tiles = get_named_compile_time_arg_val(names::kRouterKChunkTiles);
constexpr uint32_t router_core_row_tiles = get_named_compile_time_arg_val(names::kRouterCoreRowTiles);
constexpr uint32_t row_credit_flag = get_named_compile_time_arg_val(names::kRowCreditFlag);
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
    ArgTable paired = nullptr;
    uint32_t phase_words_address;  // common [0]: the router-phase words (ewords)
    uint32_t column;               // [0] my column
    uint32_t row;                  // [1] my row
    uint32_t row_noc_y;            // [2] my row's NoC y
    uint32_t x_address;            // [3] x (row block 0's)
    uint32_t x_own_address;        // [4] x own: my steps of every chunk
    uint32_t x_in_address;         // [5] CB 0 (x steps)
    uint32_t row_first_noc_x;      // [6] the row's first core's NoC x
    uint32_t row_last_noc_x;       // [7] its last core's
    // [8 ..] family 0's columns [family_0_columns], family 1's [family_1_columns]; per column (its owned steps, its
    // family-1 base slot); then the row's NoC x [engine_columns]
    ArgTable family_table;
    ArgTable column_pairs;  // Number of H tiles per row from each column [engine_columns]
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
    args.row_noc_y = moe_block_args::arg(2);
    args.x_address = moe_block_args::arg(3);
    args.x_own_address = moe_block_args::arg(4);
    args.x_in_address = moe_block_args::arg(5);
    args.row_first_noc_x = moe_block_args::arg(6);
    args.row_last_noc_x = moe_block_args::arg(7);
    constexpr uint32_t family_table_at = 8;
    args.family_table = moe_block_args::arg_pointer(family_table_at);
    constexpr uint32_t pairs_at = family_table_at + family_0_columns + family_1_columns + 3 * engine_columns;
    args.column_pairs = moe_block_args::arg_pointer(pairs_at);
    constexpr uint32_t ports_at = pairs_at + engine_columns;
    args.ports = moe_block_args::arg(ports_at);
    args.x_loaded_word = moe_block_args::arg(ports_at + 1);
    args.port_table = moe_block_args::arg_pointer(ports_at + 2);
    args.x_loaded_semaphore_id = moe_block_args::arg(ports_at + 2 + 2 * args.ports);
    uint32_t handoffs_at = ports_at + 5 + 2 * args.ports;  // (past the router-done word and y's address)
    if constexpr (owner_down) {
        args.paired = moe_block_args::arg_pointer(handoffs_at - 1);
        ++handoffs_at;
    } else if constexpr (paired_down) {
        args.paired = moe_block_args::arg_pointer(handoffs_at - 1);  // Y, side, columns, two hidden strip destinations
        handoffs_at += 3 + 4 * row_tiles_per_core;
    }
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

// Long calls use the same pass-major gate/up weights as the short call.
// A column can finish several noncontiguous K positions. Only release
// the prefix for which every contributing column has arrived.
struct HiddenPrefix {
    uint32_t tiles[owner::columns]{};
    constexpr HiddenPrefix() {
        uint32_t k = 0;
        for (uint32_t column = 0; column < owner::columns; ++column) {
            while (k < owner::input_tiles && owner::producer(owner::pairs.by_k[k]) <= column) {
                ++k;
            }
            tiles[column] = k * owner::tile_rows;
        }
    }
};
constexpr HiddenPrefix hidden_prefix{};

// After the gate/up row gather, send strips from different columns in
// parallel. Each diagonal leader multicasts a complete rank as it arrives.
static void paired_row(const RowDataflowArgs& args) {
    constexpr uint32_t h = pair_base + pair::Hidden, out = pair_base + pair::Output, cols = engine_columns;
    const uint32_t row = args.row, col = args.paired[2], x = args.column, y = args.row_noc_y;
    const uint32_t xmin = args.row_first_noc_x, xmax = args.row_last_noc_x, side = args.paired[1], n = args.paired[3];
    const uint32_t ready = get_semaphore(pair::row_ready);
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
    const auto yo = TensorAccessor(x_args, args.paired[0], pair::tile_bytes);
    const uint32_t start = get_write_ptr(h);
    const uint32_t source = get_read_ptr(cb_h_gathered);
    // A local row multicast produced [K][row]. Each designated core extracts a single strip.
    for (uint32_t j = 0; j < pair::tile_rows; ++j) {
        const auto* desc = args.paired + 4 + 4 * j;
        if (!desc[3]) {
            continue;
        }
        uint32_t tx = desc[0], ty = desc[1], dest = args.x_own_address + desc[2], sig = get_semaphore(desc[3]);
        const uint32_t count = x == 0 ? pair::slice_tiles : pair::strip;

        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t offset = (x && x % pair::links == 0 ? pair::strip : 0) + k;
            noc_async_write(
                source + (offset * pair::tile_rows + j) * pair::tile_bytes,
                get_noc_addr(tx, ty, dest + k * pair::tile_bytes),
                pair::tile_bytes);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(tx, ty, sig), 1);
    }
    cb_reserve_back(h, pair::hidden_tiles);

    for (uint32_t slice = 0; slice < pair::ranks; ++slice) {
        if (x == row) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(pair::hidden_ready + slice)),
                slice ? pair::links : 1);
            const uint32_t part = start + slice * pair::slice_tiles * get_tile_size(h);
            noc_async_write_multicast(
                part, get_noc_multicast_addr(xmin, y, xmax, y, part), pair::slice_tiles * get_tile_size(h), cols - 1);
            noc_async_write_barrier();
            *flag = slice + 1;
            noc_semaphore_set_multicast(ready, get_noc_multicast_addr(xmin, y, xmax, y, ready), cols - 1);
            noc_async_write_barrier();
        } else {
            noc_semaphore_wait_min(flag, slice + 1);
        }
        cb_push_back(h, pair::slice_tiles);
    }

    cb_wait_front(out, n);

    const uint32_t bytes = get_tile_size(out);
    if (row < pair::owners) {
        for (uint32_t i = 0; i < n; i++) {
            noc_async_write_page(
                row * pair::output_columns + side * pair::half_columns + col + i, yo, get_read_ptr(out) + i * bytes);
        }
        noc_async_write_barrier();
    } else {
        constexpr uint32_t backward_start = pair::owners + pair::local_rows_forward;
        const bool forward = row < backward_start;
        const uint32_t index = forward ? row - pair::owners : row - backward_start;
        const uint32_t port_x = args.port_noc_x(0);
        for (uint32_t first = col; first < col + n;) {
            const uint32_t link = first / pair::link_columns;
            const uint32_t port_y = args.port_noc_y((forward ? 0 : pair::links) + link);
            const uint32_t offset = first % pair::link_columns;
            const uint32_t remaining = pair::link_columns - offset;
            const uint32_t count = col + n - first < remaining ? col + n - first : remaining;
            const uint32_t dst =
                args.x_own_address + pair::output_offset + (index * pair::link_columns + offset) * bytes;
            noc_async_write(
                get_read_ptr(out) + (first - col) * bytes, get_noc_addr(port_x, port_y, dst), count * bytes);
            noc_async_write_barrier();
            const uint32_t arrived = get_semaphore(pair::send_output + index);
            noc_semaphore_inc(get_noc_addr(port_x, port_y, arrived), count);
            first += count;
        }
        noc_async_atomic_barrier();
    }

    cb_pop_front(out, n);
}

void process_row_block(const RowDataflowArgs& args, uint32_t block, uint32_t& remote_groups) {
    const uint32_t x_address = args.x_address + block * row_block::kXStrideBytes;  // (block b's x)
    const uint32_t owned_steps_per_chunk = args.column_owned_steps(args.column);
    const uint32_t family_1_base = args.column_family_1_base(args.column);
    auto own_address = [&](uint32_t chunk, uint32_t position) {
        const uint32_t slot = owner_slot(position) + ((position & 1) ? family_1_base : 0);
        return args.x_own_address + ((chunk * owned_steps_per_chunk + slot) * row_tiles_per_core) * k_step_tiles *
                                        moe_block_tiles::kBf16TileBytes;
    };
    // Router X, gate/up X and H share the row in order. Link each payload
    // to a flag at matching source and destination offsets. Receivers clear the
    // flag before they return credit for that slot.
    auto multicast_row = [&](uint32_t source, uint32_t destination, uint32_t bytes, uint32_t slot) {
        auto row = [&](uint32_t address) {
            return get_noc_multicast_addr(
                args.row_first_noc_x, args.row_noc_y, args.row_last_noc_x, args.row_noc_y, address);
        };
        const uint32_t offset = args.phase_words_address + slot * sizeof(uint32_t);
        const uint32_t sent = offset + get_named_compile_time_arg_val(names::kRowSentFlags);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sent) = 1;
        noc_async_write_multicast_loopback_src(source, row(destination), bytes, engine_columns, /*linked=*/true);
        noc_semaphore_set_multicast_loopback_src(
            sent, row(offset + get_named_compile_time_arg_val(names::kRowReadyFlags)), engine_columns);
        noc_async_writes_flushed();
    };
    auto wait_for_row = [&](uint32_t slot) {
        const uint32_t signals = args.phase_words_address + get_named_compile_time_arg_val(names::kRowReadyFlags);
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signals);
        noc_semaphore_wait_min(ready + slot, 1);
        ready[slot] = 0;
    };
    // Every receiver reserves its pages before returning a credit. It must see
    // this multicast before it can credit the next one, so one counter per
    // sender suffices across all three phases. Reset it before sending.
    auto credit_row = [&](uint32_t sender) {
        const uint32_t address = args.phase_words_address + row_credit_flag;
        noc_semaphore_inc(get_noc_addr(args.column_noc_x(sender), args.row_noc_y, address), 1);
        if (args.column == sender) {
            auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
            noc_semaphore_wait_min(count, engine_columns);
            *count = 0;
        }
    };
    // Resolve the senders once for router input and every gate/up pass.
    static_assert(engine_columns - 1 <= UINT8_MAX);
    uint8_t owners[gate_up_k_steps];
    for (uint32_t position = 0; position < gate_up_k_steps; ++position) {
        const uint32_t step = position / 2;
        owners[position] = (position & 1) ? args.family_1_column(step % family_1_columns)
                                          : args.family_0_column(step % family_0_columns);
    }
    constexpr bool x_by_step = get_named_compile_time_arg_val(names::kRouterXByStep);
    constexpr bool reuse_x = get_named_compile_time_arg_val(names::kReuseRouterX);
    constexpr uint32_t router_k_chunks = router_k_tiles / router_k_chunk_tiles;
    constexpr uint32_t router_rounds = router_k_chunks * router_iterations;
    constexpr uint32_t cached_rounds = reuse_x ? router_k_chunks : 0;
    constexpr uint32_t stream_slots = 2;
    // Publish a whole local shard as soon as its owners have read it. With only
    // streaming storage, send one step before starting the remaining DRAM reads.
    constexpr uint32_t early_rounds = x_by_step && row_chunks > 1 ? (reuse_x ? router_k_chunks : 1) : 0;
    auto send_router_x = [&](uint32_t first, uint32_t end) {
        DeviceZoneScopedN("SE-RTRX");
        constexpr uint32_t pages = router_k_chunk_tiles * router_core_row_tiles;
        constexpr uint32_t bytes = pages * moe_block_tiles::kBf16TileBytes;
        for (uint32_t round = first; round < end; ++round) {
            const uint32_t k_chunk = round % router_k_chunks, iteration = round / router_k_chunks;
            const uint32_t sender = x_by_step ? owners[k_chunk] : 0;
            const bool cached = round < cached_rounds;
            const uint32_t input_cb = cached ? cb_x : router_x_cb;
            const uint32_t slot = cached ? round : cached_rounds + (round - cached_rounds) % stream_slots;
            cb_reserve_back(input_cb, pages);
            // Every receiver must pop the previous contents before the sender
            // can overwrite a streaming slot. The cached shard never wraps here.
            if (round >= cached_rounds + stream_slots) {
                credit_row(sender);
            }
            if (args.column == sender) {
                const uint32_t destination = get_write_ptr(input_cb);
                uint32_t source = destination;
                if constexpr (x_by_step) {
                    source = own_address(iteration, k_chunk);
                } else {
                    // The router consumes [K, row] when a round spans multiple owners or row groups.
                    for (uint32_t row = 0; row < router_core_row_tiles; ++row) {
                        const uint32_t call_row = iteration * router_core_row_tiles + row;
                        for (uint32_t k = 0; k < router_k_chunk_tiles; ++k) {
                            const uint32_t k_tile = k_chunk * router_k_chunk_tiles + k;
                            const uint32_t position = k_tile / k_step_tiles;
                            const uint32_t owner = owners[position];
                            const uint32_t local =
                                owner_slot(position) + ((position & 1) ? args.column_family_1_base(owner) : 0);
                            const uint32_t step =
                                (call_row / row_tiles_per_core) * args.column_owned_steps(owner) + local;
                            const uint32_t tile =
                                (step * row_tiles_per_core + call_row % row_tiles_per_core) * k_step_tiles +
                                k_tile % k_step_tiles;
                            noc_async_read(
                                get_noc_addr(
                                    args.column_noc_x(owner),
                                    args.row_noc_y,
                                    args.x_own_address + tile * moe_block_tiles::kBf16TileBytes),
                                destination + (k * router_core_row_tiles + row) * moe_block_tiles::kBf16TileBytes,
                                moe_block_tiles::kBf16TileBytes);
                        }
                    }
                    noc_async_read_barrier();
                }
                multicast_row(source, destination, bytes, slot);
            }
            wait_for_row(slot);
            cb_push_back(input_cb, pages);
        }
    };
    // Multi-chunk blocks have two streaming slots outside the H gather and reduce-scatter
    // buffers. After the final H exchange, use one per X family for the next block's first chunk.
    constexpr bool prefetch_x = row_block::BLOCKS > 1 && row_chunks > 1 && x_steps_cached >= stream_slots;
    constexpr uint32_t step_bytes = row_tiles_per_core * k_step_tiles * moe_block_tiles::kBf16TileBytes;
    // HeadModel::segment_order puts our shard first in K order. Only these steps
    // come from local DRAM. Gather ports deliver all later steps directly to their owners.
    constexpr uint32_t local_steps = x_segments_per_shard * steps_per_shard;
    constexpr uint32_t local_tiles = local_steps * k_step_tiles;
    auto load_owned_step = [&](const auto& x_accessor, uint32_t chunk, uint32_t position, bool ahead) {
        if (owners[position] != args.column) {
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
                        global_row_tile(chunk, args.row * row_tiles_per_core + row_tile) * local_tiles +
                        position * k_step_tiles + k_tile),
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
            for (uint32_t position = 0; position < local_steps; ++position) {
                load_owned_step(x_accessor, chunk, position, /*ahead=*/false);
            }
            if constexpr (row_chunks > 1) {
                if (chunk == 0) {
                    noc_async_read_barrier();
                    announce_x(args.x_loaded_word + sizeof(uint32_t));
                    if constexpr (early_rounds > 0) {
                        // All owners must finish copying the prefetched steps out of
                        // the tail of cb_x before the first shard can overwrite it.
                        if (reuse_x && prefetch_x && block > 0) {
                            credit_row(owners[0]);
                        }
                        send_router_x(0, early_rounds);
                    }
                }
            }
        }
        noc_async_read_barrier();
    }
    {
        announce_x(args.x_loaded_word);
        if constexpr (!x_by_step) {
            credit_row(0);
        }
        noc_async_atomic_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(args.x_loaded_semaphore_id)) = block + 1;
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
    send_router_x(early_rounds, router_rounds);
    volatile tt_l1_ptr uint32_t* x_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(x_ready_semaphore_id));
    uint32_t deferred_next = 0, deferred_end = 0;  // (the last chunk's deferred hand-offs still to send)
    for (uint32_t chunk = 0; chunk < live_chunks; ++chunk) {
        // Columns that project the latent first can hand it off while feeding
        // the last shard. The H exchange drains any remaining handoffs.
        uint32_t sent_h = 0;
        auto announce_hidden = [&]() {
            while (sent_h < args.column_pairs[args.column] &&
                   cb_pages_available_at_front(cb_h_local, 2 * (sent_h + 1))) {
                const uint32_t pass = sent_h + owner::first_pass(args.column);
                const uint32_t dst = get_semaphore(owner::pass_ready + pass);
                for (uint32_t port = args.row / owner::lanes; port < owner::ranks; port += 2) {
                    noc_semaphore_inc(get_noc_addr(args.port_noc_x(port), args.port_noc_y(port), dst), 1);
                }
                ++sent_h;
            }
        };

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
                cb_reserve_back(cb_h_gathered, shared_expert_h_slots * h_gathered_tiles);
            }
            // segment-major: each segment (own first, then as each lands) through every pass before the next
            for (uint32_t visit = 0; visit < shards + (owner_down ? 2 : 0); ++visit) {
                const auto [shard, first_pass, stop] = owner::gate_visit(visit, gate_up_passes, owner_down);
                for (uint32_t pass = first_pass; pass < stop; ++pass) {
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
                        if constexpr (owner_down) {
                            if (shard >= 2) {
                                announce_hidden();
                            }
                        }
                        const uint32_t position = shard * steps_per_shard + step;
                        cb_reserve_back(cb_x, row_tiles_per_core * k_step_tiles);
                        // The UNPACK thread consumes the segment once per pass, wrapping
                        // back to its first page. The data stays resident through all passes.
                        // The router has already populated the first local shard.
                        const bool from_router = reuse_x && chunk == 0 && shard == 0;
                        if (from_router || (pass != first_pass && x_steps_cached == steps_per_shard)) {
                            cb_push_back(cb_x, row_tiles_per_core * k_step_tiles);
                            continue;
                        }
                        const uint32_t sender = owners[position];
                        const uint32_t slot = position % stream_slots;
                        credit_row(sender);
                        if (args.column == sender) {
                            // The watcher releases a complete group. Every later sender
                            // has already waited for the preceding multicast on this row.
                            if (pass == 0 && shard >= x_segments_per_shard && step % x_gather_steps == 0) {
                                noc_semaphore_wait_min(x_ready, ++remote_groups);
                            }
                            multicast_row(own_address(chunk, position), get_write_ptr(cb_x), step_bytes, slot);
                        }
                        wait_for_row(slot);
                        cb_push_back(cb_x, row_tiles_per_core * k_step_tiles);
                    }
                }
            }
        }
        if constexpr (owner_down) {
            const uint32_t rank = args.paired[1];
            constexpr uint32_t out = pair_base + pair::Output;

            cb_reserve_back(cb_x, x_steps_cached * row_tiles_per_core * k_step_tiles);
            cb_wait_front(cb_h_local, row_tiles_per_core * max_column_pairs);
            announce_hidden();
            if (latent_pending) {
                send_latent();
            }
            const uint32_t src = get_read_ptr(cb_h_local);
            constexpr uint32_t arrival_cb = get_named_compile_time_arg_val(names::kReduceScatterArrivalForwardCb);
            const uint32_t slot_base = get_read_ptr(arrival_cb);
            for (uint32_t visit = 0; visit < owner::visits; ++visit) {
                const uint32_t group = owner::group(visit);
                const uint32_t source = owner::source(rank, visit);
                const uint32_t sender = owner::receiver(source, group);
                constexpr uint32_t tiles = owner::group_tiles;
                cb_reserve_back(cb_h_gathered, tiles);
                credit_row(sender);
                if (args.column == sender) {
                    uint32_t pos = slot_base + owner::slot(group);
                    if (visit < owner::groups) {
                        for (uint32_t z = 0; z < owner::k_step; ++z) {
                            const uint32_t i = owner::pairs.by_k[group * owner::k_step + z];
                            const uint32_t x = owner::producer(i);
                            const uint32_t off = owner::local_index(i);
                            noc_async_read(
                                get_noc_addr(args.column_noc_x(x), args.row_noc_y, src + owner::pair_bytes * off),
                                pos + owner::pair_bytes * z,
                                owner::pair_bytes);
                        }
                        noc_async_read_barrier();
                    } else {
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(owner::group_ready + group)),
                            1);
                    }
                    multicast_row(pos, get_write_ptr(cb_h_gathered), owner::group_bytes, visit % 2);
                }
                wait_for_row(visit % 2);
                cb_push_back(cb_h_gathered, tiles);
            }
            const uint32_t n = owner::width(args.column), first = owner::first_column(args.column);
            const auto output = TensorAccessor(x_args, args.paired[0], moe_block_tiles::kBf16TileBytes);
            const auto address = get_read_ptr(out);
            for (uint32_t j = 0; j < owner::tile_rows * n; j += owner::output_batch) {
                const auto end = std::min(j + owner::output_batch, owner::tile_rows * n);
                cb_wait_front(out, end);

                for (uint32_t i = j; i < end; i++) {
                    const uint32_t tile = (owner::tile_rows * args.row + i / n) * owner::output_tiles + first + i % n;
                    noc_async_write(
                        address + moe_block_tiles::kBf16TileBytes * i,
                        output.get_noc_addr(tile),
                        moe_block_tiles::kBf16TileBytes);
                }
            }
            noc_async_write_barrier();

            cb_pop_front(out, owner::tile_rows * n);
            cb_pop_front(cb_h_local, row_tiles_per_core * max_column_pairs);
            noc_async_atomic_barrier();
            return;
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
            cb_reserve_back(cb_h_gathered, h_gathered_tiles);
            const uint32_t destination = get_write_ptr(cb_h_gathered);
            if constexpr (engine_columns == 1) {
                cb_wait_front(cb_h_local, tiles);
                noc_async_write(get_read_ptr(cb_h_local), get_noc_addr(destination), bytes);
                noc_async_write_barrier();
                cb_push_back(cb_h_gathered, tiles);
            } else {
                credit_row(0);
                // Each sender packs [K][row]. Send the pairs to their original K offsets.
                uint32_t received = 0, published = 0;
                for (uint32_t column = 0; column < engine_columns; ++column) {
                    send_deferred_handoffs(args, deferred_next, deferred_end, false);
                    if (latent_pending && cb_pages_available_at_front(latent_cb, (chunk + 1) * latent_pages)) {
                        send_latent();
                    }
                    const uint32_t live_tiles = args.column_pairs[column] * row_tiles_per_core;
                    if (column == args.column) {
                        cb_wait_front(cb_h_local, tiles);
                        const uint32_t src = get_read_ptr(cb_h_local);
                        if constexpr (separate_down) {
                            for (uint32_t i = 0; i < args.column_pairs[column]; ++i) {
                                const uint32_t index = received / owner::tile_rows + i;
                                const uint32_t target = destination + owner::pairs.by_column[index] * owner::pair_bytes;
                                const uint32_t pos = src + i * owner::pair_bytes;
                                if (i + 1 == args.column_pairs[column]) {
                                    multicast_row(pos, target, owner::pair_bytes, column);
                                } else {
                                    noc_async_write_multicast_loopback_src(
                                        pos,
                                        get_noc_multicast_addr(
                                            args.row_first_noc_x,
                                            args.row_noc_y,
                                            args.row_last_noc_x,
                                            args.row_noc_y,
                                            target),
                                        owner::pair_bytes,
                                        engine_columns,
                                        /*linked=*/true);
                                }
                            }
                        } else {
                            multicast_row(
                                src,
                                destination + received * moe_block_tiles::kBf16TileBytes,
                                live_tiles * moe_block_tiles::kBf16TileBytes,
                                column);
                        }
                    }
                    wait_for_row(column);
                    received += live_tiles;
                    const uint32_t complete = separate_down ? hidden_prefix.tiles[column] : received;
                    while (published + h_step_tiles <= complete) {
                        cb_push_back(cb_h_gathered, h_step_tiles);
                        published += h_step_tiles;
                    }
                }
            }
            cb_pop_front(cb_h_local, tiles);
            if constexpr (paired_down) {
                paired_row(args);
                noc_async_atomic_barrier();
                return;
            }
            if (latent_pending) {
                send_latent();
            }
            if constexpr (prefetch_x) {
                if (chunk + 1 == live_chunks && block + 1 < row_block::BLOCKS) {
                    const auto next_x =
                        TensorAccessor(x_args, x_address + row_block::kXStrideBytes, moe_block_tiles::kBf16TileBytes);
                    for (uint32_t position = 0; position < local_steps; ++position) {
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
    // XREADY counts only the remote groups this column starts in live chunks, across the entire launch.
    uint32_t remote_groups = 0;
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, block, remote_groups);
        row_block::end(block);
    }
}
