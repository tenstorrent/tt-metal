// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The shared expert's matrix cores compute the router's logits, then per
// row chunk gate / up with the activation (h), down + the reduce-scatter's adds, and the dispatch prep's untilize.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/owner_down.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/paired_down.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/shared_expert.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack_untilize.h"
#include "api/debug/kernel_profiler.hpp"

// The GLU activation of gate / up: common/kernels/expert_activation.hpp (shared with the routed experts) - its kind the
// named compile-time arg "expert_activation", its constants the expert_activation_*_bits named args
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/expert_activation.hpp"
constexpr expert_activation::Kind activation =
    static_cast<expert_activation::Kind>(get_named_compile_time_arg_val("expert_activation"));

// Named compile-time args (head_engine_program.cpp engine(), head_named_args.hpp; the engine's three kernels take the
// same list of the shared expert's values)
namespace owner = moe_head_owner;
constexpr bool owner_down = get_named_compile_time_arg_val(owner::enabled) != 0;
namespace pair = moe_head_pair;
constexpr bool paired_down = get_named_compile_time_arg_val(pair::enabled) != 0;
constexpr uint32_t pair_base = get_named_compile_time_arg_val(pair::cb_base);

namespace names = moe_head_named_args;
// (row tiles of a chunk this core computes)
constexpr uint32_t row_tiles_per_core = get_named_compile_time_arg_val(names::kRowTilesPerCore);
constexpr uint32_t k_step_tiles = get_named_compile_time_arg_val(names::kKStepTiles);  // (K tiles a gate / up step)
// (gate / up passes; latent-down passes after)
constexpr uint32_t gate_up_passes = get_named_compile_time_arg_val(names::kGateUpPasses);
constexpr uint32_t row_chunks = get_named_compile_time_arg_val(names::kRowChunks);
// (h tiles a row of a core, at most)
constexpr uint32_t max_column_pairs = get_named_compile_time_arg_val(names::kMaxColumnPairs);
constexpr uint32_t down_k_step_tiles = get_named_compile_time_arg_val(names::kDownKStepTiles);  // (K tiles a down step)
constexpr uint32_t down_k_steps = get_named_compile_time_arg_val(names::kDownKSteps);
constexpr uint32_t down_passes = get_named_compile_time_arg_val(names::kDownPasses);
// (a W slot: the tiles a step pops)
constexpr uint32_t w_slot_tiles = get_named_compile_time_arg_val(names::kWSlotTiles);
constexpr uint32_t k_shards = get_named_compile_time_arg_val(names::kKShards);  // (K shards: one a TP chip)
// (x segments, at least one a TP shard and TP >= 2 (head_plan.cpp): the gate / up accumulates in cb_partial_sums and
// pads each chunk to its region's end)
static_assert(k_shards > 1, "the shared expert's gate / up accumulates over at least two K shards");
constexpr uint32_t k_steps_per_shard = get_named_compile_time_arg_val(names::kKStepsPerShard);
// the router's logits matmul (router_iterations of it, 1: one)
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr uint32_t router_k_tiles = get_named_compile_time_arg_val(names::kRouterKTiles);
constexpr uint32_t router_k_chunk_tiles = get_named_compile_time_arg_val(names::kRouterKChunkTiles);
constexpr uint32_t router_core_row_tiles = get_named_compile_time_arg_val(names::kRouterCoreRowTiles);
constexpr uint32_t router_row_tiles_per_group = get_named_compile_time_arg_val(names::kRouterRowTilesPerGroup);
constexpr uint32_t router_expert_tiles_per_column = get_named_compile_time_arg_val(names::kRouterExpertTilesPerColumn);
constexpr uint32_t router_x_cb = get_named_compile_time_arg_val(names::kRouterXCb);
constexpr uint32_t router_w_cb = get_named_compile_time_arg_val(names::kRouterWCb);
constexpr uint32_t router_out_cb = get_named_compile_time_arg_val(names::kRouterOutCb);
// the shared expert's DEST tiles and the K shards' fp32 partials' pages
constexpr uint32_t shared_expert_dest_tiles = get_named_compile_time_arg_val(names::kSharedExpertDestTiles);
// gate / up holds a DEST window over a shard's K, else wide passes: each K step through every window, summed in L1
constexpr bool gate_up_holds_dest = get_named_compile_time_arg_val(names::kGateUpHoldsDest) != 0;
constexpr uint32_t gate_up_accumulation_tiles = get_named_compile_time_arg_val(names::kGateUpAccumulationTiles);
static_assert(gate_up_accumulation_tiles && k_step_tiles % gate_up_accumulation_tiles == 0);
static_assert(!gate_up_holds_dest || gate_up_accumulation_tiles == k_step_tiles);
constexpr uint32_t window_columns = shared_expert_dest_tiles / row_tiles_per_core;
// (a wide pass's fp32 slot in cb_partial_sums)
constexpr uint32_t down_scratch_tiles = 2 * shared_expert_dest_tiles;
constexpr uint32_t shared_expert_accumulator_pages =
    get_named_compile_time_arg_val(names::kSharedExpertAccumulatorPages);
// the reduce-scatter's CBs, zones and entries
constexpr uint32_t reduce_scatter_entries = get_named_compile_time_arg_val(names::kReduceScatterEntries);
constexpr uint32_t reduce_scatter_hold_cb = get_named_compile_time_arg_val(names::kReduceScatterHoldCb);
constexpr uint32_t reduce_scatter_final_block_cb = get_named_compile_time_arg_val(names::kReduceScatterFinalBlockCb);
constexpr uint32_t reduce_scatter_arrival_forward_cb =
    get_named_compile_time_arg_val(names::kReduceScatterArrivalForwardCb);
constexpr uint32_t reduce_scatter_arrival_backward_cb =
    get_named_compile_time_arg_val(names::kReduceScatterArrivalBackwardCb);
constexpr uint32_t reduce_scatter_final_counter_cb =
    get_named_compile_time_arg_val(names::kReduceScatterFinalCounterCb);
constexpr uint32_t reduce_scatter_output_forward_cb =
    get_named_compile_time_arg_val(names::kReduceScatterOutputForwardCb);
constexpr uint32_t reduce_scatter_pass_sync_cb = get_named_compile_time_arg_val(names::kReduceScatterPassSyncCb);
constexpr uint32_t reduce_scatter_final_free_cb = get_named_compile_time_arg_val(names::kReduceScatterFinalFreeCb);
constexpr uint32_t reduce_scatter_zone_tiles_forward =
    get_named_compile_time_arg_val(names::kReduceScatterZoneTilesForward);
constexpr uint32_t reduce_scatter_zone_tiles_backward =
    get_named_compile_time_arg_val(names::kReduceScatterZoneTilesBackward);
// the latent (K3's all-to-all; 1: on): its CBs, pages and the gate / up passes before its down passes
constexpr bool latent_enabled = get_named_compile_time_arg_val(names::kLatentEnabled) != 0;
constexpr uint32_t latent_cb = get_named_compile_time_arg_val(names::kLatentCb);
constexpr uint32_t latent_ready_cb = get_named_compile_time_arg_val(names::kLatentReadyCb);
constexpr uint32_t latent_pages = get_named_compile_time_arg_val(names::kLatentPages);
constexpr uint32_t latent_max_column_tiles = get_named_compile_time_arg_val(names::kLatentMaxColumnTiles);
// the dispatch prep (the row chunks' units: 1: every chunk's in the last chunk's op)
constexpr bool dispatch_prep_last = get_named_compile_time_arg_val(names::kDispatchPrepLast) != 0;
constexpr uint32_t dispatch_prep_unit_cb = get_named_compile_time_arg_val(names::kDispatchPrepUnitCb);
constexpr uint32_t dispatch_prep_out_cb = get_named_compile_time_arg_val(names::kDispatchPrepOutCb);
constexpr uint32_t dispatch_prep_full_column_tiles =
    get_named_compile_time_arg_val(names::kDispatchPrepFullColumnTiles);
constexpr uint32_t dispatch_prep_block_column_tiles =
    get_named_compile_time_arg_val(names::kDispatchPrepBlockColumnTiles);
// a padded forward: the row chunks up to the last with a real row (my BRISC's word, in ewords)
constexpr bool skip_padding_chunks = get_named_compile_time_arg_val(names::kSkipPaddingChunks) != 0;
constexpr uint32_t skip_padding_args_offset = get_named_compile_time_arg_val(names::kSkipPaddingArgsOffset);
constexpr uint32_t live_chunks_flag_id = get_named_compile_time_arg_val(names::kLiveChunksFlagId);
// (h of the whole row, gathered: [K][row tile])
constexpr uint32_t h_gathered_tiles = down_k_steps * down_k_step_tiles * row_tiles_per_core;

// Circular buffers
constexpr uint32_t cb_x = 0;             // x steps (the row's x, gathered along the row)
constexpr uint32_t cb_w = 1;             // W steps (gate / up, then down; the column's W stream)
constexpr uint32_t cb_h_local = 2;       // this core's h columns of the chunk
constexpr uint32_t cb_h_gathered = 3;    // h of every column of the row (the down's input)
constexpr uint32_t cb_partial_sums = 5;  // fp32 partials (packer L1 accumulation): gate / up's, the down's scratch

// The router needs HiFi3 for routing picks. Gate, up and down use the configured
// shared-expert fidelity (HiFi2 by default).
constexpr MathFidelity router_logits_fidelity = MathFidelity::HiFi3;

// The core's program of ops (ReduceScatterPlan::compute_args, ChipProgram::prep_compute): an op is kind | index << 8
enum class OperationKind : uint32_t {
    DownPass = 0,      // index: the down pass
    HandOff = 1,       // a reduce-scatter sub-block's start part complete (the BRISC's hand-off)
    Finish = 2,        // index: the reduce-scatter entry
    DispatchPrep = 3,  // index: the prep units' table (its arg index in the full list)
};

// A reduce-scatter entry (6 args a finish: ReduceScatterPlan::compute_args)
struct ReduceScatterEntry {
    uint32_t tiles;               // its tiles
    uint32_t mode;                // bit 0 a forward arrival, bit 1 a backward arrival, bit 2 the output - else relayed
    uint32_t forward_slot;        // the forward arrival's zone offset (tiles)
    uint32_t backward_slot;       // the backward arrival's zone offset (tiles)
    uint32_t hold_offset;         // its held partial in reduce_scatter_hold_cb
    uint32_t final_block_offset;  // its tiles in reduce_scatter_final_block_cb (relayed)
};

// All columns run the same kernel. Each core reads its gate/up pass words, router tile count,
// its operations, down-pass widths and pack bases, reduce-scatter entries and dispatch prep units.
// BRISC loads this page from the DRAM table. The pointers below are views into that page in L1.
struct SharedExpertComputeArgs {
    const volatile tt_l1_ptr uint32_t* all_args;             // the full list (a prep op's table index is absolute)
    const volatile tt_l1_ptr uint32_t* gate_up_pass_widths;  // [gate_up_passes]: the column's pass widths (tiles)
    uint32_t router_expert_tiles;
    uint32_t num_operations;
    const volatile tt_l1_ptr uint32_t* operations;       // [num_operations]: kind | index << 8
    const volatile tt_l1_ptr uint32_t* down_pass_table;  // [down_passes][1 + row_tiles_per_core]: the pass width, then
                                                         // row r's pack base (kHold: reduce_scatter_hold_cb)
    const volatile tt_l1_ptr uint32_t* entries;          // [reduce_scatter_entries][6]: ReduceScatterEntry
    // common [skip_padding_args_offset]: the router-phase words (live chunks word; skip_padding_chunks only)
    uint32_t phase_words_address;

    uint32_t gate_up_pass_width(uint32_t pass) const { return gate_up_pass_widths[pass] & 0xFF; }
    // (the pass's last tiles: latent columns, packed to latent_cb; the rest gate / up pairs)
    uint32_t gate_up_pass_latent(uint32_t pass) const { return gate_up_pass_widths[pass] >> 8; }
    uint32_t operation(uint32_t index) const { return operations[index]; }
    uint32_t down_pass_width(uint32_t pass) const { return down_pass_table[pass * (1 + row_tiles_per_core)]; }
    uint32_t down_pass_row_base(uint32_t pass, uint32_t row) const {
        return down_pass_table[pass * (1 + row_tiles_per_core) + 1 + row];
    }
    ReduceScatterEntry entry(uint32_t index) const {
        const volatile tt_l1_ptr uint32_t* words = entries + 6 * index;
        return ReduceScatterEntry{words[0], words[1], words[2], words[3], words[4], words[5]};
    }
    // a dispatch prep op's table at arg `table`: the units a chunk, then (L1 offset, tiles | latent << 16) a unit
    uint32_t prep_units_per_chunk(uint32_t table) const { return all_args[table]; }
    uint32_t prep_unit_offset(uint32_t table, uint32_t unit) const { return all_args[table + 1 + 2 * unit]; }
    uint32_t prep_unit_flags(uint32_t table, uint32_t unit) const { return all_args[table + 2 + 2 * unit]; }
};

// The router's logits: my expert tiles x my row tiles over the chip's K slice (every chain starts here)
void router_logits(uint32_t column_tiles) {
    DeviceZoneScopedN("SE-RTRMM");
    // Transfer and retire whole CB slots even on columns with no experts.
    // Only the live prefix of each row needs a matmul and an FP32 result.
    constexpr uint32_t expert_stride = router_expert_tiles_per_column;
    // With one tile per slot the width of every nonempty matmul is known at compile time.
    const uint32_t live_experts = expert_stride == 1 ? 1 : column_tiles;
    constexpr bool x_by_step = get_named_compile_time_arg_val(names::kRouterXByStep);
    // (router_iterations of them: router_core_row_tiles of my rows each)
    for (uint32_t iteration = 0; iteration < router_iterations; ++iteration) {
        constexpr bool reuse_x = get_named_compile_time_arg_val(names::kReuseRouterX);
        const uint32_t input_cb = reuse_x && iteration == 0 ? cb_x : router_x_cb;
        // (a K chunk's live_experts x row tiles partials in DEST, then fp32 into router_out_cb with the packer's L1
        // accumulation)
        reconfig_data_format(input_cb, router_w_cb);
        pack_reconfig_data_format(router_out_cb);
        // (row groups of router_row_tiles_per_group rows: live_experts x router_row_tiles_per_group tiles in DEST - all
        // rows at once where they fit; W_r^T's tiles transposed, all expert tiles in one block)
        if (column_tiles != 0) {
            matmul_block_init_at<router_logits_fidelity>(
                router_w_cb,
                input_cb,
                /*transpose=*/1,
                router_row_tiles_per_group,
                /*row_tiles=*/live_experts,
                router_k_chunk_tiles);
        }
        cb_reserve_back(router_out_cb, expert_stride * router_core_row_tiles);
        for (uint32_t k_chunk = 0; k_chunk < router_k_tiles / router_k_chunk_tiles; ++k_chunk) {
            cb_wait_front(input_cb, router_k_chunk_tiles * router_core_row_tiles);
            cb_wait_front(router_w_cb, expert_stride * router_k_chunk_tiles);
            pack_reconfig_l1_acc(k_chunk > 0 ? 1 : 0);
            for (uint32_t row_group = 0; column_tiles != 0 && row_group < router_core_row_tiles;
                 row_group += router_row_tiles_per_group) {
                tile_regs_acquire();
                // W is [expert, K]. Reuse one X tile across the
                // entire expert block while accumulating each score in increasing K order.
                for (uint32_t k = 0; k < router_k_chunk_tiles; ++k) {
                    matmul_block_at<router_logits_fidelity>(
                        router_w_cb,
                        input_cb,
                        k,
                        x_by_step ? row_group * router_k_chunk_tiles + k : k * router_core_row_tiles + row_group,
                        0,
                        /*transpose=*/1,
                        router_row_tiles_per_group,
                        live_experts,
                        router_k_chunk_tiles);
                }
                tile_regs_commit();
                tile_regs_wait();
                // DEST is expert-major. Keep each token row contiguous in L1 so
                // the column processor can send all its expert tiles together.
                for (uint32_t expert = 0; expert < live_experts; ++expert) {
                    for (uint32_t row = 0; row < router_row_tiles_per_group; ++row) {
                        pack_tile<true>(
                            expert * router_row_tiles_per_group + row,
                            router_out_cb,
                            (row_group + row) * expert_stride + expert);
                    }
                }
                tile_regs_release();
            }
            cb_pop_front(input_cb, router_k_chunk_tiles * router_core_row_tiles);
            cb_pop_front(router_w_cb, expert_stride * router_k_chunk_tiles);
        }
        pack_reconfig_l1_acc(0);
        cb_push_back(router_out_cb, expert_stride * router_core_row_tiles);
        reconfig_data_format(cb_w, cb_x);  // (back to gate / up's formats)
    }
}

// The Blackhole row MOP issues a full reuse row at a time. All shared projections
// use 32x32 tiles and keep the same block shape from init through the last K step.
constexpr bool shared_expert_row_mop = true;

// X rows and K steps are contiguous. Weights advance by the entire pass width, even for a narrow window.
FORCE_INLINE void gate_up_step(uint32_t pass_width, uint32_t first_column, uint32_t columns, uint32_t k_offset = 0) {
    matmul_block_k<shared_expert_row_mop>(
        cb_x,
        cb_w,
        k_offset,
        first_column + k_offset * pass_width,
        0,
        /*transpose=*/false,
        columns,
        row_tiles_per_core,
        k_step_tiles,
        gate_up_accumulation_tiles,
        pass_width);
}

// H is packed in [K][row] order across the whole engine row. Consecutive
// rows are one tile apart, and advancing K skips all rows of the current tile.
FORCE_INLINE void down_window(
    uint32_t h_start,
    uint32_t pass_width,
    uint32_t first_row,
    uint32_t first_column,
    uint32_t rows,
    uint32_t columns,
    uint32_t& init_columns) {
    if (columns != init_columns) {
        matmul_block_init<shared_expert_row_mop>(cb_h_gathered, cb_w, false, columns, rows, 1);
        init_columns = columns;
    }
    tile_regs_acquire();
    matmul_block_k<shared_expert_row_mop>(
        cb_h_gathered,
        cb_w,
        h_start * row_tiles_per_core + first_row,
        first_column,
        0,
        false,
        columns,
        rows,
        1,
        down_k_step_tiles,
        pass_width,
        row_tiles_per_core);
    tile_regs_commit();
    tile_regs_wait();
}

// A wide pass's window back into DEST from its fp32 slot in cb_partial_sums (skip_rows: rows the slot never took)
FORCE_INLINE void reload_window(
    uint32_t pass_width, uint32_t first_column, uint32_t columns, const bool* skip_rows = nullptr) {
    tile_regs_acquire();
    for (uint32_t row = 0; row < row_tiles_per_core; ++row) {
        if (skip_rows != nullptr && skip_rows[row]) {
            continue;
        }
        for (uint32_t column = 0; column < columns; ++column) {
            copy_tile(cb_partial_sums, row * pass_width + first_column + column, row * columns + column);
        }
    }
    tile_regs_commit();
}

// A gate / up window's DEST out: its pairs' activation and h, its latent columns (past pair_width) bf16
FORCE_INLINE void pack_gate_up_window(
    uint32_t dest_row_tiles,
    uint32_t first_column,
    uint32_t columns,
    uint32_t pair_width,
    uint32_t h_offset,
    uint32_t latent_offset) {
    const uint32_t pair_columns = first_column < pair_width ? std::min(columns, pair_width - first_column) : 0;
    // The activation and latent projection both use BF16 tiles.
    pack_reconfig_data_format(cb_h_local);
    if (pair_columns) {
        expert_activation::tile_pairs_in_packer_half<activation>(row_tiles_per_core, dest_row_tiles, pair_columns);
        for (uint32_t row = 0; row < row_tiles_per_core; ++row) {
            for (uint32_t column = 0; column < pair_columns; column += 2) {
                pack_tile<true>(
                    row * dest_row_tiles + column,
                    cb_h_local,
                    owner_down ? row : (h_offset + (first_column + column) / 2) * row_tiles_per_core + row);
            }
        }
    }
    if (pair_columns < columns) {
        for (uint32_t row = 0; row < row_tiles_per_core; ++row) {
            for (uint32_t column = pair_columns; column < columns; ++column) {
                pack_tile<true>(
                    row * dest_row_tiles + column,
                    latent_cb,
                    row * latent_max_column_tiles + latent_offset + first_column + column - pair_width);
            }
        }
    }
}

// A wide gate / up pass whose sums are complete: finished a window at a time between the next pass's K steps
struct PendingPass {
    uint32_t pass_width, windows, pair_width, h_offset, latent_offset, next_window;
    bool active() const { return next_window < windows; }
};

FORCE_INLINE void finish_pending_window(PendingPass& pending) {
    const uint32_t pending_tiles = row_tiles_per_core * pending.pass_width;
    if (pending.next_window == 0) {
        cb_wait_front(cb_partial_sums, pending_tiles);
    }
    const uint32_t first_column = pending.next_window * window_columns;
    const uint32_t columns = std::min(window_columns, pending.pass_width - first_column);
    reconfig_data_format_srca(cb_w, cb_partial_sums);
    copy_init(cb_partial_sums);
    reload_window(pending.pass_width, first_column, columns);
    reconfig_data_format_srca(cb_partial_sums, cb_w);
    tile_regs_wait();
    pack_gate_up_window(columns, first_column, columns, pending.pair_width, pending.h_offset, pending.latent_offset);
    tile_regs_release();
    if (++pending.next_window == pending.windows) {
        cb_pop_front(cb_partial_sums, pending_tiles);
    }
}

// Wait for the local FP32 partial, then for each BF16 window as its add starts.
// The second input can still be in flight while the first add runs in DEST.
void finish_reduce_scatter_entry(
    const SharedExpertComputeArgs& args, uint32_t& output_tiles_pushed, uint32_t index, uint32_t passes_done) {
    const ReduceScatterEntry entry = args.entry(index);
    const bool has_forward = entry.mode & 1, has_backward = entry.mode & 2, is_output = entry.mode & 4;
    cb_wait_front(reduce_scatter_pass_sync_cb, passes_done);
    const uint32_t first_arrival_cb =
        has_forward ? reduce_scatter_arrival_forward_cb : reduce_scatter_arrival_backward_cb;
    const uint32_t first_arrival_slot = has_forward ? entry.forward_slot : entry.backward_slot;
    const uint32_t out_cb = is_output ? reduce_scatter_output_forward_cb : reduce_scatter_final_block_cb;
    // Both directions use the same tile format, even when the second add reuses DEST.
    reconfig_data_format(reduce_scatter_hold_cb, first_arrival_cb);
    pack_reconfig_data_format(out_cb);
    const bool two_arrivals = has_forward && has_backward;
    for (uint32_t first = 0, tiles = 0; first < entry.tiles; first += tiles) {
        const uint32_t limit = is_output ? shared_expert_dest_tiles - output_tiles_pushed % shared_expert_dest_tiles
                                         : shared_expert_dest_tiles;
        tiles = entry.tiles - first < limit ? entry.tiles - first : limit;
        if (is_output) {
            output_tiles_pushed += tiles;
        }
        tile_regs_acquire();
        // Restore the two-input add after a window that ended with a DEST-reuse add.
        if (first == 0 || two_arrivals) {
            add_init(reduce_scatter_hold_cb, first_arrival_cb);
        }
        cb_wait_front(first_arrival_cb, first_arrival_slot + first + tiles);
        for (uint32_t j = 0; j < tiles; ++j) {
            add_tiles(
                reduce_scatter_hold_cb,
                first_arrival_cb,
                entry.hold_offset + first + j,
                first_arrival_slot + first + j,
                j);
        }
        if (two_arrivals) {
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(reduce_scatter_arrival_backward_cb);
            cb_wait_front(reduce_scatter_arrival_backward_cb, entry.backward_slot + first + tiles);
            for (uint32_t j = 0; j < tiles; ++j) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    reduce_scatter_arrival_backward_cb, entry.backward_slot + first + j, j);
            }
        }
        tile_regs_commit();
        if (is_output) {
            cb_reserve_back(reduce_scatter_output_forward_cb, tiles);
        }
        tile_regs_wait();
        // Each output reservation starts at the current CB write pointer. Relays share a fixed block.
        const uint32_t pack_offset = is_output ? 0 : entry.final_block_offset + first;
        for (uint32_t j = 0; j < tiles; ++j) {
            pack_tile<true>(j, out_cb, pack_offset + j);
        }
        tile_regs_release();
        if (is_output) {
            cb_push_back(reduce_scatter_output_forward_cb, tiles);
        }
    }
    if (!is_output) {
        cb_reserve_back(reduce_scatter_final_counter_cb, 1);
        cb_push_back(reduce_scatter_final_counter_cb, 1);
    }
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
// output_tiles_pushed: reduce_scatter_output_forward_cb tiles pushed over the whole call - its blocks end at multiples
// of shared_expert_dest_tiles (the NCRISC reads it page by page, pack_tile does not wrap): a block's adds continue
// where the last block's left it, as a chunk's do after the last chunk's.
// Reproduce the two BF16 handoffs of the TP4 reduction on one core.
// Ranks arrive in local, neighbor, neighbor, opposite order. The packed
// slot permutation selects the two origins, the relay and the final owner.
static void paired_projection() {
    constexpr uint32_t h = owner_down ? cb_h_gathered : pair_base + pair::Hidden, w = pair_base + pair::Weights,
                       scratch = pair_base + pair::Scratch, held = pair_base + pair::Held,
                       packed = pair_base + pair::Packed, relay = pair_base + pair::Relay,
                       out = pair_base + pair::Output;
    const uint32_t cols = moe_block_args::arg(gate_up_passes + 1),
                   width = owner_down ? owner::output_batch : (cols == 8 ? 4 : 3);
    const uint32_t order = moe_block_args::arg(gate_up_passes + 2);
    const bool forward = moe_block_args::arg(gate_up_passes + 3);
    constexpr uint32_t k = pair::slice_tiles, stride = owner_down ? owner::k_step : pair::panel;
    constexpr uint32_t ranks = pair::ranks;
    reconfig_data_format(w, h);
    pack_reconfig_data_format(scratch);
    cb_reserve_back(scratch, 2 * cols);
    cb_reserve_back(held, 2 * cols);
    if constexpr (owner_down) {
        const uint32_t n = cols / owner::tile_rows;
        matmul_block_init<true>(h, w, false, 2, 2, 1);
        uint32_t initialized = 2;
        for (uint32_t visit = 0; visit < owner::visits; visit++) {
            const uint32_t src = visit < owner::groups ? 0 : 1 + visit % (owner::ranks - 1), step = owner::group(visit);
            const uint32_t r = (order >> (2 * src)) & 3;
            const uint32_t dst = r < 2 ? scratch : held;
            cb_wait_front(h, owner::group_tiles);
            {
                cb_wait_front(w, owner::slot_tiles);
                pack_reconfig_l1_acc(step != 0);
                for (uint32_t c = 0; c < n; c += 2) {
                    uint32_t live = c + 1 < n ? 2 : 1;
                    if (initialized != live) {
                        matmul_block_init<true>(h, w, false, live, 2, 1);
                        initialized = live;
                    }
                    tile_regs_acquire();
                    matmul_block_k<true>(h, w, 0, c, 0, false, live, 2, 1, stride, n, 2);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t row = 0; row < 2; ++row) {
                        for (uint32_t i = 0; i < live; ++i) {
                            pack_tile<true>(row * live + i, dst, (r % 2) * cols + row * n + c + i);
                        }
                    }
                    tile_regs_release();
                }
                cb_pop_front(w, owner::slot_tiles);
                cb_pop_front(h, owner::group_tiles);
            }
        }
    } else {
        matmul_block_init<true>(h, w, false, width, 1, 1);
        for (uint32_t src = 0; src < ranks; src++) {
            cb_wait_front(h, k * (src + 1));
            const uint32_t r = (order >> (2 * src)) & 3;
            const uint32_t dst = r < 2 ? scratch : held;
            for (uint32_t step = 0; step < k; step += stride) {
                cb_wait_front(w, (src * k + step + stride) * cols);
                pack_reconfig_l1_acc(step != 0);
                for (uint32_t c = 0; c < cols; c += width) {
                    tile_regs_acquire();
                    matmul_block_k<true>(
                        h, w, src * k + step, (src * k + step) * cols + c, 0, false, width, 1, 1, stride, cols);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < width; i++) {
                        pack_tile<true>(i, dst, (r % 2) * cols + c + i);
                    }
                    tile_regs_release();
                }
            }
        }
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(scratch, 2 * cols);
    cb_push_back(held, 2 * cols);
    cb_wait_front(scratch, 2 * cols);
    cb_reserve_back(packed, 2 * cols);
    reconfig_data_format_srca(w, scratch);
    copy_init(scratch);
    pack_reconfig_data_format(packed);
    for (uint32_t c = 0; c < 2 * cols; c += width) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < width; i++) {
            copy_tile(scratch, c + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < width; i++) {
            pack_tile<true>(i, packed, c + i);
        }
        tile_regs_release();
    }
    cb_push_back(packed, 2 * cols);
    cb_wait_front(packed, 2 * cols);
    cb_wait_front(held, 2 * cols);
    reconfig_data_format(held, packed);
    add_init(held, packed);
    cb_reserve_back(relay, cols);
    for (uint32_t c = 0; c < cols; c += width) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < width && c + i < cols; i++) {
            add_tiles(held, packed, c + i, c + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < width && c + i < cols; i++) {
            pack_tile<true>(i, relay, c + i);
        }
        tile_regs_release();
    }
    cb_push_back(relay, cols);
    cb_wait_front(relay, cols);
    cb_reserve_back(out, cols);
    const uint32_t first = forward ? relay : packed, second = forward ? packed : relay;
    for (uint32_t c = 0; c < cols; c += width) {
        tile_regs_acquire();
        add_init(held, first);
        for (uint32_t i = 0; i < width && c + i < cols; i++) {
            add_tiles(held, first, cols + c + i, (forward ? 0 : cols) + c + i, i);
        }
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(second);
        for (uint32_t i = 0; i < width && c + i < cols; i++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(second, (forward ? cols : 0) + c + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < width && c + i < cols; i++) {
            pack_tile<true>(i, out, owner_down ? i : c + i);
        }
        tile_regs_release();
        if constexpr (owner_down) {
            cb_push_back(out, cols - c < width ? cols - c : width);
        }
    }
    if constexpr (!owner_down) {
        cb_push_back(out, cols);
        cb_pop_front(h, k * ranks);
        cb_pop_front(w, k * ranks * cols);
    }
    cb_pop_front(scratch, 2 * cols);
    cb_pop_front(held, 2 * cols);
    cb_pop_front(packed, 2 * cols);
    cb_pop_front(relay, cols);
}

void process_row_block(const SharedExpertComputeArgs& args, uint32_t& output_tiles_pushed) {
    router_logits(args.router_expert_tiles);
    expert_activation::init<activation>();
    uint32_t live_chunks = row_chunks;
    if constexpr (skip_padding_chunks) {
        // (a padded forward: the row chunks up to the last with a real row - the BRISC's word)
        volatile tt_l1_ptr uint32_t* live_chunks_word =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.phase_words_address + live_chunks_flag_id);
        while ((live_chunks = *live_chunks_word) == 0) {
            invalidate_l1_cache();
        }
    }
    // Output finishes deferred: with several row chunks, a chunk's output entries finish (their held partial + the
    // arrivals, written to y) after the next chunk's gate / up, so the reduce-scatter's last hop runs under it and not
    // ahead of every row's next chunk (GLM-5.3 10k on the 4x4 carve: -27 us). Their syncs and arrival zones pop then.
    // Wide passes defer their trailing relays with the outputs. With DEST
    // accumulation the four-rank ring can finish its one relay much earlier.
    constexpr bool defer_output_finishes = row_chunks > 1;
    uint32_t deferred_finishes[reduce_scatter_entries > 0 ? reduce_scatter_entries : 1];
    uint32_t num_deferred_finishes = 0, deferred_passes = 0;
    uint32_t deferred_ring_relay = reduce_scatter_entries;
    auto pop_chunk_syncs = [&](uint32_t passes_done) {
        if constexpr (row_chunks > 1 || row_block::BLOCKS > 1) {
            cb_wait_front(reduce_scatter_pass_sync_cb, passes_done);
            cb_pop_front(reduce_scatter_pass_sync_cb, passes_done);
            uint32_t arrival_directions = 0;
            for (uint32_t entry = 0; entry < reduce_scatter_entries; ++entry) {
                const auto incoming = args.entry(entry);
                if (incoming.tiles) {
                    arrival_directions |= incoming.mode;
                }
            }
            if (arrival_directions & 1) {
                cb_wait_front(reduce_scatter_arrival_forward_cb, reduce_scatter_zone_tiles_forward);
                cb_pop_front(reduce_scatter_arrival_forward_cb, reduce_scatter_zone_tiles_forward);
            }
            if (arrival_directions & 2) {
                cb_wait_front(reduce_scatter_arrival_backward_cb, reduce_scatter_zone_tiles_backward);
                cb_pop_front(reduce_scatter_arrival_backward_cb, reduce_scatter_zone_tiles_backward);
            }
        }
    };
    for (uint32_t chunk = 0; chunk < live_chunks; ++chunk) {
        // gate / up: per pass its K (held in DEST, or wide: summed in L1), the activation, h packed once
        {
            DeviceZoneScopedN("SE-GU");
            if (row_chunks > 1 && chunk > 0) {
                reconfig_data_format(cb_w, cb_x);  // (the last chunk's down / reduce-scatter left other formats)
            }
            cb_reserve_back(cb_h_local, row_tiles_per_core * max_column_pairs);
            // shard-major: shard k (own first, then as each lands) through every pass; a pass's fp32 partial is packed
            // onto its fixed cb_partial_sums slot (row tiles x pass width tiles at the pass's offset) with the packer's
            // L1 accumulation - shard 0 writes it, shards 1 .. k_shards - 2 add onto it in L1 - and only the last shard
            // brings the sum back into DEST (unpacked straight to DEST, fp32) under its own matmuls; then the
            // activation and h. Shard k_shards - 2 pushes each pass's slot as it is done (the write pointer then sits
            // at the next pass's slot); the chunk's tail is pushed and popped as padding, so every chunk starts at the
            // region's start
            cb_reserve_back(cb_partial_sums, shared_expert_accumulator_pages);
            // A final latent-only pass never writes H. Publish the completed pairs
            // before that pass so the row can start the down projection exchange.
            const bool early_h =
                gate_up_holds_dest && latent_enabled &&
                args.gate_up_pass_latent(gate_up_passes - 1) == args.gate_up_pass_width(gate_up_passes - 1);
            // (cb_partial_sums pages pushed this chunk - the pack offsets are relative to the write pointer)
            uint32_t partial_pages_pushed = 0;
            PendingPass pending = {};
            uint32_t h_column_offset = 0, latent_column_offset = 0;
            for (uint32_t visit = 0; visit < k_shards + (owner_down ? 2 : 0); ++visit) {
                const auto [shard, first_pass, stop] = owner::gate_visit(visit, gate_up_passes, owner_down);
                // The first shard has spilled all partials. Use the free DEST
                // to relay the previous chunk before starting the next shard.
                if constexpr (gate_up_holds_dest && defer_output_finishes) {
                    if (shard == 1 && deferred_ring_relay != reduce_scatter_entries) {
                        finish_reduce_scatter_entry(args, output_tiles_pushed, deferred_ring_relay, deferred_passes);
                        deferred_ring_relay = reduce_scatter_entries;
                        reconfig_data_format(cb_w, cb_x);
                    }
                }
                uint32_t partial_offset = first_pass ? partial_pages_pushed : 0;
                for (uint32_t pass = first_pass; pass < stop; ++pass) {
                    const uint32_t pass_width = args.gate_up_pass_width(pass);
                    const uint32_t pass_tiles = row_tiles_per_core * pass_width;
                    if constexpr (!gate_up_holds_dest) {
                        const uint32_t windows = (pass_width + window_columns - 1) / window_columns;
                        const bool last_shard = shard + 1 == k_shards;
                        uint32_t init_columns = 0;
                        for (uint32_t step = 0; step < k_steps_per_shard; ++step) {
                            cb_wait_front(cb_x, row_tiles_per_core * k_step_tiles);
                            cb_wait_front(cb_w, w_slot_tiles);
                            pack_reconfig_data_format(cb_partial_sums);
                            // A wide transfer can feed multiple partial sums. Preserve the original FP32 pack order.
                            for (uint32_t offset = 0; offset < k_step_tiles; offset += gate_up_accumulation_tiles) {
                                for (uint32_t window = 0; window < windows; ++window) {
                                    const uint32_t first_column = window * window_columns;
                                    const uint32_t columns = std::min(window_columns, pass_width - first_column);
                                    if (columns != init_columns) {
                                        matmul_block_init<shared_expert_row_mop>(
                                            cb_x, cb_w, false, columns, row_tiles_per_core, k_step_tiles);
                                        init_columns = columns;
                                    }
                                    tile_regs_acquire();
                                    gate_up_step(pass_width, first_column, columns, offset);
                                    tile_regs_commit();
                                    tile_regs_wait();
                                    pack_reconfig_l1_acc(shard > 0 || step > 0 || offset > 0);
                                    for (uint32_t row = 0; row < row_tiles_per_core; ++row) {
                                        for (uint32_t column = 0; column < columns; ++column) {
                                            pack_tile<true>(
                                                row * columns + column,
                                                cb_partial_sums,
                                                partial_offset + row * pass_width + first_column + column -
                                                    partial_pages_pushed);
                                        }
                                    }
                                    tile_regs_release();
                                }
                            }
                            pack_reconfig_l1_acc(0);
                            cb_pop_front(cb_x, row_tiles_per_core * k_step_tiles);
                            cb_pop_front(cb_w, w_slot_tiles);
                            if (last_shard && pending.active()) {  // (a window of the pending pass's final phase)
                                finish_pending_window(pending);
                                init_columns = 0;
                            }
                        }
                        if (last_shard) {  // (this pass's sums complete: the pending pass, the last one finished first)
                            while (pending.active()) {
                                finish_pending_window(pending);
                            }
                            cb_push_back(cb_partial_sums, pass_tiles);
                            partial_pages_pushed += pass_tiles;
                            const uint32_t latent_width = latent_enabled ? args.gate_up_pass_latent(pass) : 0;
                            pending = {
                                pass_width,
                                windows,
                                pass_width - latent_width,
                                h_column_offset,
                                latent_column_offset,
                                0};
                            if constexpr (owner_down) {
                                if (pass_width > latent_width) {
                                    cb_push_back(cb_h_local, row_tiles_per_core);
                                }
                            }
                            h_column_offset += (pass_width - latent_width) / 2;
                            latent_column_offset += latent_width;
                        }
                        partial_offset += pass_tiles;
                        continue;
                    }
                    if (early_h && shard + 1 == k_shards && pass + 1 == gate_up_passes) {
                        const uint32_t published = owner_down ? h_column_offset : 0;
                        if (published < max_column_pairs) {
                            cb_push_back(cb_h_local, row_tiles_per_core * (max_column_pairs - published));
                        }
                    }
                    tile_regs_acquire();
                    if (shard + 1 == k_shards && shard > 0) {
                        cb_wait_front(cb_partial_sums, pass_tiles);
                        reconfig_data_format_srca(cb_w, cb_partial_sums);
                        copy_init(cb_partial_sums);
                        for (uint32_t tile = 0; tile < pass_tiles; ++tile) {
                            copy_tile(cb_partial_sums, tile, tile);
                        }
                        cb_pop_front(cb_partial_sums, pass_tiles);
                        reconfig_data_format_srca(cb_partial_sums, cb_w);
                    }
                    matmul_block_init<shared_expert_row_mop>(
                        cb_x, cb_w, /*transpose=*/0, pass_width, row_tiles_per_core, k_step_tiles);
                    for (uint32_t step = 0; step < k_steps_per_shard; ++step) {
                        cb_wait_front(cb_x, row_tiles_per_core * k_step_tiles);
                        cb_wait_front(cb_w, w_slot_tiles);
                        gate_up_step(pass_width, 0, pass_width);
                        cb_pop_front(cb_x, row_tiles_per_core * k_step_tiles);
                        cb_pop_front(cb_w, w_slot_tiles);
                    }
                    tile_regs_commit();
                    if (shard + 1 < k_shards) {
                        tile_regs_wait();
                        pack_reconfig_data_format(cb_partial_sums);
                        pack_reconfig_l1_acc(shard > 0 ? 1 : 0);
                        for (uint32_t tile = 0; tile < pass_tiles; ++tile) {
                            pack_tile<true>(tile, cb_partial_sums, partial_offset + tile - partial_pages_pushed);
                        }
                        pack_reconfig_l1_acc(0);
                        tile_regs_release();
                        partial_offset += pass_tiles;
                        if (shard + 2 == k_shards) {  // (complete but for the last shard's: the last shard may read it)
                            cb_push_back(cb_partial_sums, pass_tiles);
                            partial_pages_pushed += pass_tiles;
                        }
                        continue;
                    }
                    tile_regs_wait();
                    const uint32_t latent_width = latent_enabled ? args.gate_up_pass_latent(pass) : 0;
                    pack_gate_up_window(
                        pass_width, 0, pass_width, pass_width - latent_width, h_column_offset, latent_column_offset);
                    if constexpr (owner_down) {
                        if (pass_width > latent_width) {
                            cb_push_back(cb_h_local, row_tiles_per_core);
                        }
                    }
                    h_column_offset += (pass_width - latent_width) / 2;
                    latent_column_offset += latent_width;
                    tile_regs_release();
                    // The planner keeps the latent passes contiguous. Publish them once,
                    // after the last shard has packed the entire projection.
                    if constexpr (latent_enabled && gate_up_holds_dest) {
                        if (latent_width && (pass + 1 == gate_up_passes || !args.gate_up_pass_latent(pass + 1))) {
                            cb_reserve_back(latent_cb, latent_pages);
                            cb_push_back(latent_cb, latent_pages);
                        }
                    }
                }
            }
            while (pending.active()) {  // (the chunk's last wide pass: its final phase)
                finish_pending_window(pending);
            }
            if (!early_h) {
                const uint32_t published = owner_down ? h_column_offset : 0;
                if (published < max_column_pairs) {
                    cb_push_back(cb_h_local, row_tiles_per_core * (max_column_pairs - published));
                }
            }
            // (the region's tail: padding, so the next chunk starts at its start)
            if (partial_pages_pushed < shared_expert_accumulator_pages) {
                cb_push_back(cb_partial_sums, shared_expert_accumulator_pages - partial_pages_pushed);
                cb_wait_front(cb_partial_sums, shared_expert_accumulator_pages - partial_pages_pushed);
                cb_pop_front(cb_partial_sums, shared_expert_accumulator_pages - partial_pages_pushed);
            }
            if constexpr (latent_enabled && !gate_up_holds_dest) {
                // (the latent: the BRISC hands it to the ports, the NCRISC writes mine; with chunks a chunk's latent
                // pages, the next chunk's packed past them)
                cb_reserve_back(latent_cb, latent_pages);
                cb_push_back(latent_cb, latent_pages);
            }
        }
        if (defer_output_finishes && chunk > 0) {  // (the last chunk's deferred output finishes and syncs)
            DeviceZoneScopedN("SE-DEFFIN");
            for (uint32_t i = 0; i < num_deferred_finishes; ++i) {
                finish_reduce_scatter_entry(args, output_tiles_pushed, deferred_finishes[i], deferred_passes);
            }
            num_deferred_finishes = 0;
            pop_chunk_syncs(deferred_passes);
        }
        {
            DeviceZoneScopedN("SE-DOWNRS");
            if constexpr (paired_down || owner_down) {
                paired_projection();
            }
            // (down + reduce-scatter) the host's program of ops: a down pass - wide, over h-gathered and the
            // streamed W_down; row r's tiles packed at its base: into reduce_scatter_hold_cb (fp32: an entry that adds
            // an arrival here) or reduce_scatter_final_block_cb (bf16: a start entry, exchanged as is); a hand-off -
            // entry e's start sub-block is complete (a reduce_scatter_final_counter_cb page: the BRISC's hand-off); a
            // finish - the held partial + the arrival(s) in fp32 DEST, packed bf16 into the final block (relay: handed
            // off) or reduce_scatter_output_forward_cb (fin: y). Partials accumulate fp32 in L1; only the exchanged
            // sub-blocks are bf16.
            uint32_t down_passes_done = 0;
            if (row_chunks > 1 && chunk > 0) {  // (the ports read the last chunk's final block: mine to write again -
                                                // the NCRISC's credit)
                cb_wait_front(reduce_scatter_final_free_cb, 1);
                cb_pop_front(reduce_scatter_final_free_cb, 1);
            }
            uint32_t down_scratch_pushed = 0;  // (cb_partial_sums tiles the down passes' fp32 slots took)
            for (uint32_t operation_index = 0; operation_index < args.num_operations; ++operation_index) {
                const uint32_t operation = args.operation(operation_index);
                const OperationKind kind =
                    static_cast<OperationKind>(moe_head_reduce_scatter_words::kOperationKind.get(operation));
                const uint32_t index = moe_head_reduce_scatter_words::kOperationIndex.get(operation);
                if ((paired_down || owner_down) && kind != OperationKind::DispatchPrep) {
                    continue;
                }
                if (kind == OperationKind::DownPass) {
                    // (fp32 rows of the final block: in a scratch slot, packed bf16 after the last step)
                    const uint32_t down_pass = index;
                    const uint32_t pass_width = args.down_pass_width(down_pass);
                    const uint32_t windows = (pass_width + window_columns - 1) / window_columns;
                    bool to_hold[row_tiles_per_core], final_rows = false;
                    uint32_t row_base[row_tiles_per_core];
                    for (uint32_t row = 0; row < row_tiles_per_core; ++row) {
                        const uint32_t base_word = args.down_pass_row_base(down_pass, row);
                        to_hold[row] = base_word >> moe_head_down_pass_words::kHoldShift;
                        row_base[row] = base_word & moe_head_down_pass_words::kBaseMask;
                        final_rows |= !to_hold[row];
                    }
                    if (final_rows) {
                        cb_reserve_back(cb_partial_sums, down_scratch_tiles);
                    }
                    reconfig_data_format(cb_w, cb_h_gathered);
                    // Split wide two-row passes by row. A whole row fits in one DEST half,
                    // so odd widths (e.g. 2x3) use the same MOP shape throughout the pass.
                    static_assert(row_tiles_per_core <= 2);
                    const bool split_rows = row_tiles_per_core > 1 && windows > 1;
                    const uint32_t rows = split_rows ? 1 : row_tiles_per_core;
                    uint32_t init_columns = 0;
                    // Both destinations hold FP32 partials. Write the first K step, then accumulate
                    // all remaining steps in place before switching back to BF16 for the reduction.
                    pack_reconfig_data_format(reduce_scatter_hold_cb);
                    for (uint32_t step = 0; step < down_k_steps; ++step) {
                        if (step == 1) {
                            pack_reconfig_l1_acc(1);
                        }
                        cb_wait_front(cb_w, w_slot_tiles);
                        const uint32_t h_start = step * down_k_step_tiles;
                        if (down_passes_done == 0) {
                            cb_wait_front(cb_h_gathered, (h_start + down_k_step_tiles) * row_tiles_per_core);
                        }
                        for (uint32_t window = 0; window < windows; ++window) {
                            const uint32_t first_row = split_rows ? window : 0;
                            const uint32_t first_column = split_rows ? 0 : window * window_columns;
                            const uint32_t columns =
                                split_rows ? pass_width : std::min(window_columns, pass_width - first_column);
                            down_window(h_start, pass_width, first_row, first_column, rows, columns, init_columns);
                            for (uint32_t row = first_row; row < first_row + rows; ++row) {
                                for (uint32_t column = 0; column < columns; ++column) {
                                    pack_tile<true>(
                                        (row - first_row) * columns + column,
                                        to_hold[row] ? reduce_scatter_hold_cb : cb_partial_sums,
                                        (to_hold[row] ? row_base[row] : row * pass_width) + first_column + column);
                                }
                            }
                            tile_regs_release();
                        }
                        cb_pop_front(cb_w, w_slot_tiles);
                    }
                    // The next X segment can borrow H as soon as UNPACK reads
                    // the last down pass, while packing and reduction continue.
                    if (down_passes_done + 1 == down_passes) {
                        cb_pop_front(cb_h_gathered, h_gathered_tiles);
                    }
                    pack_reconfig_l1_acc(0);
                    if (final_rows) {  // (the final-block rows: their fp32 sums reloaded, packed bf16)
                        cb_push_back(cb_partial_sums, down_scratch_tiles);
                        cb_wait_front(cb_partial_sums, down_scratch_tiles);
                        reconfig_data_format_srca(cb_w, cb_partial_sums);
                        copy_init(cb_partial_sums);
                        pack_reconfig_data_format(reduce_scatter_final_block_cb);
                        for (uint32_t window = 0; window < windows; ++window) {
                            const uint32_t first_column = window * window_columns;
                            const uint32_t columns = std::min(window_columns, pass_width - first_column);
                            reload_window(pass_width, first_column, columns, to_hold);  // (hold rows: in the hold)
                            tile_regs_wait();
                            for (uint32_t row = 0; row < row_tiles_per_core; ++row) {
                                if (to_hold[row]) {
                                    continue;
                                }
                                for (uint32_t column = 0; column < columns; ++column) {
                                    pack_tile<true>(
                                        row * columns + column,
                                        reduce_scatter_final_block_cb,
                                        row_base[row] + first_column + column);
                                }
                            }
                            tile_regs_release();
                        }
                        cb_pop_front(cb_partial_sums, down_scratch_tiles);
                        reconfig_data_format_srca(cb_partial_sums, cb_w);
                        down_scratch_pushed += down_scratch_tiles;
                    }
                    // (pass done: the UNPACK of a later finish may read its held tiles)
                    cb_reserve_back(reduce_scatter_pass_sync_cb, 1);
                    cb_push_back(reduce_scatter_pass_sync_cb, 1);
                    ++down_passes_done;
                } else if (kind == OperationKind::HandOff) {
                    cb_reserve_back(reduce_scatter_final_counter_cb, 1);
                    cb_push_back(reduce_scatter_final_counter_cb, 1);
                } else if (kind == OperationKind::DispatchPrep) {
                    // dispatch prep: my rows of the chip's owned tokens (x own / the latent) untilized into
                    // dispatch_prep_out_cb, a unit (n tiles of one row tile, contiguous in L1 at dispatch_prep_unit_cb
                    // + offset) at a time; the NCRISC writes its rows into the dispatch buffer. After the last pass:
                    // under the reduce-scatter's waits for arrivals.
                    DeviceZoneScopedN("SE-PREP");
                    const uint32_t prep_table = index;
                    // (dispatch_prep_last, with chunks: every chunk's units in the last chunk's op - no prep writes
                    // under the W re-reads)
                    const uint32_t units_per_chunk =
                        dispatch_prep_last ? (chunk + 1 == live_chunks ? args.prep_units_per_chunk(prep_table) : 0)
                                           : args.prep_units_per_chunk(prep_table);
                    const uint32_t first_unit = dispatch_prep_last ? 0 : chunk * units_per_chunk,
                                   end_unit = dispatch_prep_last ? live_chunks * units_per_chunk
                                                                 : (chunk + 1) * units_per_chunk;
                    uint32_t unit_cb_read_pointer = 0;
                    UNPACK((unit_cb_read_pointer = get_local_cb_interface(dispatch_prep_unit_cb).fifo_rd_ptr));
                    [[maybe_unused]] uint32_t latent_chunks_ready = 0;  // (chunks' latent arrivals waited for)
                    if (units_per_chunk) {
                        // (the last pass left srcA at the weights' format)
                        reconfig_data_format_srca(dispatch_prep_unit_cb);
                        pack_reconfig_data_format(dispatch_prep_out_cb);
                        pack_untilize_init<dispatch_prep_block_column_tiles, dispatch_prep_full_column_tiles>(
                            dispatch_prep_unit_cb, dispatch_prep_out_cb);
                    }
                    for (uint32_t unit = first_unit; unit < end_unit; ++unit) {
                        const uint32_t unit_offset = args.prep_unit_offset(prep_table, unit),
                                       unit_flags = args.prep_unit_flags(prep_table, unit);
                        const uint32_t unit_tiles = unit_flags & 0xFFFF;
                        // (latent_enabled: a unit of the latent's arrivals: once they all landed)
                        if (latent_enabled && (unit_flags >> 16) && latent_chunks_ready < unit / units_per_chunk + 1) {
                            latent_chunks_ready = unit / units_per_chunk + 1;
                            cb_wait_front(latent_ready_cb, latent_chunks_ready);
                        }
                        cb_reserve_back(dispatch_prep_out_cb, dispatch_prep_full_column_tiles);
                        for (uint32_t block = 0; block * dispatch_prep_block_column_tiles < unit_tiles; ++block) {
                            // (the unit's block in L1: the CB's read pointer is in 16 B words)
                            UNPACK(
                                (get_local_cb_interface(dispatch_prep_unit_cb).fifo_rd_ptr =
                                     unit_cb_read_pointer + (unit_offset + block * dispatch_prep_block_column_tiles *
                                                                               moe_block_tiles::kBf16TileBytes) /
                                                                16));
                            pack_untilize_block<dispatch_prep_block_column_tiles, dispatch_prep_full_column_tiles>(
                                dispatch_prep_unit_cb, 1, dispatch_prep_out_cb, block);
                        }
                        cb_push_back(dispatch_prep_out_cb, dispatch_prep_full_column_tiles);
                    }
                    if (units_per_chunk) {
                        pack_untilize_uninit(dispatch_prep_out_cb);
                    }
                    UNPACK((get_local_cb_interface(dispatch_prep_unit_cb).fifo_rd_ptr = unit_cb_read_pointer));
                } else {  // (OperationKind::Finish) entry `index`: its held partial + the arrival(s)
                    if (defer_output_finishes && chunk + 1 < live_chunks) {
                        const bool relay = moe_head_reduce_scatter_words::kOperationDeferred.get(operation);
                        if (gate_up_holds_dest && relay) {
                            deferred_ring_relay = index;
                            continue;
                        }
                        if (relay || (args.entry(index).mode & 4)) {
                            deferred_finishes[num_deferred_finishes++] = index;
                            continue;
                        }
                    }
                    finish_reduce_scatter_entry(args, output_tiles_pushed, index, down_passes_done);
                }
            }
            if (down_scratch_pushed % shared_expert_accumulator_pages) {  // (cb_partial_sums back to its start for the
                // next chunk's gate / up)
                const uint32_t pad =
                    shared_expert_accumulator_pages - down_scratch_pushed % shared_expert_accumulator_pages;
                cb_reserve_back(cb_partial_sums, pad);
                cb_push_back(cb_partial_sums, pad);
                cb_wait_front(cb_partial_sums, pad);
                cb_pop_front(cb_partial_sums, pad);
            }
            // (the chunk's syncs and arrival zones popped: the next chunk's - or the next row block's - from their
            // start; with deferred finishes after them, after the next chunk's gate / up)
            if (defer_output_finishes && chunk + 1 < live_chunks) {
                deferred_passes = down_passes_done;
            } else {
                pop_chunk_syncs(down_passes_done);
            }
        }
    }
    if constexpr (latent_enabled && row_block::BLOCKS > 1) {
        // (row blocks: the skipped chunks' latent pages as padding - the BRISC pops the whole region)
        if (live_chunks < row_chunks) {
            cb_reserve_back(latent_cb, (row_chunks - live_chunks) * latent_pages);
            cb_push_back(latent_cb, (row_chunks - live_chunks) * latent_pages);
        }
        // (row blocks: the NCRISC's page a chunk, filled up to live_chunks - the next block's from 0)
        cb_wait_front(latent_ready_cb, live_chunks);
        cb_pop_front(latent_ready_cb, live_chunks);
    }
}

// This core's args (SharedExpertComputeArgs), once: the views' places in the full list
SharedExpertComputeArgs read_shared_expert_compute_args() {
    constexpr uint32_t router_width_at = gate_up_passes;
    constexpr uint32_t operations_at = router_width_at + 1 + ((paired_down || owner_down) ? 3 : 0);
    const uint32_t num_operations = moe_block_args::arg(operations_at);
    const uint32_t down_pass_table_at = operations_at + 1 + num_operations;
    const uint32_t entries_at = down_pass_table_at + down_passes * (1 + row_tiles_per_core);
    return SharedExpertComputeArgs{
        moe_block_args::arg_pointer(0),
        moe_block_args::arg_pointer(0),
        moe_block_args::arg(router_width_at),
        num_operations,
        moe_block_args::arg_pointer(operations_at + 1),
        moe_block_args::arg_pointer(down_pass_table_at),
        moe_block_args::arg_pointer(entries_at),
        skip_padding_chunks ? moe_block_args::common(skip_padding_args_offset) : 0u,
    };
}

void kernel_main() {
    moe_block_args::load();  // (this core's args: the page the BRISC hands over)
    const SharedExpertComputeArgs args = read_shared_expert_compute_args();
    // (once: every reconfiguration after this is an explicit *_init / reconfig_data_format call)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_h_local);
    uint32_t output_tiles_pushed = 0;
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, output_tiles_pushed);
        row_block::end(block);
    }
}
