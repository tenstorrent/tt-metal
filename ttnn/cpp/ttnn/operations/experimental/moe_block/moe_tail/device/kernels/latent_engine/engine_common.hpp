// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Common NoC state for the projection reader, writer and dedicated output workers.
// Each pair covers one row tile per step. Both halves advance their ring and
// exchange slots across blocks, while landing windows follow resident_blocks.

#pragma once

#include <cstdint>
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

// the latent's K tiles a K half (latent_dim / 32 / 2): every core's matmul runs over one half
constexpr uint32_t k_half_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kKHalfTiles);
// a chunk's row tiles (rows / 32 / tp_size): a chip's own rows, the unit the gather moves
constexpr uint32_t row_tiles_per_chunk = get_named_compile_time_arg_val(moe_tail_named_args::kRowTilesPerChunk);
// (= the TP group's chips)
constexpr uint32_t num_chunks = get_named_compile_time_arg_val(moe_tail_named_args::kNumChunks);
// (W' is bfloat8_b or bfloat16)
constexpr uint32_t w_tile_bytes = get_named_compile_time_arg_val(moe_tail_named_args::kWTileBytes);
// (chosen to fit the free L1)
constexpr uint32_t ring_slots = get_named_compile_time_arg_val(moe_tail_named_args::kRingSlots);
// (latent_dim / 32)
constexpr uint32_t latent_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kLatentTiles);
// a step's exchange with the partner half: its finished columns' partials (at most exchange_tiles - 1) and the half's
// sum of squares, fp32 tiles
constexpr uint32_t exchange_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kExchangeTiles);
constexpr uint32_t num_pairs = get_named_compile_time_arg_val(moe_tail_named_args::kNumPairs);

// The lead releases the block gate after all workers clear their words or
// finish the previous window. The weight gate delays DRAM bursts until the
// first input reads complete. W_LOADED_SEM holds one bit per weight range
// when the multicast does not use a linked ready flag.
constexpr uint32_t PARTNER_EXCHANGE_SEM = 0, W_LOADED_SEM = 1, W_GATE_COUNT_SEM = 2, W_GATE_GO_SEM = 3,
                   BLOCK_GATE_COUNT_SEM = 4, BLOCK_GATE_GO_SEM = 5;
// Output worker protocol. Engine semaphores hold the receive address and the
// number of slots returned by the helper. Helper semaphores 0..3 count arrivals.
constexpr uint32_t FINISH_BASE_SEM = 6, FINISH_CREDIT_SEM = 7;
constexpr uint32_t PORT_READER_GO_SEM = 0, PORT_WRITER_GO_SEM = 1;

// A landing window starts with one counter per step for landed shares,
// then one per step for square arrivals. Four local control words precede
// the per-step, per-column arrival flags. NoC words are 16-byte aligned.
constexpr uint32_t STEP_WORD_BYTES = moe_tail_transport::kStepWordBytes;
constexpr uint32_t STEP_WORDS_BYTES = moe_tail_transport::step_words_bytes(max_steps, engine_columns);
FORCE_INLINE uint32_t step_word_offset(uint32_t kind, uint32_t step) {
    return STEP_WORD_BYTES * (kind * max_steps + step);
}
FORCE_INLINE uint32_t share_word_offset(uint32_t step, uint32_t column) {
    return STEP_WORD_BYTES * (2 * max_steps + 4 + step * engine_columns + column);
}
constexpr uint32_t STEP_LANDED = 0, STEP_SQUARES = 1, STEP_SHARES = 2;
constexpr uint32_t SUM_READY_SLOT = 1, INPUT_READY_SLOT = 2, BLOCK_GO_SLOT = 3;

#if defined(ARCH_BLACKHOLE)
constexpr bool dual_noc_input = num_chunks == 4 && num_pairs == 5 && engine_columns == 11 && k_half_tiles == 56 &&
                                exchange_tiles == 4 && ring_slots >= 3 && (max_steps == 4 || max_steps == 8) &&
                                row_tiles_per_chunk * num_chunks == max_steps * num_pairs &&
                                row_blocks == resident_blocks;
#else
constexpr bool dual_noc_input = false;
#endif

// First-block reads use the two NoCs on disjoint row ranges. On the
// four-step layout, reverse the 6/26 split between K panels to balance traffic.
constexpr bool split_input =
    dual_noc_input && moe_tail_transport::is_short_projection(transport_mask, row_blocks, max_steps);
constexpr uint32_t tile_height = tt::constants::TILE_HEIGHT;
FORCE_INLINE uint32_t reader_rows(uint32_t first, uint32_t pair) {
    if constexpr (split_input) {
        return first < k_half_tiles / 2 ? 6 : tile_height - 6;
    }
    return dual_noc_input && (first >= k_half_tiles / 2 || (pipeline_blocks && pair == 0)) ? 0 : tile_height;
}

// A local input share occupies a fixed slot until compute tilizes it.
// Rotate requests across DRAM banks without changing the row layout.
template <typename Accessor>
FORCE_INLINE void read_input_share(
    const Accessor& rows,
    uint32_t destination,
    uint32_t row_tile,
    uint32_t k_first,
    uint32_t tiles,
    uint32_t rotation,
    uint32_t first,
    uint32_t end) {
    constexpr uint32_t row_bytes = moe_block_tiles::kBf16TileBytes / tile_height;
    for (uint32_t j = first; tiles && j < end; ++j) {
        const uint32_t i = (j + rotation) % tile_height;
        noc_async_read(
            rows.get_noc_addr(row_tile * tile_height + i, k_first * row_bytes),
            destination + i * tiles * row_bytes,
            tiles * row_bytes);
    }
}

FORCE_INLINE volatile tt_l1_ptr uint32_t* semaphore(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

// The K3.1 transport skips columns 0 and 5 in the rectangle, 2 and 7 in the folded layout.
// Use their first three steps for five independent, aligned weight flags. The
// reader clears the words before the start gate. No flag is reused within a call.
constexpr bool linked_weights = dual_noc_input && transport_mask != 0;
FORCE_INLINE volatile tt_l1_ptr uint32_t* weight_flag(uint32_t words, uint32_t part) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        words + share_word_offset(part / 2, (finish_workers ? 2 : 0) + (part % 2) * 5));
}
FORCE_INLINE bool weight_ready(uint32_t words, uint32_t part) {
    if constexpr (linked_weights) {
        return *weight_flag(words, part) != 0;
    }
    return (*semaphore(W_LOADED_SEM) >> part) & 1;
}

// `step` of `pair`: the call's row tile
FORCE_INLINE uint32_t step_row_tile(uint32_t step, uint32_t pair) { return step * num_pairs + pair; }

// Only landing data, its ready counter and the corresponding tensor rows
// use this index. Ring credits and the exchange advance in compute order.
constexpr uint32_t landing_step(uint32_t step, bool split_packets, uint32_t pair) {
    if (!split_packets || num_pairs != 5 || num_chunks != 4) {
        return step;
    }
    if (max_steps == 4 && row_tiles_per_chunk == 5 && pair == 4) {
        // The backward port sends pair four second. Take that neighbor first.
        return step == 1 ? 2 : (step == 2 ? 1 : step);
    }
    if (max_steps == 8 && row_tiles_per_chunk == 10) {
        // Take the first row from both neighbors before either second row.
        return step == 3 ? 4 : (step == 4 ? 3 : step);
    }
    return step;
}

FORCE_INLINE uint64_t peer_addr(uint32_t xy, uint32_t address) { return get_noc_addr(xy & 65535, xy >> 16, address); }

// Restore the original TP chunk order for both the projection and finish workers.
FORCE_INLINE uint32_t output_row(uint32_t step, uint32_t pair, uint32_t chunk_order) {
    const uint32_t row = step_row_tile(landing_step(step, transport_mask != 0, pair), pair);
    return moe_block_args::arg(chunk_order + row / row_tiles_per_chunk) * row_tiles_per_chunk +
           row % row_tiles_per_chunk;
}
