// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by the latent engine's engine-core data-movement kernels (engine_dram_reader, engine_row_exchange_writer):
// their common named compile-time args (moe_tail_named_args, tail_named_args.hpp; moe_tail_program_factory
// engine_workload gives them from TailEngineGeometry; each kernel's tensor accessors are its positional compile-time
// args from offset 0), the CB and semaphore ids, and the per-step words' layout.
//
// The engine: engine_columns x (2 num_pairs) cores; core (column, row) is in pair row % num_pairs and K half
// row / num_pairs. The call's row tiles are steps, dealt round-robin over the pairs (step s of pair p is the call's row
// tile s num_pairs + p). Row blocks (the kernels' own loop): a step's global index g = block x steps + s (steps: my
// pair's steps a block, the same on every core of a row and of its partner). The slots other cores address absolutely
// (the ring CB_RING and the squares slots CB_ROW_SQUARES by g % ring_slots, the exchange CB_EXCHANGE_RECEIVE by
// g % max_steps) follow the CBs' pointers, which advance a slot a step across blocks; the landing slots CB_LANDING are
// a block's (step s at slot s): compute publishes a window (own tiles plus filler) per block.
// When all blocks are resident, the windows have independent counters and no storage is reused
// before the end of the call. Otherwise the block gate protects reuse of the same window.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/resident_blocks.hpp"

// the latent's K tiles a K half (latent_dim / 32 / 2): every core's matmul runs over one half
constexpr uint32_t k_half_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kKHalfTiles);
// a chunk's row tiles (rows / 32 / tp_size): a chip's own rows, the unit the gather moves
constexpr uint32_t row_tiles_per_chunk = get_named_compile_time_arg_val(moe_tail_named_args::kRowTilesPerChunk);
// (= the TP group's chips)
constexpr uint32_t num_chunks = get_named_compile_time_arg_val(moe_tail_named_args::kNumChunks);
constexpr uint32_t engine_columns = get_named_compile_time_arg_val(moe_tail_named_args::kEngineColumns);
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
// (the most steps a pair has a block)
constexpr uint32_t max_steps = get_named_compile_time_arg_val(moe_tail_named_args::kMaxSteps);

// Semaphore ids (moe_tail_program_factory: engine cores 0 .. 5 or 7, port cores 0 .. 1 - see gather_port_common.hpp):
//  PARTNER_EXCHANGE_SEM: the partner's exchanges landed here (cumulative over the blocks: wait g + 1);
//  W_LOADED_SEM: the W' K ranges landed, one bit per range unless using the ready words below;
//  W_GATE_COUNT_SEM / W_GATE_GO_SEM: the gate for the main W' reads after every core's first local rows;
//  BLOCK_GATE_COUNT_SEM / BLOCK_GATE_GO_SEM: the gate a row block (the lead's count-ins, the writers' go). Loop 0 opens
//    once every engine core zeroed its step words; block b > 0 once every engine writer and every port reader is done
//    with block b - 1 - nothing reads block b - 1's landing slots any more: the writers pop them, the port writers send
//    their ready (the previous chip lands block b's shares only after it). The lead also releases the gather ports
//    (gather_port_common.hpp PORT_READER_GO_SEM / PORT_WRITER_GO_SEM).
constexpr uint32_t PARTNER_EXCHANGE_SEM = 0, W_LOADED_SEM = 1, W_GATE_COUNT_SEM = 2, W_GATE_GO_SEM = 3,
                   BLOCK_GATE_COUNT_SEM = 4, BLOCK_GATE_GO_SEM = 5;
// Output worker protocol. Engine semaphores hold the receive address and the
// number of slots returned by the helper. Helper semaphores 0..3 count arrivals.
constexpr uint32_t FINISH_BASE_SEM = 6, FINISH_CREDIT_SEM = 7, HELPER_ADDRESS_SEM = 4;
constexpr uint32_t PORT_READER_GO_SEM = 0, PORT_WRITER_GO_SEM = 1;

// CB ids (moe_tail_program_factory's engine_cb, the same names)
constexpr uint32_t CB_UP_WEIGHTS = 0, CB_RING = 1, CB_ROW_SQUARES = 2, CB_MY_SQUARES = 3, CB_ONES = 4,
                   CB_EXCHANGE_SEND = 6, CB_SUM_OF_SQUARES = 7, CB_EXCHANGE_RECEIVE = 8, CB_SHARED_EXPERT = 9,
                   CB_OUTPUT = 10, CB_LANDING = 11, CB_OWN_ROWS = 12, CB_STEP_WORDS = 16;

// The per-step words: this call's (CB_STEP_WORDS, right after the landing CB on the engine and the port cores: one
// address everywhere), zeroed once a call (block 0) by every engine core's reader before the zero gate, then counted
// per reuse of their window. A fresh window needs one arrival per share.
// A word is 16 B apart from the next: the L1 alignment of a NoC write / atomic, so one word's update never touches
// another's. In words of 16 B, in order:
//   kind 0, [0, max_steps): step s landed here (my share, own or gathered);
//   kind 1, [max_steps, 2 max_steps): step 0 is the share multicast source. On the NoC0 exchange path,
//     the writer uses slots 1 and 2 for the local reader's partner coordinates and sum count.
//     Slot 3 signals the first block's NoC 1 reads. Pair zero can signal its second row separately in slot 4.
//   kind 2, [2 max_steps, 3 max_steps): squares arrivals (engine_columns at the reducer, one sum at each peer);
//   kind 3 step 0, at 3 max_steps: the block gate go's source word (the lead's multicast reads it);
//   then [3 max_steps + 1, + max_steps x engine_columns): step s's share of column c in (word s engine_columns + c).
constexpr uint32_t STEP_WORD_BYTES = moe_tail_transport::kStepWordBytes;
constexpr uint32_t STEP_WORDS_BYTES = moe_tail_transport::step_words_bytes(max_steps, engine_columns);
// the word of `kind` for `step` (kind 3: step 0 only); the share-arrival words come after them
FORCE_INLINE uint32_t step_word_offset(uint32_t kind, uint32_t step) {
    return STEP_WORD_BYTES * (kind * max_steps + step);
}
FORCE_INLINE uint32_t share_word_offset(uint32_t step, uint32_t column) {
    return STEP_WORD_BYTES * (3 * max_steps + 1 + step * engine_columns + column);
}
constexpr uint32_t STEP_LANDED = 0, STEP_SHARES = 1, STEP_SQUARES = 2, STEP_BLOCK_GO = 3;

// The K3.1 peer exchange uses one fresh window per block. Every pair has
// max_steps rows, so each window starts at the base of the receive CB.
constexpr uint32_t PARTNER_XY_SLOT = 1, SUM_READY_SLOT = 2;
#if defined(ARCH_BLACKHOLE)
constexpr bool reader_exchange = num_chunks == 4 && num_pairs == 5 && engine_columns == 11 && k_half_tiles == 56 &&
                                 exchange_tiles == 4 && ring_slots >= 3 && (max_steps == 4 || max_steps == 8) &&
                                 row_tiles_per_chunk * num_chunks == max_steps * num_pairs &&
                                 get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks) == resident_blocks &&
                                 (resident_blocks == 1 || pipeline_blocks);
#else
constexpr bool reader_exchange = false;
#endif

// The writer reads the second panel of the first block. With multiple windows,
// it also takes pair zero's first panel so NoC 0 can prefetch weights
// without competing with local input reads on those workers.
constexpr uint32_t INPUT_READY_SLOT = 3;
FORCE_INLINE bool writer_reads_input(uint32_t share_k_first, uint32_t pair) {
    return reader_exchange && (share_k_first >= k_half_tiles / 2 || (pipeline_blocks && pair == 0));
}

// In the pipelined K3.1 schedule pair zero has two local rows. The first
// can enter tilization while reads for the second are still outstanding.
// Slots 3 and 4 are separate from the partner and sum words in slots 1 and 2.
FORCE_INLINE bool publish_rows_separately(uint32_t pair, uint32_t share_tiles) {
    return reader_exchange && pipeline_blocks && finish_workers && max_steps == 8 &&
           get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kFolded &&
           pair == 0 && share_tiles != 0;
}

// At four steps the local input is one 32-row tile per pair. Both networks
// read disjoint slices of each seven-tile share. Reverse the 6/26 split at
// the panel boundary to balance total traffic while staggering the banks.
constexpr bool split_input =
    reader_exchange && max_steps == 4 && resident_blocks == 1 &&
    get_named_compile_time_arg_val(moe_tail_named_args::kTransportMask) == moe_tail_transport::kRectangular;
FORCE_INLINE uint32_t input_reader_rows(uint32_t share_k_first) {
    return share_k_first < k_half_tiles / 2 ? 6 : tt::constants::TILE_HEIGHT - 6;
}
FORCE_INLINE uint32_t input_row(uint32_t index, uint32_t pair, uint32_t share_k_first) {
    return (index + pair + share_k_first / 7) % tt::constants::TILE_HEIGHT;
}

FORCE_INLINE volatile tt_l1_ptr uint32_t* semaphore(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}

// The K3.1 transport skips columns 0 and 5 in the rectangle, 2 and 7 in the folded layout.
// Use their first three steps for five independent, aligned weight flags. The
// reader clears the words before the start gate. No flag is reused within a call.
constexpr bool use_weight_flags(uint32_t mask) {
    return reader_exchange && (finish_workers ? (resident_blocks == 2 && mask == moe_tail_transport::kFolded)
                                              : mask == moe_tail_transport::kRectangular);
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* weight_flag(uint32_t words, uint32_t part) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        words + share_word_offset(part / 2, (finish_workers ? 2 : 0) + (part % 2) * 5));
}
FORCE_INLINE bool weight_ready(bool flags, uint32_t words, uint32_t part) {
    if (flags) {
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
