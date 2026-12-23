// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn threshold computation reader kernel.
//
// Parallelizes across heads (each core owns a contiguous slice of heads [head_start, head_start + head_count)).
// Once per core: resolves logical_n (from logical_n_tensor when HAS_LOGICAL_N_TENSOR == 1, else runtime arg),
// derives exact N_valid across all ring_size shards, publishes inv_n_bits via cb_meta, and builds constant L1 tiles
// (ones, plus ones_f32 for diag or eye / eye_f32 / col_ones_f32 for exact).
// For each owned head: streams kc[h] in TRID-pipelined KC_BATCH-row slots into cb_kc, then streams q_bar[h]
// row-by-row with TRID pipelining into cb_q_bar.
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_BLOCK_TILES, 2 TOTAL_K_BLOCK_TILES, 3 HEAD_DIM_TILES,
//   4 RING_SIZE, 5 LOCAL_SEQ_LEN, 6 BLOCK_SIZE, 7 GRID_X, 8 GRID_Y,
//   9 IS_EXACT, 10 HAS_LOGICAL_N_TENSOR, 11 KC_BATCH,
//   then TensorAccessorArgs of q_bar, kc [, logical_n_tensor].
// Common runtime args:
//   0 q_bar addr, 1 kc addr, 2 logical_n (or logical_n_tensor addr).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "metadata_scalar_read.hpp"

namespace {

constexpr uint32_t cb_kc = 0;
constexpr uint32_t cb_q_bar = 1;
constexpr uint32_t cb_ones = 2;
constexpr uint32_t cb_meta = 3;
// Diag-only constant CB
constexpr uint32_t cb_ones_f32 = 5;
// Exact-only constant CBs
constexpr uint32_t cb_eye = 5;
constexpr uint32_t cb_eye_f32 = 6;
constexpr uint32_t cb_col_ones_f32 = 7;

constexpr uint32_t PIPELINE_SLOTS = 3;
constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_TILE_BYTES = 4096;
constexpr uint16_t BF16_ONE = 0x3F80u;
constexpr uint32_t FP32_ONE = 0x3F800000u;

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

inline uint32_t tile_elem(uint32_t row, uint32_t col) {
    const uint32_t face = ((row >> 4) << 1) | (col >> 4);
    return face * 256 + (row & 15) * 16 + (col & 15);
}

inline uint32_t f32_to_u32(float x) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t NUM_HEADS = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD_BLOCK_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t TOTAL_K_BLOCK_TILES = get_compile_time_arg_val(2);
    constexpr uint32_t HEAD_DIM_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t RING_SIZE = get_compile_time_arg_val(4);
    constexpr uint32_t LOCAL_SEQ_LEN = get_compile_time_arg_val(5);
    constexpr uint32_t BLOCK_SIZE = get_compile_time_arg_val(6);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(7);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(8);
    constexpr uint32_t IS_EXACT = get_compile_time_arg_val(9);
    constexpr uint32_t HAS_LOGICAL_N_TENSOR = get_compile_time_arg_val(10);
    constexpr uint32_t KC_BATCH = get_compile_time_arg_val(11);

    constexpr auto q_bar_args = TensorAccessorArgs<12>();
    constexpr auto kc_args = TensorAccessorArgs<q_bar_args.next_compile_time_args_offset()>();

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    const uint32_t head_start = core_index * NUM_HEADS / NUM_CORES;
    const uint32_t head_count = (core_index + 1) * NUM_HEADS / NUM_CORES - head_start;
    if (head_count == 0) {
        return;
    }

    const auto q_bar_acc = TensorAccessor(q_bar_args, get_common_arg_val<uint32_t>(0));
    const auto kc_acc = TensorAccessor(kc_args, get_common_arg_val<uint32_t>(1));

    Noc noc;
    CircularBuffer meta_cb(cb_meta);
    meta_cb.reserve_back(1);
    const uint32_t meta_addr = meta_cb.get_write_ptr();

    uint32_t logical_n = 0;
    if constexpr (HAS_LOGICAL_N_TENSOR) {
        constexpr auto logical_n_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
        logical_n = trace_metadata::read_metadata_scalar_u32(
            noc, logical_n_args, get_common_arg_val<uint32_t>(2), meta_addr);
    } else {
        logical_n = get_common_arg_val<uint32_t>(2);
    }

    // Count valid (non-empty) blocks across all shards in the ring.
    uint32_t n_valid = 0;
    for (uint32_t s = 0; s < RING_SIZE; ++s) {
        const uint64_t shard_start = static_cast<uint64_t>(s) * LOCAL_SEQ_LEN;
        if (static_cast<uint64_t>(logical_n) > shard_start) {
            const uint64_t rem = static_cast<uint64_t>(logical_n) - shard_start;
            const uint32_t shard_live = rem < LOCAL_SEQ_LEN ? static_cast<uint32_t>(rem) : LOCAL_SEQ_LEN;
            n_valid += (shard_live + BLOCK_SIZE - 1u) / BLOCK_SIZE;
        }
    }
    if (n_valid == 0) {
        n_valid = 1;
    }
    const uint32_t inv_n_bits = f32_to_u32(1.0f / static_cast<float>(n_valid));

    {
        CoreLocalMem<volatile uint32_t> meta_words(meta_addr);
        meta_words[0] = inv_n_bits;
        [[maybe_unused]] const uint32_t meta_fence = meta_words[0];
    }
    meta_cb.push_back(1);

    // Build constant tiles once per core (never popped by compute).
    CircularBuffer ones_cb(cb_ones);
    ones_cb.reserve_back(1);
    const uint32_t ones_addr = ones_cb.get_write_ptr();
    noc.async_write_zeros(CoreLocalMem<uint32_t>(ones_addr), BF16_TILE_BYTES);

    uint32_t ones_f32_addr = 0;
    uint32_t eye_addr = 0;
    uint32_t eye_f32_addr = 0;
    uint32_t col_ones_f32_addr = 0;

    if constexpr (IS_EXACT == 0) {
        CircularBuffer ones_f32_cb(cb_ones_f32);
        ones_f32_cb.reserve_back(1);
        ones_f32_addr = ones_f32_cb.get_write_ptr();
        noc.async_write_zeros(CoreLocalMem<uint32_t>(ones_f32_addr), FP32_TILE_BYTES);
    } else {
        CircularBuffer eye_cb(cb_eye);
        CircularBuffer eye_f32_cb(cb_eye_f32);
        CircularBuffer col_ones_f32_cb(cb_col_ones_f32);
        eye_cb.reserve_back(1);
        eye_f32_cb.reserve_back(1);
        col_ones_f32_cb.reserve_back(1);
        eye_addr = eye_cb.get_write_ptr();
        eye_f32_addr = eye_f32_cb.get_write_ptr();
        col_ones_f32_addr = col_ones_f32_cb.get_write_ptr();
        noc.async_write_zeros(CoreLocalMem<uint32_t>(eye_addr), BF16_TILE_BYTES);
        noc.async_write_zeros(CoreLocalMem<uint32_t>(eye_f32_addr), FP32_TILE_BYTES);
        noc.async_write_zeros(CoreLocalMem<uint32_t>(col_ones_f32_addr), FP32_TILE_BYTES);
    }

    noc.write_zeros_l1_barrier();

    // Populate cb_ones (row 0 = 1.0 in bf16).
    {
        CoreLocalMem<volatile uint16_t> elems(ones_addr);
        for (uint32_t col = 0; col < 32; ++col) {
            elems[tile_elem(0, col)] = BF16_ONE;
        }
    }
    ones_cb.push_back(1);

    if constexpr (IS_EXACT == 0) {
        CoreLocalMem<volatile uint32_t> elems(ones_f32_addr);
        for (uint32_t col = 0; col < 32; ++col) {
            elems[tile_elem(0, col)] = FP32_ONE;
        }
        CircularBuffer(cb_ones_f32).push_back(1);
    } else {
        CoreLocalMem<volatile uint16_t> eye_elems(eye_addr);
        CoreLocalMem<volatile uint32_t> eye_f32_elems(eye_f32_addr);
        CoreLocalMem<volatile uint32_t> col_ones_elems(col_ones_f32_addr);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t diag_idx = tile_elem(r, r);
            eye_elems[diag_idx] = BF16_ONE;
            eye_f32_elems[diag_idx] = FP32_ONE;
            col_ones_elems[tile_elem(r, 0)] = FP32_ONE;
        }
        CircularBuffer(cb_eye).push_back(1);
        CircularBuffer(cb_eye_f32).push_back(1);
        CircularBuffer(cb_col_ones_f32).push_back(1);
    }

    CircularBuffer kc_cb(cb_kc);
    CircularBuffer q_bar_cb(cb_q_bar);
    const uint32_t kc_tile_bytes = kc_cb.get_tile_size();
    constexpr uint32_t KC_SLOT_TILES = KC_BATCH * HEAD_DIM_TILES;
    const uint32_t kc_slot_bytes = KC_SLOT_TILES * kc_tile_bytes;
    const uint32_t kc_cb_base = kc_cb.get_write_ptr();
    const uint32_t kc_cb_bytes = PIPELINE_SLOTS * kc_slot_bytes;

    const uint32_t q_slot_bytes = HEAD_DIM_TILES * BF16_TILE_BYTES;
    const uint32_t q_cb_base = q_bar_cb.get_write_ptr();
    const uint32_t q_cb_bytes = PIPELINE_SLOTS * q_slot_bytes;

    for (uint32_t head = head_start; head < head_start + head_count; ++head) {
        // 1. Stream kc[head] in TRID-pipelined KC_BATCH-row slots (overlapping DRAM read b+1 with compute b).
        bool kc_pending = false;
        uint32_t kc_pending_trid = 2;
        for (uint32_t t0 = 0; t0 < TOTAL_K_BLOCK_TILES; t0 += KC_BATCH) {
            const uint32_t rows = min_u(KC_BATCH, TOTAL_K_BLOCK_TILES - t0);
            kc_cb.reserve_back(2u * KC_SLOT_TILES);
            uint32_t dst_base = kc_cb.get_write_ptr();
            if (kc_pending) {
                dst_base += kc_slot_bytes;
                if (dst_base >= kc_cb_base + kc_cb_bytes) {
                    dst_base -= kc_cb_bytes;
                }
            }
            const uint32_t trid = kc_pending ? (3u - kc_pending_trid) : 1u;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t page_base = (head * TOTAL_K_BLOCK_TILES + t0 + r) * HEAD_DIM_TILES;
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    noc.async_read<NocOptions::TXN_ID>(
                        kc_acc,
                        CoreLocalMem<uint32_t>(dst_base + (r * HEAD_DIM_TILES + d) * kc_tile_bytes),
                        kc_tile_bytes,
                        {.page_id = page_base + d},
                        {},
                        {.trid = trid});
                }
            }
            if (kc_pending) {
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = kc_pending_trid});
                kc_cb.push_back(KC_SLOT_TILES);
            }
            kc_pending = true;
            kc_pending_trid = trid;
        }
        if (kc_pending) {
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = kc_pending_trid});
            kc_cb.push_back(KC_SLOT_TILES);
        }

        // 2. Stream q_bar[head] row-by-row with TRID pipelining.
        bool q_pending = false;
        uint32_t q_pending_trid = 2;
        for (uint32_t qt = 0; qt < SHARD_BLOCK_TILES; ++qt) {
            q_bar_cb.reserve_back(2u * HEAD_DIM_TILES);
            uint32_t dst_base = q_bar_cb.get_write_ptr();
            if (q_pending) {
                dst_base += q_slot_bytes;
                if (dst_base >= q_cb_base + q_cb_bytes) {
                    dst_base -= q_cb_bytes;
                }
            }
            const uint32_t trid = q_pending ? (3u - q_pending_trid) : 1u;
            const uint32_t page_base = (head * SHARD_BLOCK_TILES + qt) * HEAD_DIM_TILES;
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                noc.async_read<NocOptions::TXN_ID>(
                    q_bar_acc,
                    CoreLocalMem<uint32_t>(dst_base + d * BF16_TILE_BYTES),
                    BF16_TILE_BYTES,
                    {.page_id = page_base + d},
                    {},
                    {.trid = trid});
            }
            if (q_pending) {
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = q_pending_trid});
                q_bar_cb.push_back(HEAD_DIM_TILES);
            }
            q_pending = true;
            q_pending_trid = trid;
        }
        if (q_pending) {
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = q_pending_trid});
            q_bar_cb.push_back(HEAD_DIM_TILES);
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}
