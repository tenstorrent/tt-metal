// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The verify rows' commit under the fold: copies prefix slot `accepted` (the state after accepted + 1 rows) into the
// recurrent state; data movement only. The accept count is the fp32 [1, 1, 1, 1] device scalar, read on device so a
// traced replay follows the rewritten value. Per item (head, column tile): the four state tiles (kt, col).
// Compile-time args: 0 rows; then TensorAccessorArgs of accepted, prefix, recurrent.  Runtime args: 0 accepted,
// 1 prefix, 2 recurrent addresses, 3 items, then (head, col) pairs.
// Define PICK_HISTORY: the FIR history advance as well. New history row i (0..2) is logical window row
// m = accepted + 1 + i: old history row m below 3, else qkv row m - 3; rows 3..31 zero (the 0/1 selection matmul's
// result). Accessor args of history and qkv follow; runtime args after the pairs: history and qkv addresses, tiles,
// then tile ids. The history tiles are rewritten in place (each read before its write, one core per tile).
// Define PICK_CAND (the commit-free form): the history is the candidate tile of slot `accepted` (the scan wrote it),
// copied whole; accessor args of history and candidates follow, runtime args after the pairs: history and candidate
// addresses, tiles, then tile ids. With PICK_REVERSE as well, both copies run the other way (the state into prefix slot
// `accepted`, the history into its candidate slot): the seed of the commit-free form from a 1-row state.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_accept = 0, cb_tiles = 1;
constexpr uint32_t rows = get_compile_time_arg_val(0);
// SCAN_HEADS and the projection tile offsets come from gdn_rows_scan/__init__.py (48 // TP_SIZE value heads per device)
constexpr uint32_t value_heads = SCAN_HEADS, head_tiles = 4, head_state_tiles = head_tiles * head_tiles;
constexpr uint32_t fp32_tile_bytes = 4096;
#if defined(PICK_HISTORY) || defined(PICK_CAND)
constexpr uint32_t cb_history = 2;  // page 0: the new tile; page 1: the source rows' face heads
#endif
#if defined(PICK_HISTORY)
constexpr uint32_t bf16_tile_bytes = 2048, face_bytes = 512, row_bytes = 32;
constexpr uint32_t history_head = 128;  // old history rows 0..3 of a face
constexpr uint32_t qkv_head = 256;      // qkv rows 0..7 of a face (the window rows of accepted <= 7)
static_assert(rows <= 8, "the qkv head covers rows 0..7");
#endif
}  // namespace

void kernel_main() {
    constexpr auto accept_args = TensorAccessorArgs<1>();
    constexpr auto prefix_args = TensorAccessorArgs<accept_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t accept_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t prefix_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const auto accept = TensorAccessor(accept_args, accept_addr);
    const auto prefix = TensorAccessor(prefix_args, prefix_addr);
    const auto state = TensorAccessor(state_args, state_addr);
    const Noc noc;

    uint32_t accepted = 0;
    {
        CircularBuffer(cb_accept).reserve_back(1);
        const CoreLocalMem<volatile float> accept_l1(CircularBuffer(cb_accept).get_write_ptr());
        noc.async_read(accept, accept_l1, accept.get_aligned_page_size(), {.page_id = 0}, {});
        noc.async_read_barrier();
        const float value = *accept_l1;
        accepted = value <= 0.0f ? 0u : static_cast<uint32_t>(value);
        if (accepted >= rows) {
            accepted = rows - 1;
        }
    }
    // cb_tiles is scratch: reserved once and never pushed, each item's tiles are read into it and written out of it
    CircularBuffer(cb_tiles).reserve_back(head_tiles);
    const CoreLocalMem<uint32_t> tiles(CircularBuffer(cb_tiles).get_write_ptr());
    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t head = get_arg_val<uint32_t>(arg++);
        const uint32_t col = get_arg_val<uint32_t>(arg++);
#if defined(PICK_REVERSE)
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            noc.async_read(
                state,
                tiles,
                state.get_aligned_page_size(),
                {.page_id = head * head_state_tiles + kt * head_tiles + col},
                {.offset_bytes = kt * fp32_tile_bytes});
        }
        noc.async_read_barrier();
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            noc.async_write(
                tiles,
                prefix,
                prefix.get_aligned_page_size(),
                {.offset_bytes = kt * fp32_tile_bytes},
                {.page_id = (accepted * value_heads + head) * head_state_tiles + kt * head_tiles + col});
        }
#else
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            noc.async_read(
                prefix,
                tiles,
                prefix.get_aligned_page_size(),
                {.page_id = (accepted * value_heads + head) * head_state_tiles + kt * head_tiles + col},
                {.offset_bytes = kt * fp32_tile_bytes});
        }
        noc.async_read_barrier();
        for (uint32_t kt = 0; kt < head_tiles; ++kt) {
            noc.async_write(
                tiles,
                state,
                state.get_aligned_page_size(),
                {.offset_bytes = kt * fp32_tile_bytes},
                {.page_id = head * head_state_tiles + kt * head_tiles + col});
        }
#endif
        noc.async_write_barrier();
    }
#if defined(PICK_HISTORY)
    constexpr auto history_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto qkv_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(arg++));
    const auto qkv = TensorAccessor(qkv_args, get_arg_val<uint32_t>(arg++));
    const uint32_t history_tiles = get_arg_val<uint32_t>(arg++);
    CircularBuffer(cb_history).reserve_back(2);
    const uint32_t fresh = CircularBuffer(cb_history).get_write_ptr();
    const uint32_t heads = fresh + bf16_tile_bytes;
    // heads page: old history face 0 at 0, face 1 at 128; qkv face 0 at 256, face 1 at 512
    const uint32_t old_face[2] = {heads, heads + history_head};
    const uint32_t new_face[2] = {heads + 2 * history_head, heads + 2 * history_head + qkv_head};
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fresh);
    for (uint32_t w = 0; w < bf16_tile_bytes / 4; ++w) {
        words[w] = 0;
    }
    for (uint32_t i = 0; i < history_tiles; ++i) {
        const uint32_t tile = get_arg_val<uint32_t>(arg++);
        for (uint32_t face = 0; face < 2; ++face) {
            noc_async_read(history.get_noc_addr(tile, face * face_bytes), old_face[face], history_head);
            noc_async_read(qkv.get_noc_addr(tile, face * face_bytes), new_face[face], qkv_head);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();  // the RISC loads below must not see the previous tile's lines
        for (uint32_t row = 0; row < 3; ++row) {
            const uint32_t m = accepted + 1 + row;
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t src = m < 3 ? old_face[face] + m * row_bytes : new_face[face] + (m - 3) * row_bytes;
                volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                volatile tt_l1_ptr uint32_t* to =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fresh + face * face_bytes + row * row_bytes);
                for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                    to[w] = from[w];
                }
            }
        }
        noc_async_write(fresh, history.get_noc_addr(tile), bf16_tile_bytes);
        noc_async_write_barrier();
    }
#elif defined(PICK_CAND)
    constexpr uint32_t bf16_tile_bytes = 2048, qkv_column_tiles = 80;
    constexpr auto history_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto cand_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(arg++));
    const auto cand = TensorAccessor(cand_args, get_arg_val<uint32_t>(arg++));
    const uint32_t history_tiles = get_arg_val<uint32_t>(arg++);
    CircularBuffer(cb_history).reserve_back(1);
    const uint32_t staged = CircularBuffer(cb_history).get_write_ptr();
    for (uint32_t i = 0; i < history_tiles; ++i) {
        const uint32_t tile = get_arg_val<uint32_t>(arg++);
        const uint32_t cand_page = accepted * qkv_column_tiles + tile;
#if defined(PICK_REVERSE)
        noc_async_read(history.get_noc_addr(tile), staged, bf16_tile_bytes);
        noc_async_read_barrier();
        noc_async_write(staged, cand.get_noc_addr(cand_page), bf16_tile_bytes);
#else
        noc_async_read(cand.get_noc_addr(cand_page), staged, bf16_tile_bytes);
        noc_async_read_barrier();
        noc_async_write(staged, history.get_noc_addr(tile), bf16_tile_bytes);
#endif
        noc_async_write_barrier();
    }
#endif
}
