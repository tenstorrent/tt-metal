// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// F-QSA (a) K-split variant of kv_row_writer.cpp (NEW file, the original stays the default): the pool row is 544 wide
// [V(256) | ones(32) | K(256)] = 1088 bytes; the ones block (bf16 1.0, 64 bytes after the value tiles) is written into
// the L1 row each time (constant, no extra synchronisation), the key tiles 8..15 land 64 bytes later. Same CB protocol,
// same handoffs; only the row layout and the write size differ.
//
// B2-QSA (new file, replaces main_tail's staging reader / compute / writer through the KVStage hook of
// qsa_block.main_tail): one core per live lane writes the lane's packed KV row [v | k] (1024 bytes) straight into its
// cache row. No staging tiles, no 32-row slab, no compute kernel: the lane's row of the 16 pack tiles (value tiles 0..7
// read from the projection here, the key's rotated tile 8..9 and normalized tiles 10..15 handed over by the key cores,
// see main_tail_writer_rope / main_tail_writer_norm role 1) is gathered chunk by chunk into a row-major row.
// (-0.0 is not canonicalized to +0.0 as main's one-hot select does.)
// Compile-time args: TensorAccessorArgs value (the projection), row_index (uint32 ROW_MAJOR [1, 1, 1, >= lane + 1]),
// cache (ROW_MAJOR [.., 512]). Runtime args: 0 value, 1 row_index, 2 cache addresses, 3 first tile of the value in the
// projection, 4 lane (tile row; also the row_index element).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "main_tail_cbs.h"

using namespace main_tail;

void kernel_main() {
    const uint32_t value_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_index_addr = get_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t value_first_tile = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(4);
    constexpr auto value_args = TensorAccessorArgs<0>();
    constexpr auto row_index_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<row_index_args.next_compile_time_args_offset()>();
    const auto value = TensorAccessor(value_args, value_addr);
    const auto row_index = TensorAccessor(row_index_args, row_index_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);

    CircularBuffer(cb_pack).reserve_back(pack_tiles);
    CircularBuffer(cb_rm).reserve_back(pack_tiles);
    CircularBuffer(cb_pos_r).reserve_back(1);
    // all three are scratch: reserved once and never pushed (the key cores write pack tiles 8..15 into cb_pack at the
    // same address on this core)
    const uint32_t pack_l1 = CircularBuffer(cb_pack).get_write_ptr();
    const uint32_t row_l1 = CircularBuffer(cb_rm).get_write_ptr();
    const uint32_t index_l1 = CircularBuffer(cb_pos_r).get_write_ptr();
    noc.async_read(row_index, CoreLocalMem<uint32_t>(index_l1), row_index.get_aligned_page_size(), {.page_id = 0}, {});
    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_read(
            value,
            CoreLocalMem<uint32_t>(pack_l1),
            value.get_aligned_page_size(),
            {.page_id = value_first_tile + c},
            {.offset_bytes = c * tile_bytes});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    key_rotated_handoff.wait_min(1);
    key_normalized_handoff.wait_min(1);
    invalidate_l1_cache();

    constexpr uint32_t ones_bytes = 64, ones_words = ones_bytes / 4, one_pair = 0x3F803F80u;  // two bf16 1.0
    const CoreLocalMem<volatile uint32_t> row(row_l1);
    for (uint32_t k = 0; k < ones_words; ++k) {
        row[head_tiles * 2 * (half_row_bytes / 4) + k] = one_pair;
    }
    for (uint32_t t = 0; t < pack_tiles; ++t) {
        for (uint32_t half = 0; half < 2; ++half) {
            const CoreLocalMem<const volatile uint32_t> src(pack_l1 + t * tile_bytes + chunk_offset(lane, half));
            const uint32_t dst = (t * 2 + half) * (half_row_bytes / 4) + (t >= head_tiles ? ones_words : 0);
            for (uint32_t k = 0; k < half_row_bytes / 4; ++k) {
                row[dst + k] = src[k];
            }
        }
    }
    const CoreLocalMem<const volatile uint32_t> index(index_l1);
    noc.async_write(
        row, cache, pack_tiles * 2 * half_row_bytes + ones_bytes, {}, {.page_id = index[lane], .offset_bytes = 0});
    noc.async_write_barrier();
    key_rotated_handoff.set(0);
    key_normalized_handoff.set(0);
}
