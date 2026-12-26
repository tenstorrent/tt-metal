// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One (value head, state column block) item: the slice's four state pages (16 KB, contiguous), the key head's four
// key and query tiles, the two gate tiles, and the item's v tile, whose R rows go to cb_vp in the SFPU row order
// (row r, column c at word 64 (r / 2) + 16 (c / 8) + 2 (c % 8) + r % 2, fp32).
// Compile-time args: 0 rows; then TensorAccessorArgs of state, keys, queries, values, gates.
// Runtime args: 0 state, 1 keys, 2 queries, 3 values, 4 gates addresses, 5 value head, 6 block.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_state = 0, cb_vp = 1, cb_k = 2, cb_q = 3, cb_gates = 4, cb_vin = 5;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t head_tiles = 4, blocks = 4, state_pages = 4, value_heads_per_key = 3;
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;

template <typename Accessor>
void read_page(const Accessor& tensor, uint32_t cb_id, uint32_t page, uint32_t offset) {
    const Noc noc;
    noc.async_read(
        tensor, CircularBuffer(cb_id), tensor.get_aligned_page_size(), {.page_id = page}, {.offset_bytes = offset});
}
}  // namespace

void kernel_main() {
    const uint32_t state_addr = get_arg_val<uint32_t>(0);
    const uint32_t keys_addr = get_arg_val<uint32_t>(1);
    const uint32_t queries_addr = get_arg_val<uint32_t>(2);
    const uint32_t values_addr = get_arg_val<uint32_t>(3);
    const uint32_t gates_addr = get_arg_val<uint32_t>(4);
    const uint32_t head = get_arg_val<uint32_t>(5);
    const uint32_t block = get_arg_val<uint32_t>(6);

    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto keys_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto queries_args = TensorAccessorArgs<keys_args.next_compile_time_args_offset()>();
    constexpr auto values_args = TensorAccessorArgs<queries_args.next_compile_time_args_offset()>();
    constexpr auto gates_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(state_args, state_addr);
    const auto keys = TensorAccessor(keys_args, keys_addr);
    const auto queries = TensorAccessor(queries_args, queries_addr);
    const auto values = TensorAccessor(values_args, values_addr);
    const auto gates = TensorAccessor(gates_args, gates_addr);
    const Noc noc;

    const uint32_t key_head = head / value_heads_per_key;
    CircularBuffer(cb_state).reserve_back(state_pages);
    CircularBuffer(cb_k).reserve_back(head_tiles);
    CircularBuffer(cb_q).reserve_back(head_tiles);
    CircularBuffer(cb_gates).reserve_back(2);
    CircularBuffer(cb_vin).reserve_back(1);
    read_page(values, cb_vin, head * blocks + block, 0);
    for (uint32_t t = 0; t < state_pages; ++t) {
        read_page(state, cb_state, (head * blocks + block) * state_pages + t, t * fp32_tile_bytes);
    }
    for (uint32_t t = 0; t < head_tiles; ++t) {
        read_page(keys, cb_k, key_head * head_tiles + t, t * bf16_tile_bytes);
        read_page(queries, cb_q, key_head * head_tiles + t, t * bf16_tile_bytes);
    }
    read_page(gates, cb_gates, 0, 0);
    read_page(gates, cb_gates, 1, fp32_tile_bytes);
    noc.async_read_barrier();
    CircularBuffer(cb_state).push_back(state_pages);
    CircularBuffer(cb_k).push_back(head_tiles);
    CircularBuffer(cb_q).push_back(head_tiles);
    CircularBuffer(cb_gates).push_back(2);

    // v rows -> SFPU row order (bf16 -> fp32 is exact)
    CircularBuffer(cb_vp).reserve_back(1);
    volatile uint16_t* vin = reinterpret_cast<volatile uint16_t*>(CircularBuffer(cb_vin).get_write_ptr());
    volatile uint32_t* vp = reinterpret_cast<volatile uint32_t*>(CircularBuffer(cb_vp).get_write_ptr());
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t src = ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
            vp[64 * (r >> 1) + 16 * (c >> 3) + 2 * (c & 7) + (r & 1)] = static_cast<uint32_t>(vin[src]) << 16;
        }
    }
    CircularBuffer(cb_vp).push_back(1);
}
