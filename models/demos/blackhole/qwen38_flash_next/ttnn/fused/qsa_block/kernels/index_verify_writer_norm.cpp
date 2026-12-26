// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_verify, norm core writer: the normalized query's RoPE tiles (0, 1 and swapped) to the rope core and tiles 2, 3
// into the index query; the raw key rows into raw_rows; the pooled keys' RoPE tiles to the rope core once it has room,
// and rows b < blocks of the pooled keys' tiles 2, 3 into compressed cache rows index_b.
// Compile-time args: 0 blocks, then TensorAccessorArgs: index query, raw rows, cache, index 0, index 1.
// Runtime args: 0 index query, 1 raw rows, 2 cache, 3 index 0, 4 index 1 addresses, 5 peer x, 6 peer y.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "index_verify_rows.h"
#include "main_tail_started.h"

using namespace index_verify;

namespace {
// The front tiles 0, 1 of `normed_cb` to the peer's in CB (in order) and rot CB (swapped: tile 1, then tile 0).
FORCE_INLINE void hand_off_rope_tiles(
    const Noc& noc, uint32_t normed_cb, uint32_t peer_x, uint32_t peer_y, uint32_t peer_in, uint32_t peer_rot) {
    noc.async_write(
        CircularBuffer(normed_cb),
        UnicastEndpoint{},
        rope_tiles * tile_bytes,
        {},
        {.noc_x = peer_x, .noc_y = peer_y, .addr = peer_in});
    noc.async_write(
        CircularBuffer(normed_cb),
        UnicastEndpoint{},
        tile_bytes,
        {.offset_bytes = tile_bytes},
        {.noc_x = peer_x, .noc_y = peer_y, .addr = peer_rot});
    noc.async_write(
        CircularBuffer(normed_cb),
        UnicastEndpoint{},
        tile_bytes,
        {},
        {.noc_x = peer_x, .noc_y = peer_y, .addr = peer_rot + tile_bytes});
}
}  // namespace

void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    constexpr auto raw_rows_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<raw_rows_args.next_compile_time_args_offset()>();
    constexpr auto index0_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto index1_args = TensorAccessorArgs<index0_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const auto raw_rows = TensorAccessor(raw_rows_args, get_arg_val<uint32_t>(1));
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(2));
    const auto index0 = TensorAccessor(index0_args, get_arg_val<uint32_t>(3));
    const auto index1 = TensorAccessor(index1_args, get_arg_val<uint32_t>(4));
    const uint32_t peer_x = get_arg_val<uint32_t>(5);
    const uint32_t peer_y = get_arg_val<uint32_t>(6);
    const Noc noc;
    // this core's room counter, and the rope core's (the peer's) query / key hand-off counters
    Semaphore<> rope_ready(ready_semaphore_id), query_handoff(query_semaphore_id), key_handoff(key_semaphore_id);
    // the peer's CBs sit at the same L1 addresses (every CB is declared on both cores and these are unused here)
    const uint32_t peer_in_q = CircularBuffer(cb_in_q).get_write_ptr();
    const uint32_t peer_rot_q = CircularBuffer(cb_rot_q).get_write_ptr();
    const uint32_t peer_in_k = CircularBuffer(cb_in_k).get_write_ptr();
    const uint32_t peer_rot_k = CircularBuffer(cb_rot_k).get_write_ptr();
    CircularBuffer(cb_stage).reserve_back(1);  // scratch: reserved once and never pushed
    const uint32_t stage_l1 = (CircularBuffer(cb_stage).get_write_ptr() + 63) & ~uint32_t{63};
    const uint32_t index_l1 = read_block_indices(noc, index0, index1, blocks);

    started_wait(1);  // the rope core runs this program
    CircularBuffer(cb_nq).wait_front(head_tiles);
    hand_off_rope_tiles(noc, cb_nq, peer_x, peer_y, peer_in_q, peer_rot_q);
    for (uint32_t c = rope_tiles; c < head_tiles; ++c) {
        noc.async_write(
            CircularBuffer(cb_nq), out, out.get_aligned_page_size(), {.offset_bytes = c * tile_bytes}, {.page_id = c});
    }
    noc.async_write_barrier();
    query_handoff.up(noc, peer_x, peer_y, 1);
    CircularBuffer(cb_nq).pop_front(head_tiles);

    CircularBuffer(cb_rawout).wait_front(head_tiles);
    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_write(
            CircularBuffer(cb_rawout),
            raw_rows,
            raw_rows.get_aligned_page_size(),
            {.offset_bytes = c * tile_bytes},
            {.page_id = c});
    }

    CircularBuffer(cb_nk).wait_front(head_tiles);
    rope_ready.wait_min(1);
    hand_off_rope_tiles(noc, cb_nk, peer_x, peer_y, peer_in_k, peer_rot_k);
    noc.async_write_barrier();
    key_handoff.up(noc, peer_x, peer_y, 1);
    CircularBuffer(cb_rawout).pop_front(head_tiles);
    const uint32_t key_l1 = CircularBuffer(cb_nk).get_read_ptr();
    write_cache_rows(
        noc, cache, key_l1 + rope_tiles * tile_bytes, stage_l1, head_tiles - rope_tiles, rope_tiles, index_l1, blocks);
    CircularBuffer(cb_nk).pop_front(head_tiles);
    rope_ready.set(0);
    noc.async_atomic_barrier();
}
