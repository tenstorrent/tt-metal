// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Worker writer: drains cb_out tiled pages to grouped DRAM.
// - Skips DRAM writes for tile_rows >= offsets[E_local]/32. `grouped` is NOT
//   pre-zeroed (it comes from a plain create_device_tensor), so those tail rows
//   hold whatever the allocator handed us. That is deliberate: the rows past the
//   last slot are not part of the op contract. moe_ffn_swiglu reads `grouped` only through
//   per-expert slices [offsets[e], offsets[e+1]) and synthesizes its own zeros
//   for the trailing slack; moe_ungroup never receives `grouped` at all (it
//   takes expert_out/plan/offsets/grouped_scores) and skips pad slots via
//   plan[i] == SENTINEL. Zeroing the tail here would be dead DRAM traffic on
//   every step, proportional to the capacity slack. If a future consumer ever
//   reads `grouped` densely over T_cap rows, zero it at that boundary instead.
// - In the last chunk per tile-row, writes only last_chunk_tiles tiles
//   (the remaining are zero-pad from the reader).
// Always pops cb_out to keep the pipeline flowing.
//
// Compile-time args:
//   0: num_chunks
//   1: tiles_per_chunk
//   2: Wt
//   3: e_local
//   4: last_chunk_tiles   (tiles in final chunk; <= tiles_per_chunk)
//   5: stride             (= num_workers; interleaved tile_row step)
//   6: plan_ready_sem_id
//   7+: TensorAccessorArgs for grouped
//   next+: TensorAccessorArgs for offsets
//
// Runtime args:
//   0: grouped_addr
//   1: my_start      — first tile_row this core processes
//   2: my_count      — number of tile_rows
//   3: offsets_addr

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

constexpr uint32_t cb_out = tt::CBIndex::c_2;
constexpr uint32_t cb_offset = tt::CBIndex::c_5;
constexpr uint32_t num_chunks = get_compile_time_arg_val(0);
constexpr uint32_t tiles_per_chunk = get_compile_time_arg_val(1);
constexpr uint32_t Wt = get_compile_time_arg_val(2);
constexpr uint32_t e_local = get_compile_time_arg_val(3);
constexpr uint32_t last_chunk_tiles = get_compile_time_arg_val(4);
constexpr uint32_t stride = get_compile_time_arg_val(5);
constexpr uint32_t plan_ready_sem_id = get_compile_time_arg_val(6);
constexpr auto grouped_args = TensorAccessorArgs<7>();
constexpr auto offsets_args = TensorAccessorArgs<grouped_args.next_compile_time_args_offset()>();
// The accessor chain must consume the host's CT-arg stream exactly. If the
// host was built against a different arg table (scalar added/removed, accessor
// reordered), every accessor base shifts — and when the stray word still
// parses as a config word, the kernel compiles and reads garbage addresses.
static_assert(
    offsets_args.next_compile_time_args_offset() == kernel_compile_time_args.size(),
    "moe_group_worker_writer: compile-time arg count differs from host emission — "
    "rebuild the ttml host library to match this kernel source");

void kernel_main() {
    const uint32_t grouped_addr = get_arg_val<uint32_t>(0);
    const uint32_t my_start = get_arg_val<uint32_t>(1);
    const uint32_t my_count = get_arg_val<uint32_t>(2);
    const uint32_t offsets_addr = get_arg_val<uint32_t>(3);

    // Wait for scan to finish writing plan/counts/offsets.
    volatile tt_l1_ptr uint32_t* plan_ready_sem = get_sem_ptr(plan_ready_sem_id);
    noc_semaphore_wait(plan_ready_sem, 1U);

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto grouped_addrgen = TensorAccessor(grouped_args, grouped_addr, tile_bytes);
    const auto offsets_addrgen = TensorAccessor(offsets_args, offsets_addr);

    cb_reserve_back(cb_offset, 1U);
    uint32_t scratch_addr = get_write_ptr(cb_offset);
    volatile tt_l1_ptr uint32_t* scratch_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr);
    noc_async_read(offsets_addrgen.get_noc_addr(0, 0), scratch_addr, (e_local + 1U) * sizeof(uint32_t));
    noc_async_read_barrier();
    uint32_t max_active_tiles = scratch_buf[e_local] / tt::constants::TILE_HEIGHT;

    // Strided tile-row layout: tile_row = my_start + step*stride.
    // Reader publishes my_active_count per core via cb_ctrl; writer recomputes
    // it independently from the same offsets DRAM (same formula, no shared
    // state between reader and writer).
    uint32_t my_active_count;
    if (my_start >= max_active_tiles) {
        my_active_count = 0U;
    } else {
        my_active_count = (max_active_tiles - my_start + stride - 1U) / stride;
    }
    if (my_active_count > my_count) {
        my_active_count = my_count;
    }

    uint32_t tile_row = my_start;
    for (uint32_t step = 0; step < my_active_count; ++step, tile_row += stride) {
        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            cb_wait_front(cb_out, tiles_per_chunk);
            bool is_last_chunk = (chunk == num_chunks - 1U);
            uint32_t tiles_to_write = is_last_chunk ? last_chunk_tiles : tiles_per_chunk;
            uint32_t src = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < tiles_to_write; ++t) {
                uint32_t c = chunk * tiles_per_chunk + t;
                uint64_t dst_noc = grouped_addrgen.get_noc_addr(tile_row * Wt + c);
                noc_async_write(src + t * tile_bytes, dst_noc, tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, tiles_per_chunk);
        }
    }
}
