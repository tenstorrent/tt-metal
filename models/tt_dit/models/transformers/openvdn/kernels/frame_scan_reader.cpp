// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for frame_scan_compute.cpp, core (head, direction, row block r, column tile c). T hi / lo are
// `[F, H, 128, 128]` bf16 tiled, J `[F, H, 128, 128]` fp32, the start state `[1, H, 128, 128]` fp32; matrix (f, head)
// is pages 16 (f H + head) ..
// - the seed tile: the start state's (r, c), or J[first frame]'s (r, c) without one;
// - per update (frame in scan order): T's column c (hi k = 0..3, then lo), J's (r, c), read ahead;
// - per update, after its semaphore shows all four row peers' tiles of the previous step have landed in this core's
//   inbox (a buffer of two halves, written by the peers' writers by step parity), the inbox half to the compute.
//
// Compile-time args: has_start, then the tensor accessor args of T hi, T lo, J, start.
// Common runtime args: their addresses, frames, heads, updates, the grid's width. No per-core args.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_t = 0;
constexpr uint32_t cb_j = 1;
constexpr uint32_t cb_seed = 2;
constexpr uint32_t cb_inbox = 3;
constexpr uint32_t NT = 4;
constexpr uint32_t TILES = 16;
constexpr uint32_t PEERS = 4;
}  // namespace

void kernel_main() {
    const uint32_t t_hi_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t t_lo_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t j_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t start_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t frames = get_common_arg_val<uint32_t>(4);
    const uint32_t heads = get_common_arg_val<uint32_t>(5);
    const uint32_t updates = get_common_arg_val<uint32_t>(6);
    const uint32_t grid_x = get_common_arg_val<uint32_t>(7);
    // No per-core args (each one is host dispatch time on every device in eager mode): the core's place in the scan
    // is its row-major index in the grid, index = 32 head + 16 reverse + 4 r + c.
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t head = index / 32;
    const bool reverse = (index / 16) % 2 != 0;
    const uint32_t r = (index / 4) % 4;
    const uint32_t c = index % 4;

    constexpr bool has_start = get_compile_time_arg_val(0) != 0;
    constexpr auto hi_args = TensorAccessorArgs<1>();
    constexpr auto lo_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();
    constexpr auto j_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset()>();
    constexpr auto start_args = TensorAccessorArgs<j_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer t_buf(cb_t);
    DataflowBuffer j_buf(cb_j);
    DataflowBuffer seed(cb_seed);
    DataflowBuffer inbox(cb_inbox);
    const auto t_hi = TensorAccessor(hi_args, t_hi_addr);
    const auto t_lo = TensorAccessor(lo_args, t_lo_addr);
    const auto j_src = TensorAccessor(j_args, j_addr);
    const auto start = TensorAccessor(start_args, start_addr);
    const uint32_t bf16_bytes = t_buf.get_entry_size();
    const uint32_t f32_bytes = j_buf.get_entry_size();
    const auto frame_at = [&](uint32_t step) { return reverse ? frames - 1 - step : step; };
    const auto matrix = [&](uint32_t f) { return (f * heads + head) * TILES; };

    seed.reserve_back(1);
    if constexpr (has_start) {
        noc.async_read(start, seed, f32_bytes, {.page_id = head * TILES + r * NT + c}, {.offset_bytes = 0});
    } else {
        noc.async_read(j_src, seed, f32_bytes, {.page_id = matrix(frame_at(0)) + r * NT + c}, {.offset_bytes = 0});
    }
    noc.async_read_barrier();
    seed.push_back(1);

    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    const uint32_t first_step = has_start ? 0 : 1;
    // T and J of update u, read one update ahead of the inbox (the buffers hold two updates).
    const auto read_update = [&](uint32_t u) {
        const uint32_t m = matrix(frame_at(first_step + u));
        t_buf.reserve_back(2 * NT);
        j_buf.reserve_back(1);
        for (uint32_t k = 0; k < NT; ++k) {
            noc.async_read(t_hi, t_buf, bf16_bytes, {.page_id = m + k * NT + c}, {.offset_bytes = k * bf16_bytes});
            noc.async_read(
                t_lo, t_buf, bf16_bytes, {.page_id = m + k * NT + c}, {.offset_bytes = (NT + k) * bf16_bytes});
        }
        noc.async_read(j_src, j_buf, f32_bytes, {.page_id = m + r * NT + c}, {.offset_bytes = 0});
        noc.async_read_barrier();
        t_buf.push_back(2 * NT);
        j_buf.push_back(1);
    };
    if (updates > 0) {
        read_update(0);
    }
    for (uint32_t u = 0; u < updates; ++u) {
        if (u + 1 < updates) {
            read_update(u + 1);
        }
        inbox.reserve_back(2 * NT);  // the half the peers write for this step (free: its last use was two steps ago)
        noc_semaphore_wait_min(sem, PEERS * (u + 1));
        inbox.push_back(2 * NT);
    }
    noc_semaphore_set(sem, 0);
}
