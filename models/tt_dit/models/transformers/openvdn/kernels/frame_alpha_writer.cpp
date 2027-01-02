// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for frame_alpha_compute.cpp.
// Sender g: delta1 partial tile o (o = 0..7) to inbox A slot g of column core o, then raises its semaphore 0.
// Column core j: its sum of delta1's tile j to inbox B slot j of every column core (semaphore 1); then alpha's rows
// for the frames t = 0 .. F - 1 (mean row t + first) as row 0 of tile (t, head, c4) of `[F, h, 1, 128]` fp32 (the
// delta solve's alpha), and la's three bf16 parts as tiles (p, r, j) of `[1, 3, 64, h 128]`.
//
// Compile-time args: senders, grid width, then the tensor accessor args of alpha, la parts. Common runtime args: their
// addresses, the 8 column cores' NoC x, y, frames, first, heads. No per-core args: core i of the grid (row-major) is
// sender g = i for i < senders, else column core j = i - senders.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_p1 = 10;
constexpr uint32_t cb_p2 = 11;
constexpr uint32_t cb_p3 = 12;
constexpr uint32_t cb_part = 16;
constexpr uint32_t cb_sum = 17;
constexpr uint32_t cb_alpha = 19;
constexpr uint32_t cb_in_a = 24;
constexpr uint32_t cb_in_b = 25;
constexpr uint32_t COLUMNS = 8;
constexpr uint32_t FACE_BYTES = 1024;  // fp32 16 x 16
constexpr uint32_t ROW_BYTES = 64;     // 16 fp32
}  // namespace

void kernel_main() {
    const uint32_t alpha_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t la_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t senders = get_compile_time_arg_val(0);
    constexpr uint32_t grid_x = get_compile_time_arg_val(1);
    const uint32_t core = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    const uint32_t role = core < senders ? 0 : 1;
    const uint32_t index = role == 0 ? core : core - senders;
    uint32_t xy[COLUMNS][2];
    for (uint32_t c = 0; c < COLUMNS; ++c) {
        xy[c][0] = get_common_arg_val<uint32_t>(2 + 2 * c);
        xy[c][1] = get_common_arg_val<uint32_t>(3 + 2 * c);
    }

    constexpr auto alpha_args = TensorAccessorArgs<2>();
    constexpr auto la_args = TensorAccessorArgs<alpha_args.next_compile_time_args_offset()>();

    Noc noc;
    const uint32_t in_a = DataflowBuffer(cb_in_a).get_write_ptr();
    const uint32_t in_b = DataflowBuffer(cb_in_b).get_write_ptr();

    if (role == 0) {
        DataflowBuffer part(cb_part);
        const uint32_t bytes = part.get_entry_size();
        part.wait_front(COLUMNS);
        for (uint32_t o = 0; o < COLUMNS; ++o) {
            noc_async_write(
                part.get_read_ptr() + o * bytes, get_noc_addr(xy[o][0], xy[o][1], in_a + index * bytes), bytes);
        }
        noc_async_write_barrier();
        for (uint32_t o = 0; o < COLUMNS; ++o) {
            noc_semaphore_inc(get_noc_addr(xy[o][0], xy[o][1], get_semaphore(0)), 1);
        }
        part.pop_front(COLUMNS);
        noc_async_atomic_barrier();
        return;
    }

    DataflowBuffer sum(cb_sum);
    const uint32_t bytes = sum.get_entry_size();
    sum.wait_front(1);
    for (uint32_t c = 0; c < COLUMNS; ++c) {
        noc_async_write(sum.get_read_ptr(), get_noc_addr(xy[c][0], xy[c][1], in_b + index * bytes), bytes);
    }
    noc_async_write_barrier();
    for (uint32_t c = 0; c < COLUMNS; ++c) {
        noc_semaphore_inc(get_noc_addr(xy[c][0], xy[c][1], get_semaphore(1)), 1);
    }
    sum.pop_front(1);

    const uint32_t frames = get_common_arg_val<uint32_t>(2 + 2 * COLUMNS);
    const uint32_t first = get_common_arg_val<uint32_t>(3 + 2 * COLUMNS);
    const uint32_t heads = get_common_arg_val<uint32_t>(4 + 2 * COLUMNS);
    const uint32_t head = index / 4, c4 = index % 4;
    const auto alpha = TensorAccessor(alpha_args, alpha_addr);
    const auto la = TensorAccessor(la_args, la_addr);

    DataflowBuffer alpha_buf(cb_alpha);
    alpha_buf.wait_front(2);
    for (uint32_t t = 0; t < frames; ++t) {
        const uint32_t m = t + first;
        const uint32_t row = m % 32;
        const uint32_t src = (m / 32) * bytes + (row >= 16 ? 2 * FACE_BYTES : 0) + (row % 16) * ROW_BYTES;
        const uint32_t page = (t * heads + head) * 4 + c4;
        noc.async_write(alpha_buf, alpha, ROW_BYTES, {.offset_bytes = src}, {.page_id = page, .offset_bytes = 0});
        noc.async_write(
            alpha_buf,
            alpha,
            ROW_BYTES,
            {.offset_bytes = src + FACE_BYTES},
            {.page_id = page, .offset_bytes = FACE_BYTES});
    }
    noc.async_write_barrier();
    alpha_buf.pop_front(2);

    const uint32_t width = heads * 4;
    DataflowBuffer(cb_p3).wait_front(2);  // pushed last: the compute is done reading p1 and p2
    const uint32_t part_cbs[3] = {cb_p1, cb_p2, cb_p3};
    for (uint32_t p = 0; p < 3; ++p) {
        DataflowBuffer part(part_cbs[p]);
        const uint32_t part_bytes = part.get_entry_size();
        part.wait_front(2);
        for (uint32_t r = 0; r < 2; ++r) {
            noc.async_write(
                part, la, part_bytes, {.offset_bytes = r * part_bytes}, {.page_id = (p * 2 + r) * width + index});
        }
        noc.async_write_barrier();
        part.pop_front(2);
    }
    noc_async_atomic_barrier();
}
