// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for readout_prep_compute.cpp. Unit u = (f h + head) RT + rt: q rows 32 rt .. of frame f, head `head`.
//
// q: the raw projection rows `[1, 1, R, h 128]` bf16 tiled, frame f's rows from tile row `row_tile0 + f stride_tiles`
//    (4 column tiles a unit, into cb_q).
// The gate_down rows `[1, 1, R, 128]` bf16 (4 tiles a unit, into cb_d) and, once, gate_up's weight `[128, h 128]`
//    and bias `[1, h 128]` (bias in row 0 of each tile) for this device's heads, bf16.
//
// Compile-time args: the tensor accessor args of q, gate_down, gate_up weight, bias.
// Common runtime args: q, gate_down, weight, bias addresses, heads, RT, row_tile0, stride_tiles.
// Runtime args: first unit, number of units.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_q = 0;
constexpr uint32_t cb_d = 10;
constexpr uint32_t cb_wg = 11;
constexpr uint32_t cb_bg = 12;
constexpr uint32_t HEAD_TILES = 4;
}  // namespace

void kernel_main() {
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wg_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bg_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t heads = get_common_arg_val<uint32_t>(4);
    const uint32_t rt_count = get_common_arg_val<uint32_t>(5);
    const uint32_t row_tile0 = get_common_arg_val<uint32_t>(6);
    const uint32_t stride_tiles = get_common_arg_val<uint32_t>(7);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto d_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto bg_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer q_buf(cb_q);
    DataflowBuffer d_buf(cb_d);
    DataflowBuffer wg_buf(cb_wg);
    DataflowBuffer bg_buf(cb_bg);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto down = TensorAccessor(d_args, d_addr);
    const auto wg = TensorAccessor(wg_args, wg_addr);
    const auto bg = TensorAccessor(bg_args, bg_addr);
    const uint32_t bytes = q_buf.get_entry_size();
    const uint32_t col_tiles = heads * HEAD_TILES;

    wg_buf.reserve_back(col_tiles * HEAD_TILES);
    bg_buf.reserve_back(col_tiles);
    for (uint32_t t = 0; t < col_tiles * HEAD_TILES; ++t) {
        noc.async_read(wg, wg_buf, bytes, {.page_id = t}, {.offset_bytes = t * bytes});
    }
    for (uint32_t t = 0; t < col_tiles; ++t) {
        noc.async_read(bg, bg_buf, bytes, {.page_id = t}, {.offset_bytes = t * bytes});
    }
    noc.async_read_barrier();
    wg_buf.push_back(col_tiles * HEAD_TILES);
    bg_buf.push_back(col_tiles);

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t group = u / rt_count;
        const uint32_t head = group % heads;
        const uint32_t row_tile = row_tile0 + (group / heads) * stride_tiles + u % rt_count;
        // The gate rows first: the compute takes them before the features.
        d_buf.reserve_back(HEAD_TILES);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            noc.async_read(down, d_buf, bytes, {.page_id = row_tile * HEAD_TILES + c}, {.offset_bytes = c * bytes});
        }
        q_buf.reserve_back(HEAD_TILES);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            noc.async_read(
                q,
                q_buf,
                bytes,
                {.page_id = row_tile * col_tiles + head * HEAD_TILES + c},
                {.offset_bytes = c * bytes});
        }
        noc.async_read_barrier();
        d_buf.push_back(HEAD_TILES);
        q_buf.push_back(HEAD_TILES);
    }
}
