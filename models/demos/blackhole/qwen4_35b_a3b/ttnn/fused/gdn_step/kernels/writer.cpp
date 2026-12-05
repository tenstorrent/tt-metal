// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per (lane, head) item: the 16 new state tiles to the lane's state and the head's 4 gated tiles to the output (whole
// tiles when rows == 1, else only the lane's row of each tile).
// Compile-time args: 0 rows; then TensorAccessorArgs of state and out.  Runtime args: 0 state, 1 out addresses, then
// items, then (lane, head) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

#ifndef GDN_STATE_IN_WRITER
#define GDN_STATE_IN_WRITER 0
#endif

namespace {
constexpr uint32_t cb_state = 7, cb_outs = 25, cb_outg = 26;
constexpr bool state_in_writer = GDN_STATE_IN_WRITER;
#ifndef GDN_VALUE_HEADS
#error "gdn_step writer needs -DGDN_VALUE_HEADS"
#endif
constexpr uint32_t value_heads = GDN_VALUE_HEADS, head_tiles = 4, head_state_tiles = 16;
#ifndef GDN_ABLATE
#define GDN_ABLATE 0
#endif
constexpr bool skip_state_read = GDN_ABLATE & 4,
               skip_state_write = GDN_ABLATE & 16;  // perf ablation only, see reader.cpp
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, face_bytes = 512, half_row_bytes = 32;
}  // namespace

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    uint32_t arg = 0;
    const uint32_t state_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t items = get_arg_val<uint32_t>(arg++);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    if constexpr (state_in_writer) {
        // Stream every item's state in right away (the compute pops them in order): the DRAM reads overlap the conv and
        // the earlier items' recurrence instead of waiting for them.
        for (uint32_t item = 0; item < items; ++item) {
            const uint32_t lane = get_arg_val<uint32_t>(arg + 2 * item);
            const uint32_t head = get_arg_val<uint32_t>(arg + 2 * item + 1);
            CircularBuffer cb(cb_state);
            cb.reserve_back(head_state_tiles);
            for (uint32_t t = 0; t < (skip_state_read ? 0 : head_state_tiles); ++t) {
                noc.async_read(
                    state,
                    cb,
                    state.get_aligned_page_size(),
                    {.page_id = (lane * value_heads + head) * head_state_tiles + t},
                    {.offset_bytes = t * fp32_tile_bytes});
            }
            noc.async_read_barrier();
            cb.push_back(head_state_tiles);
        }
    }

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t lane = get_arg_val<uint32_t>(arg++);
        const uint32_t head = get_arg_val<uint32_t>(arg++);

        CircularBuffer(cb_outs).wait_front(head_state_tiles);
        for (uint32_t t = 0; t < (skip_state_write ? 0 : head_state_tiles); ++t) {
            noc.async_write(
                CircularBuffer(cb_outs),
                state,
                state.get_aligned_page_size(),
                {.offset_bytes = t * fp32_tile_bytes},
                {.page_id = (lane * value_heads + head) * head_state_tiles + t});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outs).pop_front(head_state_tiles);

        CircularBuffer(cb_outg).wait_front(head_tiles);
        for (uint32_t c = 0; c < head_tiles; ++c) {
            const uint32_t page = head * head_tiles + c;
            const uint32_t tile_offset = c * bf16_tile_bytes;
            if constexpr (rows == 1) {
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    out.get_aligned_page_size(),
                    {.offset_bytes = tile_offset},
                    {.page_id = page});
            } else {
                // the lane's tile row: its left 16 columns at row_offset, the right 16 one face further
                const uint32_t row_offset = ((lane >> 4) * 2) * face_bytes + (lane & 15) * half_row_bytes;
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset},
                    {.page_id = page, .offset_bytes = row_offset});
                noc.async_write(
                    CircularBuffer(cb_outg),
                    out,
                    half_row_bytes,
                    {.offset_bytes = tile_offset + row_offset + face_bytes},
                    {.page_id = page, .offset_bytes = row_offset + face_bytes});
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_outg).pop_front(head_tiles);
    }
}
