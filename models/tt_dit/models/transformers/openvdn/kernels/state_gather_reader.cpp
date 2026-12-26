// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for state_gather_compute.cpp, one unit (query frame t, head) per core: the 4 bridge selector tiles of t
// (bf16 `[F 4, 1, 32, 32]`, (side, row tile)), la's three parts for the head's columns (bf16 `[1, 3, 64, h 128]`,
// as [p][r][c4]), then per state tile i (16, row-major) the tile before t and the one after: from the prefix /
// suffix bank `[F, h, 128, 128]` fp32 at frame `frame`, from the text state `[1, h, 128, 128]`, or zeros.
//
// Compile-time args: the tensor accessor args of sel, la, prefix, suffix, text (text = prefix without one).
// Common runtime args: their addresses. Runtime args: t, head, heads, before mode, before frame, after mode,
// after frame (mode 0 bank, 1 text state, 2 zeros).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_sel = 0;
constexpr uint32_t cb_la = 1;
constexpr uint32_t cb_state = 2;
constexpr uint32_t TILES = 16;
}  // namespace

void kernel_main() {
    const uint32_t sel_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t la_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t prefix_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t suffix_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t text_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t t = get_arg_val<uint32_t>(0);
    const uint32_t head = get_arg_val<uint32_t>(1);
    const uint32_t heads = get_arg_val<uint32_t>(2);
    const uint32_t mode[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(5)};
    const uint32_t frame[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(6)};

    constexpr auto sel_args = TensorAccessorArgs<0>();
    constexpr auto la_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
    constexpr auto prefix_args = TensorAccessorArgs<la_args.next_compile_time_args_offset()>();
    constexpr auto suffix_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
    constexpr auto text_args = TensorAccessorArgs<suffix_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer sel_buf(cb_sel);
    DataflowBuffer la_buf(cb_la);
    DataflowBuffer state(cb_state);
    const auto sel = TensorAccessor(sel_args, sel_addr);
    const auto la = TensorAccessor(la_args, la_addr);
    const auto prefix = TensorAccessor(prefix_args, prefix_addr);
    const auto suffix = TensorAccessor(suffix_args, suffix_addr);
    const auto text = TensorAccessor(text_args, text_addr);
    const uint32_t bf16_bytes = sel_buf.get_entry_size();
    const uint32_t f32_bytes = state.get_entry_size();

    sel_buf.reserve_back(4);
    for (uint32_t i = 0; i < 4; ++i) {
        noc.async_read(sel, sel_buf, bf16_bytes, {.page_id = t * 4 + i}, {.offset_bytes = i * bf16_bytes});
    }
    la_buf.reserve_back(24);
    const uint32_t width = heads * 4;
    for (uint32_t p = 0; p < 3; ++p) {
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t at = ((p * 2 + r) * 4 + c) * bf16_bytes;
                noc.async_read(
                    la, la_buf, bf16_bytes, {.page_id = (p * 2 + r) * width + head * 4 + c}, {.offset_bytes = at});
            }
        }
    }
    noc.async_read_barrier();
    sel_buf.push_back(4);
    la_buf.push_back(24);

    for (uint32_t i = 0; i < TILES; ++i) {
        state.reserve_back(2);
        for (uint32_t side = 0; side < 2; ++side) {
            const uint32_t at = side * f32_bytes;
            if (mode[side] == 0) {
                const uint32_t page = (frame[side] * heads + head) * TILES + i;
                if (side == 0) {
                    noc.async_read(prefix, state, f32_bytes, {.page_id = page}, {.offset_bytes = at});
                } else {
                    noc.async_read(suffix, state, f32_bytes, {.page_id = page}, {.offset_bytes = at});
                }
            } else if (mode[side] == 1) {
                noc.async_read(text, state, f32_bytes, {.page_id = head * TILES + i}, {.offset_bytes = at});
            } else {
                auto* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(state.get_write_ptr() + at);
                for (uint32_t w = 0; w < f32_bytes / 4; ++w) {
                    z[w] = 0;
                }
            }
        }
        noc.async_read_barrier();
        state.push_back(2);
    }
}
