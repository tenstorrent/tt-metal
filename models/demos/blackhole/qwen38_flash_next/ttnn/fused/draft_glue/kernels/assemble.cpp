// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_glue.assemble: the end of a draft body.  From the verify readback row [a, t', d_1, argmaxes ..] and one lane
// per further draft: tokens = [t', d_1 .. d_k, sentinel ..] as the pass row's tail and as row 0 of the fp32 token tile,
// and the draft lanes [d_1 .. d_k, sentinel ..] (32 lanes each). Compile-time args: 0 cb, 1 further drafts, 2 readback
// lanes, 3 sentinel bits, accessors (readback, one draft lane, pass row, token tile, draft lanes).  Runtime args: the
// readback, the pass row, the token tile, the draft lanes, the drafts.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

constexpr uint32_t cb = get_compile_time_arg_val(0), further = get_compile_time_arg_val(1);
constexpr uint32_t width = get_compile_time_arg_val(2), sentinel = get_compile_time_arg_val(3);
constexpr auto readback_args = TensorAccessorArgs<4>();
constexpr auto draft_args = TensorAccessorArgs<readback_args.next_compile_time_args_offset()>();
constexpr auto pass_args = TensorAccessorArgs<draft_args.next_compile_time_args_offset()>();
constexpr auto tile_args = TensorAccessorArgs<pass_args.next_compile_time_args_offset()>();
constexpr auto lanes_args = TensorAccessorArgs<tile_args.next_compile_time_args_offset()>();
constexpr uint32_t lanes = 32, grain = 64, tile_bytes = 4096, face_words = 256;
constexpr uint32_t pass_words = width + lanes, pass_bytes = (pass_words * 4 + grain - 1) / grain * grain;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t at) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
}

void kernel_main() {
    const uint32_t row = get_write_ptr(cb), draft = row + pass_bytes, tile = draft + further * grain;
    const uint32_t shifted = tile + tile_bytes;
    noc_async_read(TensorAccessor(readback_args, get_arg_val<uint32_t>(0)).get_noc_addr(0), row, width * 4);
    for (uint32_t i = 0; i < further; ++i) {
        noc_async_read(TensorAccessor(draft_args, get_arg_val<uint32_t>(4 + i)).get_noc_addr(0), draft + i * grain, 4);
    }
    for (uint32_t w = 0; w < tile_bytes / 4; ++w) {
        words(tile)[w] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t tokens[lanes + 1];
    for (uint32_t i = 0; i <= lanes; ++i) {
        tokens[i] = i < 2 ? words(row)[1 + i] : i < 2 + further ? words(draft + (i - 2) * grain)[0] : sentinel;
    }
    for (uint32_t i = 0; i < lanes; ++i) {
        words(row)[width + i] = tokens[i];
        words(tile)[i < 16 ? i : face_words + i - 16] = tokens[i];
        words(shifted)[i] = tokens[i + 1];
    }
    settle(shifted + (lanes - 1) * 4);
    noc_async_write(row, TensorAccessor(pass_args, get_arg_val<uint32_t>(1)).get_noc_addr(0), pass_words * 4);
    noc_async_write(tile, TensorAccessor(tile_args, get_arg_val<uint32_t>(2)).get_noc_addr(0), tile_bytes);
    noc_async_write(shifted, TensorAccessor(lanes_args, get_arg_val<uint32_t>(3)).get_noc_addr(0), lanes * 4);
    noc_async_write_barrier();
}
