// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_glue.history: rows 0-2 of the raw history tiles `out` <- rows a + 1 .. a + 3 of [history rows 0-2 | raw rows 0
// .. rows - 1], with the accept count a of a fp32 scalar tile; the other rows are zero.  Everything is read before
// anything is written: `out` may be `history`. Compile-time args: 0 cb, 1 rows, 2 tiles, accessors (accepted, history,
// raw, out).  Runtime args: the four buffers.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

constexpr uint32_t cb = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1),
                   tiles = get_compile_time_arg_val(2);
constexpr auto accepted_args = TensorAccessorArgs<3>();
constexpr auto history_args = TensorAccessorArgs<accepted_args.next_compile_time_args_offset()>();
constexpr auto raw_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<raw_args.next_compile_time_args_offset()>();
constexpr uint32_t held = 3, half = 32, face = 512, tile = 2048, grain = 64;
constexpr uint32_t history_bytes = 2 * grain, raw_bytes = (rows * half + grain - 1) / grain * grain;
constexpr uint32_t face_bytes = history_bytes + raw_bytes;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t at) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
}

void kernel_main() {
    const auto accepted = TensorAccessor(accepted_args, get_arg_val<uint32_t>(0));
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(1));
    const auto raw = TensorAccessor(raw_args, get_arg_val<uint32_t>(2));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3));
    const uint32_t base = get_write_ptr(cb), sources = base + grain, results = sources + 2 * tiles * face_bytes;
    noc_async_read(accepted.get_noc_addr(0), base, grain);
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint64_t from_history = history.get_noc_addr(t), from_raw = raw.get_noc_addr(t);
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t to = sources + (2 * t + f) * face_bytes;
            noc_async_read(from_history + f * face, to, history_bytes);
            noc_async_read(from_raw + f * face, to + history_bytes, raw_bytes);
        }
    }
    for (uint32_t w = 0; w < tiles * tile / 4; ++w) {
        words(results)[w] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const union {
        uint32_t bits;
        float value;
    } count{.bits = words(base)[0]};
    const uint32_t first = static_cast<uint32_t>(count.value) + 1;
    for (uint32_t t = 0; t < tiles; ++t) {
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t from = sources + (2 * t + f) * face_bytes;
            for (uint32_t j = 0; j < held; ++j) {
                const uint32_t row = first + j;
                const uint32_t at = row < held ? from + row * half : from + history_bytes + (row - held) * half;
                for (uint32_t w = 0; w < half / 4; ++w) {
                    words(results + t * tile + f * face + j * half)[w] = words(at)[w];
                }
            }
        }
    }
    settle(results + (tiles - 1) * tile + face + held * half - 4);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_write(results + t * tile, out.get_noc_addr(t), tile);
    }
    noc_async_write_barrier();
}
