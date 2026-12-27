// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_glue.commit, a tile column of the PLE history: tokens 0 .. held - 1 of `history` <- tokens a + 1 .. a + held of
// [history | fresh], with the accept count a of a fp32 scalar tile.  A token's BRANCHES rows are a tile row of their own,
// of which only these rows hold values.  Everything is read before anything is written.
// Compile-time args: 0 cb, 1 held, 2 tiles of a token, accessors (accepted, history, fresh).  Runtime args: the three
// buffers, 3 the column.

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb = get_compile_time_arg_val(0), held = get_compile_time_arg_val(1),
                   tiles = get_compile_time_arg_val(2);
constexpr auto accepted_args = TensorAccessorArgs<3>();
constexpr auto history_args = TensorAccessorArgs<accepted_args.next_compile_time_args_offset()>();
constexpr auto fresh_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
constexpr uint32_t BRANCHES = 4, bytes = BRANCHES * 32, face = 512, grain = 64;

void kernel_main() {
    const auto accepted = TensorAccessor(accepted_args, get_arg_val<uint32_t>(0));
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(1));
    const auto fresh = TensorAccessor(fresh_args, get_arg_val<uint32_t>(2));
    const uint32_t column = get_arg_val<uint32_t>(3), base = get_write_ptr(cb), rows = base + grain;
    noc_async_read(accepted.get_noc_addr(0), base, grain);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const union {
        uint32_t bits;
        float value;
    } count{.bits = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base)};
    const uint32_t first = static_cast<uint32_t>(count.value) + 1;
    for (uint32_t t = 0; t < held; ++t) {
        const uint32_t token = first + t, to = rows + 2 * t * bytes;
        const uint64_t from = token < held ? history.get_noc_addr(token * tiles + column)
                                           : fresh.get_noc_addr((token - held) * tiles + column);
        noc_async_read(from, to, bytes);
        noc_async_read(from + face, to + bytes, bytes);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < held; ++t) {
        const uint64_t to = history.get_noc_addr(t * tiles + column);
        noc_async_write(rows + 2 * t * bytes, to, bytes);
        noc_async_write(rows + (2 * t + 1) * bytes, to + face, bytes);
    }
    noc_async_write_barrier();
}
