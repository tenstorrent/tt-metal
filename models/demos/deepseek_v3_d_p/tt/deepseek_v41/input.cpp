// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t users = get_compile_time_arg_val(0);
constexpr uint32_t capacity = get_compile_time_arg_val(1);
constexpr bool serving = get_compile_time_arg_val(2);
constexpr auto ids_args = TensorAccessorArgs<3>();
constexpr auto meta_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
constexpr auto history_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto tokens_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
constexpr auto positions_args = TensorAccessorArgs<tokens_args.next_compile_time_args_offset()>();
constexpr auto tail_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
constexpr uint32_t group = 640;
constexpr uint32_t chunk = 5120;
constexpr uint32_t local_tokens = 160;
constexpr uint32_t page = 32;
constexpr uint32_t missing = 0xffffffffu;
}  // namespace

void kernel_main() {
    const uint32_t chip = get_arg_val<uint32_t>(0);
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(1), group * 4);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(2), 12);
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(3), page * 4);
    const auto tokens = TensorAccessor(tokens_args, get_arg_val<uint32_t>(4), local_tokens * 4);
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(5), local_tokens * 4);
    const auto tail = TensorAccessor(tail_args, get_arg_val<uint32_t>(6), 64);
    const uint32_t header = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t source = header + 64;
    const uint32_t previous = source + chunk * 4;
    const uint32_t natural = previous + page * 4;
    const uint32_t pos = natural + chunk * 4;
    const uint32_t context = pos + local_tokens * 4;
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(header);
    auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source);
    auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(natural);
    auto* prefix = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(previous);
    auto* abs_pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos);
    auto* preceding = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(context);

    noc_async_read(meta.get_noc_addr(0), header, 12);
    for (uint32_t i = 0; i < chunk / group; ++i) {
        noc_async_read(ids.get_noc_addr(i), source + i * group * 4, group * 4);
    }
    noc_async_read_barrier();
    const uint32_t slot = record[0], start = record[1], end = record[2];
    // The host validates the wire record before enqueueing. Never address a
    // different slot on a malformed record, even during replay.
    if (slot >= users || start > capacity - chunk || start % page || end <= start || end - start > chunk) {
        return;
    }
    // Keep the acknowledgement range intact. Decode replays the incomplete block.
    const uint32_t cap = serving ? end / 64 * 64 : end;
    const uint32_t valid = cap > start ? cap - start : 0;
    const uint32_t first = slot * (capacity / page) + start / page;
    if (start && chip == 0) {
        noc_async_read(history.get_noc_addr(first - 1), previous, page * 4);
    }
    // A partial final page may contain a still-live suffix. Read before replacing it.
    if (valid % page) {
        noc_async_read(history.get_noc_addr(first + valid / page), natural + valid / page * page * 4, page * 4);
    }
    noc_async_read_barrier();

    // The physical group containing start stores the first fragment followed
    // by the final fragment. The intervening groups are in circular order.
    const uint32_t part = group - start % group;
    const uint32_t base = start / group % (chunk / group) * group;
    for (uint32_t i = 0; i < valid; ++i) {
        const uint32_t index =
            i < part ? base + i
                     : (i >= chunk - group + part ? base + i - (chunk - group) : (base + group + i - part) % chunk);
        data[i] = src[index];
    }
    for (uint32_t i = 0; i < valid; i += page) {
        noc_async_write(natural + i * 4, history.get_noc_addr(first + i / page), page * 4);
    }
    noc_async_write_barrier();
    const uint32_t begin = chip * local_tokens;
    for (uint32_t j = 0; j < 16; ++j) {
        preceding[j] = missing;
    }
    preceding[3] = begin >= valid ? 0 : (valid - begin < local_tokens ? valid - begin : local_tokens);
    if (begin < valid && (chip || start)) {
        for (uint32_t j = 0; j < 3; ++j) {
            preceding[j] = chip ? data[begin - 3 + j] : prefix[page - 3 + j];
        }
    }
    for (uint32_t j = 0; j < local_tokens; ++j) {
        const uint32_t i = begin + j;
        abs_pos[j] = i < valid ? start + i : missing;
        if (i >= valid) {
            data[i] = 0;
        }
    }
    noc_async_write(natural + begin * 4, tokens.get_noc_addr(0), local_tokens * 4);
    noc_async_write(pos, positions.get_noc_addr(0), local_tokens * 4);
    noc_async_write(context, tail.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
