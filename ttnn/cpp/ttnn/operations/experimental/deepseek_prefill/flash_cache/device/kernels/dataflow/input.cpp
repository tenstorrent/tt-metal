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
constexpr auto work_args = TensorAccessorArgs<tail_args.next_compile_time_args_offset()>();
constexpr auto committed_args = TensorAccessorArgs<work_args.next_compile_time_args_offset()>();
constexpr auto span_args = TensorAccessorArgs<committed_args.next_compile_time_args_offset()>();
constexpr uint32_t group = 640;
constexpr uint32_t chunk = 5120;
constexpr uint32_t local_tokens = 160;
constexpr uint32_t page = 32;
constexpr uint32_t missing = 0xffffffffu;
}  // namespace

void kernel_main() {
    const uint32_t chip = get_arg_val<uint32_t>(9);
    const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(0), group * 4);
    const auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(1), 12);
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(2), page * 4);
    const auto tokens = TensorAccessor(tokens_args, get_arg_val<uint32_t>(3), local_tokens * 4);
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(4), local_tokens * 4);
    const auto tail = TensorAccessor(tail_args, get_arg_val<uint32_t>(5), 64);
    const auto work = TensorAccessor(work_args, get_arg_val<uint32_t>(6), 12);
    const auto committed = TensorAccessor(committed_args, get_arg_val<uint32_t>(7), 64);
    const auto span = TensorAccessor(span_args, get_arg_val<uint32_t>(8), 12);
    const uint32_t header = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t source = header + 128;
    const uint32_t previous = source + chunk * 4;
    const uint32_t natural = previous + page * 4;
    const uint32_t pos = natural + (chunk + page) * 4;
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
    // A 32-aligned continuation may need the unpublished first half of
    // a 64-token block. Each chip retains its own identical raw ID pages.
    // A completed prefix is never pulled back by this mechanism.
    uint32_t carry = 0;
    if constexpr (serving) {
        if (start % 64) {
            noc_async_read(committed.get_noc_addr(slot), header + 64, 4);
            noc_async_read_barrier();
            carry = record[16] < start ? page : 0;
        }
    }
    const uint32_t compute_start = start - carry;
    const uint32_t valid = cap > compute_start ? cap - compute_start : 0;
    const uint32_t retained = serving ? end / page * page - start : end - start;
    const uint32_t first = slot * (capacity / page) + start / page;
    if (compute_start && chip == 0) {
        noc_async_read(history.get_noc_addr(first - carry / page - 1), previous, page * 4);
    }
    if (carry) {
        noc_async_read(history.get_noc_addr(first - 1), natural, page * 4);
    }
    if (retained % page) {
        noc_async_read(history.get_noc_addr(first + retained / page), natural + retained / page * page * 4, page * 4);
    }
    noc_async_read_barrier();

    // Decode the original rotation before placing the IDs after the carry.
    // At most 5152 IDs fit here, with no more than 5120 entering compute.
    const uint32_t part = group - start % group;
    const uint32_t base = start / group % (chunk / group) * group;
    for (uint32_t i = 0; i < retained; ++i) {
        const uint32_t index =
            i < part ? base + i
                     : (i >= chunk - group + part ? base + i - (chunk - group) : (base + group + i - part) % chunk);
        data[carry + i] = src[index];
    }
    for (uint32_t i = 0; i < retained; i += page) {
        noc_async_write(natural + (carry + i) * 4, history.get_noc_addr(first + i / page), page * 4);
    }
    record[1] = compute_start;
    record[16] = cap;
    noc_async_write(header, work.get_noc_addr(0), 12);
    noc_async_write(header + 64, committed.get_noc_addr(slot), 4);
    noc_async_write_barrier();
    // The MoE block sees the reassembled chunk, with its first live token at row zero.
    record[1] = 0;
    record[2] = valid;
    noc_async_write(header, span.get_noc_addr(0), 12);
    noc_async_write_barrier();
    const uint32_t begin = chip * local_tokens;
    for (uint32_t j = 0; j < 16; ++j) {
        preceding[j] = missing;
    }
    preceding[3] = begin >= valid ? 0 : (valid - begin < local_tokens ? valid - begin : local_tokens);
    if (begin < valid && (chip || compute_start)) {
        for (uint32_t j = 0; j < 3; ++j) {
            preceding[j] = chip ? data[begin - 3 + j] : prefix[page - 3 + j];
        }
    }
    for (uint32_t j = 0; j < local_tokens; ++j) {
        const uint32_t i = begin + j;
        abs_pos[j] = i < valid ? compute_start + i : missing;
        if (i >= valid) {
            data[i] = 0;
        }
    }
    noc_async_write(natural + begin * 4, tokens.get_noc_addr(0), local_tokens * 4);
    noc_async_write(pos, positions.get_noc_addr(0), local_tokens * 4);
    noc_async_write(context, tail.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
