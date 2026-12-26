// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Row reduce-scatter (row_ccl.h): device d ends with rows 0 .. rows - 1 of the sum over ranks of pages d * tiles .. of
// the partial.  Each RISC packs the slices of the peers on its side (NCRISC also this device's own slice, into its own
// slot) and unicasts each to its owner's slot `rank`.  NCRISC then waits for the peers, copies the line_devices slots
// into the compute CB (pages_per_slot tile pages per slot) and compute sums them; BRISC unpacks the sum.
// With packed_input the partial's packed rows are already in DRAM (one slot-sized page per slice): each slice is one
// read instead of a pack.
// Compile-time args: 0 line_devices, 1 tiles (per slice), 2 face1 offset, 3 staging CB (slot-sized pages), 4 sum
//   input CB (bf16 tiles), 5 sum output CB, 6 packed_input, 7 rows, 8 pages_per_slot, 9 rows_max (the slots' rows),
//   10.. TensorAccessorArgs(partial or packed rows), TensorAccessorArgs(out).
// Runtime args: row_ccl.h's fixed block (in = partial, out = this device's slice), then the fabric connection.

#include "row_ccl.h"

constexpr uint32_t line_devices = get_compile_time_arg_val(0);
constexpr uint32_t tiles = get_compile_time_arg_val(1);
constexpr uint32_t face1_offset = get_compile_time_arg_val(2);
constexpr uint32_t cb_stage = get_compile_time_arg_val(3);
constexpr uint32_t cb_in = get_compile_time_arg_val(4);
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr bool packed_input = get_compile_time_arg_val(6) != 0;
constexpr uint32_t rows = get_compile_time_arg_val(7);
constexpr uint32_t pages_per_slot = get_compile_time_arg_val(8);
constexpr uint32_t rows_max = get_compile_time_arg_val(9);
constexpr uint32_t slot_bytes = tiles * packed_tile_bytes(rows);
constexpr uint32_t slot_stride = slot_stride_bytes(tiles, rows_max);  // the persistent slots' pitch
static_assert(rows <= rows_max, "a slot holds at most rows_max rows");

void kernel_main() {
    RowCclArgs a;
    a.load();
    constexpr auto partial_args = TensorAccessorArgs<10>();
    constexpr auto out_args = TensorAccessorArgs<partial_args.next_compile_time_args_offset()>();
    const auto partial = TensorAccessor(partial_args, a.in_addr);
    const uint32_t call = read_call_counter(a.seq_addr);
    const uint32_t parity = call & 1;
    const uint32_t base = a.slots_addr + parity * line_devices * slot_stride;
    const uint32_t own = base + a.rank * slot_stride;
    const uint32_t stage = get_write_ptr(cb_stage);
    size_t connection_arg = fixed_runtime_args;
    LineSender line;
    line.open<line_devices>(a.rank, connection_arg);
    // packed_input: this RISC's slices land as one read each, under one barrier, before its sends
    const auto read_packed = [&](uint32_t d, uint32_t dst) {
        if constexpr (packed_input) {
            noc_async_read(partial.get_noc_addr(d), dst, slot_bytes);
        }
    };

#if defined(COMPILE_FOR_BRISC)
    for (uint32_t d = a.rank + 1; d < line_devices; ++d) {
        read_packed(d, stage + d * slot_bytes);
    }
    noc_async_read_barrier();
    for (uint32_t d = a.rank + 1; d < line_devices; ++d) {
        const uint32_t src = stage + d * slot_bytes;
        if constexpr (!packed_input) {
            pack_row<rows>(partial, d * tiles, tiles, face1_offset, src);
        }
        send_unicast(line, src, slot_bytes, own, a.data_addr[parity], d - a.rank);
    }
    line.close();

    const auto out = TensorAccessor(out_args, a.out_addr);
    cb_wait_front(cb_out, pages_per_slot);
    unpack_row<rows>(get_read_ptr(cb_out), out, 0, tiles, face1_offset);
    noc_async_write_barrier();
    cb_pop_front(cb_out, pages_per_slot);
    write_call_counter(a.seq_addr, call + 1);
#else
    read_packed(a.rank, own);
    for (uint32_t d = 0; d < a.rank; ++d) {
        read_packed(d, stage + d * slot_bytes);
    }
    if constexpr (!packed_input) {
        pack_row<rows>(partial, a.rank * tiles, tiles, face1_offset, own);
    }
    noc_async_read_barrier();
    for (uint32_t d = 0; d < a.rank; ++d) {
        const uint32_t src = stage + d * slot_bytes;
        if constexpr (!packed_input) {
            pack_row<rows>(partial, d * tiles, tiles, face1_offset, src);
        }
        send_unicast(line, src, slot_bytes, own, a.data_addr[parity], a.rank - d);
    }
    line.close();
    wait_peers<line_devices>(a.data_addr[parity], call);

    const uint32_t page_bytes = get_tile_size(cb_in);
    cb_reserve_back(cb_in, line_devices * pages_per_slot);
    const uint32_t dst = get_write_ptr(cb_in);
    for (uint32_t q = 0; q < line_devices; ++q) {
        noc_async_read(get_noc_addr(base + q * slot_stride), dst + q * pages_per_slot * page_bytes, slot_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, line_devices * pages_per_slot);
#endif
}
