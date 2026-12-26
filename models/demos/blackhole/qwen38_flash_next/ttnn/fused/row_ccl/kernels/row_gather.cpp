// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Row all-gather (row_ccl.h): every device's rows 0 .. rows - 1 of `tiles` bf16 tiles land in the same rows of pages
// rank * tiles .. of the gathered tensor on every device.  NCRISC packs this device's row into its own slot, then
// both RISCs send it (one multicast packet per direction), wait for the peers' slots and unpack half the ranks each.
// Compile-time args: 0 line_devices, 1 tiles, 2 face1 offset, 3 ready semaphore id, 4 done semaphore id, 5 rows,
//   6 rows_max (the slots' rows), 7.. TensorAccessorArgs(local), TensorAccessorArgs(gathered).
// Runtime args: row_ccl.h's fixed block (in = local, out = gathered), then the fabric connection.

#include "row_ccl.h"

constexpr uint32_t line_devices = get_compile_time_arg_val(0);
constexpr uint32_t tiles = get_compile_time_arg_val(1);
constexpr uint32_t face1_offset = get_compile_time_arg_val(2);
constexpr uint32_t ready_semaphore_id = get_compile_time_arg_val(3);
constexpr uint32_t done_semaphore_id = get_compile_time_arg_val(4);
constexpr uint32_t rows = get_compile_time_arg_val(5);
constexpr uint32_t rows_max = get_compile_time_arg_val(6);
constexpr uint32_t slot_bytes = tiles * packed_tile_bytes(rows);
constexpr uint32_t slot_stride = slot_stride_bytes(tiles, rows_max);  // the persistent slots' pitch
static_assert(rows <= rows_max, "a slot holds at most rows_max rows");

void kernel_main() {
    RowCclArgs a;
    a.load();
    constexpr auto local_args = TensorAccessorArgs<7>();
    constexpr auto out_args = TensorAccessorArgs<local_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, a.out_addr);
    const uint32_t call = read_call_counter(a.seq_addr);
    const uint32_t parity = call & 1;
    const uint32_t base = a.slots_addr + parity * line_devices * slot_stride;
    const uint32_t own = base + a.rank * slot_stride;
    Semaphore<> ready(ready_semaphore_id);
    Semaphore<> done(done_semaphore_id);
    size_t connection_arg = fixed_runtime_args;
    LineSender line;
    line.open<line_devices>(a.rank, connection_arg);

#if defined(COMPILE_FOR_BRISC)
    ready.wait(1);
    ready.set(0);
#else
    pack_row<rows>(TensorAccessor(local_args, a.in_addr), 0, tiles, face1_offset, own);
    ready.set(1);
#endif
    if (line.has_peers) {
        send_multicast(line, own, slot_bytes, own, a.data_addr[parity]);
    }
    line.close();
    wait_peers<line_devices>(a.data_addr[parity], call);

#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t first_rank = line_devices / 2, last_rank = line_devices;
#else
    constexpr uint32_t first_rank = 0, last_rank = line_devices / 2;
#endif
    for (uint32_t q = first_rank; q < last_rank; ++q) {
        unpack_row<rows>(base + q * slot_stride, out, q * tiles, tiles, face1_offset);
    }
    noc_async_write_barrier();

#if defined(COMPILE_FOR_BRISC)
    done.wait(1);
    done.set(0);
    write_call_counter(a.seq_addr, call + 1);
#else
    done.set(1);
#endif
}
