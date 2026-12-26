// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One (value head, state column block) item: the slice's four new state pages, then the o rows from the SFPU row
// order (cb_op) to an fp32 tile in face order (rows >= R exact zeros), page head * 4 + block of the output.
// Compile-time args: 0 rows; then TensorAccessorArgs of state_out, out.
// Runtime args: 0 state_out, 1 out addresses, 2 value head, 3 block.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_state_out = 16, cb_op = 17, cb_ostd = 18;
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t blocks = 4, state_pages = 4, fp32_tile_bytes = 4096;
}  // namespace

void kernel_main() {
    const uint32_t state_out_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t block = get_arg_val<uint32_t>(3);

    constexpr auto state_args = TensorAccessorArgs<1>();
    constexpr auto out_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    const auto state_out = TensorAccessor(state_args, state_out_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    // the output tile's zero rows while the compute runs
    CircularBuffer(cb_ostd).reserve_back(1);
    volatile uint32_t* ostd = reinterpret_cast<volatile uint32_t*>(CircularBuffer(cb_ostd).get_write_ptr());
    for (uint32_t k = 0; k < 1024; ++k) {
        ostd[k] = 0;
    }

    CircularBuffer(cb_state_out).wait_front(state_pages);
    for (uint32_t t = 0; t < state_pages; ++t) {
        noc.async_write(
            CircularBuffer(cb_state_out),
            state_out,
            fp32_tile_bytes,
            {.offset_bytes = t * fp32_tile_bytes},
            {.page_id = (head * blocks + block) * state_pages + t});
    }

    CircularBuffer(cb_op).wait_front(1);
    const volatile uint32_t* op = reinterpret_cast<const volatile uint32_t*>(CircularBuffer(cb_op).get_read_ptr());
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            ostd[((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)] =
                op[64 * (r >> 1) + 16 * (c >> 3) + 2 * (c & 7) + (r & 1)];
        }
    }
    noc.async_write(
        CircularBuffer(cb_ostd), out, fp32_tile_bytes, {.offset_bytes = 0}, {.page_id = head * blocks + block});
    noc.async_write_barrier();
    CircularBuffer(cb_state_out).pop_front(state_pages);
    CircularBuffer(cb_op).pop_front(1);
}
