// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter confidence quantization (DSV41_DRAFT_CONFQ), writer (BRISC): column 0 of rows 0 .. R-1 of the uint32 tile, in row order, as the one
// page of the [1, R] row-major output.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_row = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr auto o_args = TensorAccessorArgs<3>();
    Noc noc;
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), R * 4);
    experimental::CB co(cb_out), cr(cb_row);
    co.wait_front(1);
    cr.reserve_back(1);
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(co.get_read_ptr());
    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cr.get_write_ptr());
    for (uint32_t r = 0; r < R; ++r) {
        row[r] = t[((r >> 4) << 9) + ((r & 15) << 4)];  // face (r >> 4) * 2 (256 words each), row r & 15, column 0
    }
    cr.push_back(1);
    cr.wait_front(1);
    noc.async_write(cr, o_acc, R * 4, {.offset_bytes = 0}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write_barrier();
    co.pop_front(1);
}
