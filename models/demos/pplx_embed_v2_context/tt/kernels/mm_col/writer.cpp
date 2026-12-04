// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 2D column-group row-owning matmul (, tt/mm_col.py), writer (RISCV_1, NOC_1). Output tiles arrive one at a
// time in pass, panel, row, column order (compute.cpp); tile (row r, panel g, col c) goes to
// y[(row0 + r), g * pwo + c] (g < P1) or y2[(row0 + r), (g - P1) * pwo + c] (DUAL).
// CTAs: Nto, Nto2, P1, pwo, DBG, R, TensorAccessorArgs(y), (y2).  RTAs: y_addr, y2_addr, row0, nrows, p0, np
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t y2_addr = get_arg_val<uint32_t>(1);
    const uint32_t row0 = get_arg_val<uint32_t>(2);
    const uint32_t nrows = get_arg_val<uint32_t>(3);
    const uint32_t p0 = get_arg_val<uint32_t>(4);
    const uint32_t np = get_arg_val<uint32_t>(5);
    constexpr uint32_t Nto = get_compile_time_arg_val(0);
    constexpr uint32_t Nto2 = get_compile_time_arg_val(1);
    constexpr uint32_t P1 = get_compile_time_arg_val(2);
    constexpr uint32_t pwo = get_compile_time_arg_val(3);
    constexpr uint32_t DBG = get_compile_time_arg_val(4);  // probe only: bit4 skip the output writes
    constexpr uint32_t R = get_compile_time_arg_val(5);
    constexpr auto y_args = TensorAccessorArgs<6>();
    constexpr auto y2_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    if (np == 0 || nrows == 0) {
        return;
    }
    Noc noc;
    CircularBuffer cb_y(tt::CBIndex::c_16);
    const uint32_t yb = get_tile_size(tt::CBIndex::c_16);
    const auto ya = TensorAccessor(y_args, y_addr);
    const auto ya2 = TensorAccessor(y2_args, y2_addr);
    for (uint32_t rb = 0; rb < nrows; rb += R) {
        const uint32_t rq = (nrows - rb) < R ? (nrows - rb) : R;
        for (uint32_t p = 0; p < np; ++p) {
            const uint32_t g = p0 + p;
            for (uint32_t r = rb; r < rb + rq; ++r) {
                for (uint32_t c = 0; c < pwo; ++c) {
                    cb_y.wait_front(1);
                    if (DBG & 16) {
                    } else if (g < P1) {
                        noc.async_write(cb_y, ya, yb, {.offset_bytes = 0},
                                        {.page_id = (row0 + r) * Nto + g * pwo + c});
                    } else {
                        noc.async_write(cb_y, ya2, yb, {.offset_bytes = 0},
                                        {.page_id = (row0 + r) * Nto2 + (g - P1) * pwo + c});
                    }
                    noc.async_writes_flushed();
                    cb_y.pop_front(1);
                }
            }
        }
    }
    noc.async_write_barrier();
}
