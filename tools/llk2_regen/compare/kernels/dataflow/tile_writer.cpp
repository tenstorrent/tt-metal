// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Generic tile writer for the LLK 2.0 regen compare harness (tools/llk2_regen/compare/cmp_program.py).
// Pops tiles from CB c_16 one at a time and writes them to an interleaved DRAM tensor through one tile window.
//
// Compile-time args: [TensorAccessorArgs of the output].
// Runtime args:      [addr, start, nrows, ncols, row_stride, nbatch, batch_stride, col_major].
// Tile order: for b < nbatch, start + b*batch_stride + r*row_stride + c, c fastest (or r fastest if col_major).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr auto dst_args = TensorAccessorArgs<0>();

    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t ncols = get_arg_val<uint32_t>(3);
    const uint32_t row_stride = get_arg_val<uint32_t>(4);
    const uint32_t nbatch = get_arg_val<uint32_t>(5);
    const uint32_t batch_stride = get_arg_val<uint32_t>(6);
    const uint32_t col_major = get_arg_val<uint32_t>(7);

    const uint32_t page_bytes = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s = TensorAccessor(dst_args, addr);
    Noc noc;
    DataflowBuffer dfb(cb_out);

    const uint32_t outer = col_major ? ncols : nrows;
    const uint32_t inner = col_major ? nrows : ncols;
    for (uint32_t b = 0; b < nbatch; ++b) {
        for (uint32_t o = 0; o < outer; ++o) {
            for (uint32_t i = 0; i < inner; ++i) {
                const uint32_t r = col_major ? i : o;
                const uint32_t c = col_major ? o : i;
                dfb.wait_front(1);
                noc.async_write(dfb, s, page_bytes, {}, {.page_id = start + b * batch_stride + r * row_stride + c});
                noc.async_writes_flushed();
                dfb.pop_front(1);
            }
        }
    }
    noc.async_write_barrier();
}
