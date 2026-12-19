// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Per position p = r * Ct + c: writes the n_out output tiles out[r, o, c] (page (r*n_out + o)*Ct + c). OUT_SPLIT: the
// output in two row parts, pages from OUT_SPLIT on in the second (common arg 1; split_pages.hpp).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"
#include "split_pages.hpp"

#ifndef OUT_SPLIT
#define OUT_SPLIT 0
#endif

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const auto [start_pos, num_pos] = core_work();

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t n_out = get_compile_time_arg_val(1);
    constexpr uint32_t Ct = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();

    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);
    const auto s_out1 = TensorAccessor(out_args, OUT_SPLIT ? get_common_arg_val<uint32_t>(1) : out_addr);

    Noc noc;
    CircularBuffer cbo(cb_out);

    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;
        cbo.wait_front(n_out);
        for (uint32_t o = 0; o < n_out; ++o) {
            uint32_t page = (r * n_out + o) * Ct + c;
            const auto& s = split_part<OUT_SPLIT>(s_out, s_out1, page);
            noc.async_write(cbo, s, out_page, {.offset_bytes = o * out_page}, {.page_id = page});
        }
        noc.async_write_barrier();
        cbo.pop_front(n_out);
    }
}
