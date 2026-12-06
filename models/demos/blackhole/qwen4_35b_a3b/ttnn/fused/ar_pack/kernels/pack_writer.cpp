// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ar_pack pack_copy: the two B x 32 B halves of hidden tile c go to their packed rows (ar_pack.h).
// Named compile-time args: cb_seg, users.  Compile-time args: TensorAccessorArgs(packed output) from 0.
// Runtime args: 0 output addr, 1 hidden tile c.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ar_pack.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_seg = get_named_compile_time_arg_val("cb_seg");
    constexpr uint32_t users = get_named_compile_time_arg_val("users");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    DataflowBuffer seg(cb_seg);
    constexpr uint32_t bytes = users * ar_pack::ROW_BYTES;
    seg.wait_front(1);
    for (uint32_t f = 0; f < 2; ++f) {
        uint32_t page, offset;
        ar_pack::group<users>(c, f, page, offset);
        noc.async_write(seg, out, bytes, {.offset_bytes = f * bytes}, {.page_id = page, .offset_bytes = offset});
    }
    noc.async_write_barrier();
    seg.pop_front(1);
}
