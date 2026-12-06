// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ar_pack pack_copy: core c holds hidden tile c.  Reads the live rows (0 .. B - 1) of its tile's faces 0 and 1 from the
// source (any layout: interleaved or sharded; one tile row, page = tile column) into one CB page of two B x 32 B
// halves. Named compile-time args: cb_seg, users.  Compile-time args: TensorAccessorArgs(src) from 0. Runtime args: 0
// source addr, 1 hidden tile c.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ar_pack.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_seg = get_named_compile_time_arg_val("cb_seg");
    constexpr uint32_t users = get_named_compile_time_arg_val("users");
    constexpr auto src_args = TensorAccessorArgs<0>();

    const auto src = TensorAccessor(src_args, src_addr);
    const Noc noc;
    DataflowBuffer seg(cb_seg);
    constexpr uint32_t bytes = users * ar_pack::ROW_BYTES;
    seg.reserve_back(1);
    for (uint32_t f = 0; f < 2; ++f) {
        noc.async_read(
            src, seg, bytes, {.page_id = c, .offset_bytes = f * ar_pack::FACE_BYTES}, {.offset_bytes = f * bytes});
    }
    noc.async_read_barrier();
    seg.push_back(1);
}
