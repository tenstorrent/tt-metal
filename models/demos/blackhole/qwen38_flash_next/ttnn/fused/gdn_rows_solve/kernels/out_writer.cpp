// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The out-projection worker of gdn_rows_solve and qsa_rows_attend, BRISC: in0 is the stage itself (short tiles), handed
// to gdn_in's matmul once the hub's multicast landed; its output rows go to row_ccl's packed partial (row_ccl.h: a
// short tile is one packed tile). Compile-time args: 0 in0 cb, 1 out cb, 2 in0 tiles, 3 output tiles of this core, 4
// output tiles of a slice, accessor
//   (packed).
// Runtime args: 0 packed, 1 first output tile, 2 flag word, 3 calls.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "solve.h"

constexpr uint32_t S16 = gdn_solve::STAGE16;  // every user's rows

constexpr uint32_t c_in0 = get_compile_time_arg_val(0), c_out = get_compile_time_arg_val(1);
constexpr uint32_t in0_tiles = get_compile_time_arg_val(2), tiles = get_compile_time_arg_val(3);
constexpr uint32_t slice_tiles = get_compile_time_arg_val(4);
constexpr auto packed_args = TensorAccessorArgs<5>();

void kernel_main() {
    const auto packed = TensorAccessor(packed_args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1);
    const fused_started::Started rows{get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    rows.begin_and_wait(1);
    cb_reserve_back(c_in0, in0_tiles);
    cb_push_back(c_in0, in0_tiles);
    cb_wait_front(c_out, tiles);
    const uint32_t rd = get_read_ptr(c_out);
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t tile = first + t;
        noc_async_write(rd + t * S16, packed.get_noc_addr(tile / slice_tiles, (tile % slice_tiles) * S16), S16);
    }
    noc_async_write_barrier();
    cb_pop_front(c_out, tiles);
}
