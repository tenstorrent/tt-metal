// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend merge writer (BRISC).  Merge 8: once merges 0-7 have started, multicast the row-sum tile into their CB_L
// and set their SEM_L.  Merges 0-7: rows 0-5 of the result tile (head h, gate-scaled columns 32j .. 32j + 31) into row
// 0 of output tiles 8h + j (face 0 and face 1 halves; padding rows of the output are not written).
// Compile-time args: 0-4 merge layout (x0, y0, width of merges 0-7, merge 8's x, y), 5.. TensorAccessorArgs(output).
// Common runtime args: 0 output address, 1-5 the NoC rectangle of merges 0-7.

#include "api/dataflow/dataflow_api.h"
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"
#include "stamps.h"
#include "common_rect.h"

using namespace qsa_attend;

constexpr uint32_t mx0 = get_compile_time_arg_val(0), my0 = get_compile_time_arg_val(1),
                   mw = get_compile_time_arg_val(2), m8x = get_compile_time_arg_val(3),
                   m8y = get_compile_time_arg_val(4);

void kernel_main() {
    StageStamps st(1);
    st.mark();
    const uint32_t j = merge_index(get_absolute_logical_x(), get_absolute_logical_y(), mx0, my0, mw, m8x, m8y);
    const halfprog::Rect merges = common_rect(1);
    if (j == V_TILES) {
        cb_wait_front(CB_ACC, 1);
        st.mark();  // row sums summed
        lready_started().begin_and_wait(V_TILES);
        noc_async_write_barrier();
        noc_async_write_multicast(get_read_ptr(CB_ACC), merges.mcast(get_write_ptr(CB_L)), TILE_FP32, merges.cores);
        noc_async_write_barrier();
        const halfprog::Flag l_flag(SEM_L);
        *halfprog::word(l_flag.addr) = 1;
        noc_async_write_barrier();
        noc_semaphore_set_multicast(l_flag.addr, merges.mcast(l_flag.addr), merges.cores);
        noc_async_write_barrier();
        cb_pop_front(CB_ACC, 1);
        st.mark();  // row sums cast
        st.flush();
        noc_quiesce();
        return;
    }
    constexpr auto out_args = TensorAccessorArgs<5>();
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
    cb_wait_front(CB_MOUT, 1);
    st.mark();  // result tile ready
    const uint32_t tile = get_read_ptr(CB_MOUT);
    for (uint32_t h = 0; h < HEADS; ++h) {
        const uint32_t page = h * V_TILES + j;
        noc_async_write(tile + h * 32, out.get_noc_addr(page, 0), 32);
        noc_async_write(tile + 512 + h * 32, out.get_noc_addr(page, 512), 32);
    }
    noc_async_write_barrier();
    cb_pop_front(CB_MOUT, 1);
    st.mark();  // row written
    st.flush();
    noc_quiesce();
}
