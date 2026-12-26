// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend merge reader (NCRISC), merge j (qsa_attend.h merge_index): raise READY on every part (merges 0-7 also
// LREADY on merge 8), build the gate tile (row h = row 0 of qg tile qg_first + 16 h + 8 + j: head h's gate columns of
// d-tile j), then hand compute the parts' landed O_j tiles and (merges 0-7) the row-sum tile from merge 8. Compile-time
// args: 0 parts, 1 qg first tile, 2-6 merge layout (x0, y0, width of merges 0-7, merge 8's x, y),
//   7.. TensorAccessorArgs(qg).
// Common runtime args: 0 qg address, 1-5 the parts' NoC rectangle, 6-7 merge 8's NoC (x, y).

#include "api/dataflow/dataflow_api.h"
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"
#include "stamps.h"
#include "common_rect.h"

using namespace qsa_attend;

constexpr uint32_t parts = get_compile_time_arg_val(0);
constexpr uint32_t qg_first = get_compile_time_arg_val(1);
constexpr uint32_t mx0 = get_compile_time_arg_val(2), my0 = get_compile_time_arg_val(3),
                   mw = get_compile_time_arg_val(4), m8x = get_compile_time_arg_val(5),
                   m8y = get_compile_time_arg_val(6);

void kernel_main() {
    StageStamps st(0);
    st.mark();
    const uint32_t j = merge_index(get_absolute_logical_x(), get_absolute_logical_y(), mx0, my0, mw, m8x, m8y);
    const halfprog::Rect rect = common_rect(1);
    const halfprog::Flag ready(SEM_READY), lready(SEM_LREADY), o_flag(SEM_O), l_flag(SEM_L);
    for (uint32_t y = rect.y0; y <= rect.y1; ++y) {
        for (uint32_t x = rect.x0; x <= rect.x1; ++x) {
            ready_started().raise(x, y);
        }
    }
    if (j < V_TILES) {
        lready_started().raise(get_common_arg_val<uint32_t>(6), get_common_arg_val<uint32_t>(7));
        constexpr auto qg_args = TensorAccessorArgs<7>();
        const auto qg = TensorAccessor(qg_args, get_common_arg_val<uint32_t>(0));
        cb_reserve_back(CB_GATE, 1);
        const uint32_t gate = get_write_ptr(CB_GATE);
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t page = qg_first + h * 2 * V_TILES + V_TILES + j;
            noc_async_read(qg.get_noc_addr(page, 0), gate + h * 32, 32);
            noc_async_read(qg.get_noc_addr(page, 512), gate + 512 + h * 32, 32);
        }
        noc_async_read_barrier();
        cb_push_back(CB_GATE, 1);
    }

    cb_reserve_back(CB_LAND, parts);
    o_flag.wait(parts);
    st.mark();  // every part's O / flag in
    // the live parts' indices for compute: CB_MLIST word 0 = count, then the indices (empty parts sent no tile)
    invalidate_l1_cache();
    cb_reserve_back(CB_MLIST, 1);
    const volatile tt_l1_ptr uint32_t* pflag = halfprog::word(get_write_ptr(CB_PFLAG));
    volatile tt_l1_ptr uint32_t* list = halfprog::word(get_write_ptr(CB_MLIST));
    uint32_t count = 0;
    for (uint32_t p = 0; p < parts; ++p) {
        if (pflag[p] != 0) {
            list[1 + count++] = p;
        }
    }
    list[0] = count;
    cb_push_back(CB_MLIST, 1);
    cb_push_back(CB_LAND, parts);
    if (j < V_TILES) {
        cb_reserve_back(CB_L, 1);
        l_flag.wait(1);
        st.mark();  // row sums in
        cb_push_back(CB_L, 1);
    }
    st.flush();
    noc_quiesce();
}
