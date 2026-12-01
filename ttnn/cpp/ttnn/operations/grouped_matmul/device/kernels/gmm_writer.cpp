// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.bringup.grouped_matmul writer (NCRISC, NoC 1): the core's MT x PN output tiles -> y[g, m, n0 + j] (define
// GMM_CONCAT_G = G, concat_out: y[0, m, g NT + n0 + j]).
// compile-time args: MT, NT, PN, CB_OUT, OUT_TB, y accessor; common args: y address; per-core args: g, n0 (and PN
// under GMM_PN_RT: the bank path's one kernel group, WA.3). Slots: grouped_matmul_args.hpp.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/grouped_matmul/device/kernels/grouped_matmul_args.hpp"

using namespace grouped_matmul;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(writer_ct::MT);
    constexpr uint32_t NT = get_compile_time_arg_val(writer_ct::NT);
#ifdef GMM_PN_RT
    const uint32_t PN = get_arg_val<uint32_t>(writer_rt::PN);  // (bank path, one kernel group, WA.3)
#else
    constexpr uint32_t PN = get_compile_time_arg_val(writer_ct::PN);
#endif
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(writer_ct::CB_OUT);
    constexpr uint32_t OUT_TB = get_compile_time_arg_val(writer_ct::OUT_TB);
    constexpr auto y_args = TensorAccessorArgs<writer_ct::COUNT>();
    const uint32_t y_addr = get_common_arg_val<uint32_t>(writer_common::Y_ADDR);
    const uint32_t g = get_arg_val<uint32_t>(writer_rt::G);
    const uint32_t n0 = get_arg_val<uint32_t>(writer_rt::N0);
    const auto ya = TensorAccessor(y_args, y_addr, OUT_TB);
    cb_wait_front(CB_OUT, MT * PN);
    uint32_t l1 = get_read_ptr(CB_OUT);
    for (uint32_t m = 0; m < MT; ++m) {
#ifdef GMM_CONCAT_G
        // concat_out: y [1, 1, M, G NT tiles], group g at tile columns g NT .. (g + 1) NT - 1
        const uint32_t p0 = (m * GMM_CONCAT_G + g) * NT + n0;
#else
        const uint32_t p0 = (g * MT + m) * NT + n0;
#endif
        for (uint32_t j = 0; j < PN; ++j) {
            noc_async_write(l1, ya.get_noc_addr(p0 + j), OUT_TB);
            l1 += OUT_TB;
        }
    }
    noc_async_write_barrier();
    cb_pop_front(CB_OUT, MT * PN);
}
