// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Multicast half of a split injector (mcs_stream.hpp): NC round classes, each from its staging CB (filled by the
// reader half on the other RISC) to the receivers' landing CB, credit-ahead.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mcs_stream.hpp"

#define MCS_CLASS(K)                                                                                     \
    mcs::SendClass {                                                                                     \
        get_compile_time_arg_val(6 + 6 * (K)), get_compile_time_arg_val(7 + 6 * (K)),                    \
            get_write_ptr(get_compile_time_arg_val(8 + 6 * (K))), get_compile_time_arg_val(9 + 6 * (K)), \
            get_compile_time_arg_val(10 + 6 * (K)), get_compile_time_arg_val(11 + 6 * (K))               \
    }

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr uint32_t num_dests = get_compile_time_arg_val(1);
    constexpr uint32_t credit_sem0 = get_compile_time_arg_val(2);
    constexpr uint32_t ring = get_compile_time_arg_val(3);
    constexpr uint32_t data_sem = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sig = get_compile_time_arg_val(5);
    const uint32_t sx = get_arg_val<uint32_t>(0);
    const uint32_t sy = get_arg_val<uint32_t>(1);
    const uint32_t ex = get_arg_val<uint32_t>(2);
    const uint32_t ey = get_arg_val<uint32_t>(3);
    const mcs::SendClass all[4] = {MCS_CLASS(0), MCS_CLASS(1), MCS_CLASS(2), MCS_CLASS(3)};
    mcs::SendClass cls[NC];
    for (uint32_t k = 0; k < NC; ++k) {
        cls[k] = all[k];
    }
    mcs::send_all<NC>(cls, sx, sy, ex, ey, num_dests, credit_sem0, ring, data_sem, get_write_ptr(cb_sig));
}
