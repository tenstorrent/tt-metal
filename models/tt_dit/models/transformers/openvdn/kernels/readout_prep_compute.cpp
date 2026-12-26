// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The readout's state-independent part, run beside the delta solve (readout_prep in kernels_openvdn.py): per unit
// (frame f, head, 32 q rows) the gate from the gate_down rows (GATE) and the q features bf16(l2_normalize(silu(q))),
// as readout_fused_compute.cpp computes them (readout_common.h), into cb_g and cb_qn for the writer.
//
// Compile-time args: GATE, unused, VDN_SFPU_TAG (cache key for vdn_sfpu.h and readout_common.h).
// Runtime args: number of units, first unit, RT, heads.

#include <cstdint>

#include "readout_common.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t rt_count = get_arg_val<uint32_t>(2);
    const uint32_t heads = get_arg_val<uint32_t>(3);
    constexpr bool GATE = get_compile_time_arg_val(0) != 0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_q, cb_qn);
    if constexpr (GATE) {
        cb_wait_front(cb_wg, 2 * HEAD_TILES * HEAD_TILES);
        cb_wait_front(cb_bg, 2 * HEAD_TILES);
    }
    for (uint32_t u = first; u < first + count; ++u) {
        if constexpr (GATE) {
            VDN_ZONE("P-GATE");
            gate_tiles((u / rt_count) % heads);
        }
        VDN_ZONE("P-FEATURES");
        q_features();
    }
}
