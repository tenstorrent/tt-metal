// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The readout's state-independent part (ReadoutPrep in kernels_openvdn.py), run beside the delta solve on the cores
// it leaves free: per unit (frame f, head, 32 q rows) the gate from the gate_down rows and the q features
// bf16(l2_normalize(silu(q))) (readout_common.h), into cb_g and cb_qn for the writer.
//
// Runtime args: number of units, first unit, RT, heads.

#include <cstdint>

#include "readout_common.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t rt_count = get_arg_val<uint32_t>(2);
    const uint32_t heads = get_arg_val<uint32_t>(3);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_q, cb_qn);
    cb_wait_front(cb_wg, HEADS * HEAD_TILES * HEAD_TILES);
    cb_wait_front(cb_bg, HEADS * HEAD_TILES);
    for (uint32_t u = first; u < first + count; ++u) {
        gate_tiles((u / rt_count) % heads);
        q_features();
    }
}
