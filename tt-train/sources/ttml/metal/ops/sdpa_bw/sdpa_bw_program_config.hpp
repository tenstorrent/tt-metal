// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttml::metal {

/**
 * SDPA backward tunables; 0 = let the program factory pick (metal/common/sdpa_bw_grouping.hpp). Reachable
 * from metal::sdpa_bw only (the benchmark and the tests); the autograd op and ring SDPA run the pick. Both
 * knobs need causal attention with light/heavy pairing (an even number of sequence tiles and more rows than
 * the device has cores, so it depends on the grid): there 0 picks, elsewhere 0 and 1 mean 1 and a forced
 * value above 1 throws.
 * heads_per_item:   query heads of one K/V group in one dQ work item, so each causal K/V row is read once
 *                   for all of them; must divide the group size q_heads / kv_heads. Ignored without grad_Q.
 * kv_rows_per_item: consecutive K/V rows in one dK/dV work item, so the causal Q / dO / lse / u suffix is
 *                   read once for all of them; must divide St with St / kv_rows_per_item even.
 */
struct SDPABackwardProgramConfig {
    uint32_t heads_per_item = 0;
    uint32_t kv_rows_per_item = 0;
};

}  // namespace ttml::metal
