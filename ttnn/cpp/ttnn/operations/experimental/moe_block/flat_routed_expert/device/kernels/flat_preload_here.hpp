// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Preload per core (FlatLayoutOptions::preload_skip, data movement kernels): a core in the skip list (logical,
// (x << 8) | y; up to 16, the program's named args preload_skip_n / preload_skip_0..15) was left out of the preload,
// so a preload_loads launch finds none of its loads in the rings and reads them itself.
#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "flat_options.hpp"

namespace flat_preload {

constexpr uint32_t skip_n = get_named_compile_time_arg_val("preload_skip_n");
// gate/up pieces in flight while a left-out core reads its first preload loads (at most 8: the reads' transaction ids)
constexpr uint32_t skip_depth = get_named_compile_time_arg_val("preload_skip_depth");
static_assert(skip_depth >= 1 && skip_depth <= 8, "preload_skip_depth: 1 .. 8");
constexpr uint32_t skip[16] = {
    get_named_compile_time_arg_val("preload_skip_0"),
    get_named_compile_time_arg_val("preload_skip_1"),
    get_named_compile_time_arg_val("preload_skip_2"),
    get_named_compile_time_arg_val("preload_skip_3"),
    get_named_compile_time_arg_val("preload_skip_4"),
    get_named_compile_time_arg_val("preload_skip_5"),
    get_named_compile_time_arg_val("preload_skip_6"),
    get_named_compile_time_arg_val("preload_skip_7"),
    get_named_compile_time_arg_val("preload_skip_8"),
    get_named_compile_time_arg_val("preload_skip_9"),
    get_named_compile_time_arg_val("preload_skip_10"),
    get_named_compile_time_arg_val("preload_skip_11"),
    get_named_compile_time_arg_val("preload_skip_12"),
    get_named_compile_time_arg_val("preload_skip_13"),
    get_named_compile_time_arg_val("preload_skip_14"),
    get_named_compile_time_arg_val("preload_skip_15")};

// whether this core's first loads were preloaded (always, without a skip list)
inline bool here() {
    if constexpr (skip_n == 0) {
        return true;
    } else {
        const uint32_t me = (static_cast<uint32_t>(get_absolute_logical_x()) << 8) | get_absolute_logical_y();
        for (uint32_t i = 0; i < skip_n; ++i) {
            if (skip[i] == me) {
                return false;
            }
        }
        return true;
    }
}

// the loads preloaded on this core: flat_options' counts, or 0 on a skipped core
inline uint32_t gate_up_loads() { return here() ? flat_options::preload_gate_up_loads : 0u; }
inline uint32_t down_loads() { return here() ? flat_options::preload_down_loads : 0u; }

}  // namespace flat_preload
