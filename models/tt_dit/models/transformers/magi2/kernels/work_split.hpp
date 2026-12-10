// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// This core's share of a work deal set by defines (no per-core runtime args): MHC_TOTAL units over MHC_NCORES cores
// in column-major order (core i = (i / MHC_GRID_Y, i % MHC_GRID_Y)), the first MHC_TOTAL % MHC_NCORES cores one unit
// more; the deal starts at core MHC_CORE_OFF (two programs side by side in one op). As mhc_mix._plan.
#pragma once

#include <cstdint>

#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif

FORCE_INLINE uint32_t core_index() {
    return get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
}

#ifdef MHC_TOTAL
struct WorkRange {
    uint32_t start;
    uint32_t count;
};

FORCE_INLINE WorkRange core_work() {
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t i = core_index();
    return {i * BASE + (i < REM ? i : REM), BASE + (i < REM ? 1 : 0)};
}
#endif
