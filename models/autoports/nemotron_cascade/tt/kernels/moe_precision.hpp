// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Store a separate BF16 remainder for each normalized column and each
// routed activation. On B1 the low buffer changes role with the high one.
#ifdef ROUTE_UNION
constexpr uint32_t expert_low_down = 57;
#else
constexpr uint32_t expert_low_down = 60;
#endif

#include "route_decode.hpp"

template <uint32_t high>
inline void emit_pair() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_router_input, (active_iterations), 0, active_rows));
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(56, 1);
    cb_reserve_back(high, 1);
    pack_reconfig_data_format(high);
    pack_tile(1, 56);
    pack_tile(0, high);
    cb_push_back(56, 1);
    cb_push_back(high, 1);
    tile_regs_release();
}
