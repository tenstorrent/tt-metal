// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// TRC (DESIGN.md 2.18 TRC): the dispatcher's work per program launch and the trace replay boundary, from tt-metal's
// dispatch sequence (simple_trace_allocator / cq_dispatch): one launch = SET_WRITE_OFFSET, [stall], a config multicast
// per destination rectangle, a launch message (and the binaries when not resident) per kernel-group rectangle; each
// replay adds the reset handshake and its first program's dispatch with binaries. Port of _cost2d.dispatch_cyc /
// replay_cyc / dispatch_rects_2d / dispatch_terms_2d, _mode1d.dispatch_rects / dispatch_terms and
// _cost_bands.dispatch_terms_bands. FLR (DESIGN.md 2.27): the 1D and 2D prices use the dispatch with binaries as the
// period's floor (max(period, disp_bin): a model's trace re-sends a program's binaries every call); E is reported only
// (the planner prices the model-like context).

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

namespace ttnn::experimental::prim::automatmul::dispatch {

inline constexpr double DISP_RST_CYC = 1400.0, DISP_ONE_CYC = 2080.0, DISP_ONE_BIN_CYC = 3070.0;
inline constexpr double DISP_CFG_CYC = 640.0, DISP_LCH_CYC = 550.0, DISP_BIN_CYC = 800.0;
inline constexpr int64_t TRACE_CALLS = 10;

double dispatch_cyc(int64_t n_cfg, int64_t n_kg, bool binaries = false);
double replay_cyc(int64_t n_cfg, int64_t n_kg);

struct Terms {
    double disp = 0, disp_bin = 0, replay10 = 0;  // us
    int64_t n_kg = 0;
};
Terms terms(int64_t n_cfg, int64_t n_kg, double f, int64_t calls = TRACE_CALLS);

}  // namespace ttnn::experimental::prim::automatmul::dispatch
