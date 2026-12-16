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
// Structure: a launch's dispatch is a sum over its commands (they run one after the other on the dispatch core);
// AICLK cycles of the dispatch core, converted to us at the call's f by terms(). It is a floor of the period (the
// dispatch overlaps the previous program), not added to it. DESIGN §2.16, §2.18 TRC, §2.27 FLR, §2.31 DSP.

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

namespace ttnn::experimental::prim::automatmul::dispatch {

// Measured: dispatch-core profiler zones of traced replays (fp_model trc/out/prof*, trc/blocks.py), less ~80 cycles of
// markers per zone. DISP_ONE_CYC: a cached one-rectangle program (config chain 310 + barrier 740 + launch 280 + notify
// 770 + SWO 210); DISP_ONE_BIN_CYC: the same with binaries (+1020); DISP_CFG_CYC: each further config destination
// (+611-730); DISP_LCH_CYC: each further kernel-group launch (+520-573); DISP_BIN_CYC: its binaries (+780-827, ~12 KB);
// DISP_RST_CYC: the replay's reset wait (1098 + ~300). DESIGN §2.18 TRC "Per-command costs" (E vs measured: median
// +0.13 k, rms 1.05 k cycles; the rectangles' distance from the dispatch core is not in the form, §4 TRC-2).
inline constexpr double DISP_RST_CYC = 1400.0, DISP_ONE_CYC = 2080.0, DISP_ONE_BIN_CYC = 3070.0;
inline constexpr double DISP_CFG_CYC = 640.0, DISP_LCH_CYC = 550.0, DISP_BIN_CYC = 800.0;
// Calls per trace in the comparison contract's timing protocol (replay10 = E / TRACE_CALLS, reported only).
// DESIGN §0.1, §2.31 DSP.
inline constexpr int64_t TRACE_CALLS = 10;

double dispatch_cyc(int64_t n_cfg, int64_t n_kg, bool binaries = false);
double replay_cyc(int64_t n_cfg, int64_t n_kg);

struct Terms {
    double disp = 0, disp_bin = 0, replay10 = 0;  // us
    int64_t n_kg = 0;
};
Terms terms(int64_t n_cfg, int64_t n_kg, double f, int64_t calls = TRACE_CALLS);

}  // namespace ttnn::experimental::prim::automatmul::dispatch
