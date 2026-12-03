// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The unit map of the GDN decode op (fused_recurrent_gated_delta_rule), shared by the host and the three kernels.
// Host and device compile this header, so it holds constexpr functions only.
//
// A unit is one V-slice of one value head of one batch row. With NV slices per head a call has N = B * HV * NV units:
//   u = (b * HV + hv) * NV + s
// so the slices of a head are neighbours. The call uses C cores. Core c is the core at (x, y) with c = x * grid_y + y.
// With q = N / C and r = N % C, core c runs the units [c * q + min(c, r), + q + (c < r)): every core runs q or q + 1
// units, in order.
#pragma once

#include <cstdint>

namespace gdn_decode_units {

struct Unit {
    uint32_t b;   // batch row
    uint32_t hv;  // value head
    uint32_t s;   // V-slice
};

constexpr Unit unit_at(uint32_t u, uint32_t HV, uint32_t NV) {
    const uint32_t h = u / NV;
    return Unit{h / HV, h % HV, u % NV};
}

struct Range {
    uint32_t first;
    uint32_t count;
};

constexpr Range core_units(uint32_t N, uint32_t C, uint32_t c) {
    const uint32_t q = N / C;
    const uint32_t r = N % C;
    return Range{c * q + (c < r ? c : r), q + (c < r ? 1u : 0u)};
}

constexpr uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// Cores for N units with at most units_per_core on a core.
constexpr uint32_t cores_for(uint32_t N, uint32_t units_per_core) { return ceil_div(N, units_per_core); }

// The most units a core runs when N units are balanced over C cores.
constexpr uint32_t busiest_core_units(uint32_t N, uint32_t C) { return ceil_div(N, C); }

// The shared q and k of the first token (fused_recurrent_gdn_cb.hpp): a head in several slices, every unit on its
// own core. With fewer cores DRAM serves the duplicate rows faster than a slice hands them over (measured).
constexpr uint32_t shared_qk_min_cores = 48;
constexpr bool shares_first_qk(uint32_t N, uint32_t C, uint32_t NV) {
    return NV > 1 && C == N && C >= shared_qk_min_cores;
}

}  // namespace gdn_decode_units
