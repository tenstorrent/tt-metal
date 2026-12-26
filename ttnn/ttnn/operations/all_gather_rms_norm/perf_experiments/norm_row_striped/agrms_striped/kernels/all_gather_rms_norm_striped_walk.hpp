// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Row-striped normalize walk (shared by the worker reader, compute and writer; replicated on the host by
// plan_striped). The workers form R row groups; group g owns rows g, g+R, g+2R, ... (local row i = global row g+i*R).
// Inside a group of Cg workers, worker j normalizes, in local row i, the columns c = c0, c0+Cg, c0+2Cg, ... < GWt with
// c0 = (j - i*GWt) mod Cg: ~GWt/Cg tiles of every row, rotating with i so the per-worker totals balance.
struct StripeRow {
    uint32_t c0;  // first column
    uint32_t n;   // tiles (0 when c0 >= GWt)
};

// Cg == 0: not a normalize worker (a stats core when there are enough other workers).
FORCE_INLINE uint32_t stripe_rows(uint32_t Mt, uint32_t R, uint32_t g, uint32_t Cg) {
    return Cg == 0 ? 0u : (Mt - g + R - 1) / R;
}

FORCE_INLINE StripeRow stripe_row(uint32_t i, uint32_t GWt, uint32_t Cg, uint32_t j) {
    const uint32_t rot = (i * GWt) % Cg;
    const uint32_t c0 = (j + Cg - rot) % Cg;
    return StripeRow{c0, c0 < GWt ? (GWt - 1 - c0) / Cg + 1 : 0u};
}
