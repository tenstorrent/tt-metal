// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Dispatch and replay-boundary cycles (dispatch.hpp: the mechanism, the constants and their sources). Sums of
// per-command costs, AICLK cycles; terms() converts to us at f. DESIGN §2.18 TRC, §2.27 FLR.

#include "dispatch.hpp"

#pragma STDC FP_CONTRACT OFF

namespace ttnn::experimental::prim::automatmul::dispatch {

double dispatch_cyc(int64_t n_cfg, int64_t n_kg, bool binaries) {
    if (binaries) {
        return DISP_ONE_BIN_CYC + double(n_cfg - 1) * DISP_CFG_CYC + double(n_kg - 1) * (DISP_LCH_CYC + DISP_BIN_CYC);
    }
    return DISP_ONE_CYC + double(n_cfg - 1) * DISP_CFG_CYC + double(n_kg - 1) * DISP_LCH_CYC;
}

double replay_cyc(int64_t n_cfg, int64_t n_kg) { return DISP_RST_CYC + dispatch_cyc(n_cfg, n_kg, true); }

Terms terms(int64_t n_cfg, int64_t n_kg, double f, int64_t calls) {
    const double fk = f * 1e3;
    return Terms{dispatch_cyc(n_cfg, n_kg) / fk, dispatch_cyc(n_cfg, n_kg, true) / fk,
                 replay_cyc(n_cfg, n_kg) / fk / double(calls), n_kg};
}

}  // namespace ttnn::experimental::prim::automatmul::dispatch
