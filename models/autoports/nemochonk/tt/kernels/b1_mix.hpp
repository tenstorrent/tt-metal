// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../terminal/readout.hpp"

// Use the prompt's one-row helper for a single read. Retire the gamma
// pages explicitly. The wider residual path still owns the scale tile
// until after the routed latent norm. Preserve CB8's original round trip
// on that path. Only the separate gate reader can retain it in DST.
template <bool retain>
ALWI void mix_b1_input() {
#ifdef NEMO_REGISTER_RMS
    static_assert(!retain && NEMO_REGISTER_RMS == 2);
#else
    static_assert(NEMO_FUSED_MIX == 2);
#endif
    normalize_residual<1, retain, 0, true>();
    cb_pop_front(5, 3);
    if constexpr (!retain) {
        cb_pop_front(6, 1);
    }
}
