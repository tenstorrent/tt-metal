// SPDX-License-Identifier: Apache-2.0
// Prefill router: per-token top-10 + weights for one tile row of fp32 keys / p ([32 x 512] as 16 tiles, faces), shared
// by the router writer (BRISC) and reader (NCRISC), which split each tile row's tokens between them.
#pragma once
#include <cstdint>
#include "router_stage.hpp"

namespace nemo_moe {

// rows [a, b) of a tile row: the writer takes [a, mid), the reader [mid, b)
FORCE_INLINE uint32_t pf_row_mid(uint32_t a, uint32_t b) { return a + (b - a + 1) / 2; }

// route record (ids[16] | weights[16]) of tile-row row r into rr
FORCE_INLINE void pf_row_topk(const uint32_t* kk, const uint32_t* pp, uint32_t r, volatile tt_l1_ptr uint32_t* rr) {
    TopK tk;
    const uint32_t roff = (r >> 4) * 512 + (r & 15) * 16;  // face row offset (faces 0/1 or 2/3)
    for (uint32_t j = 0; j < 16; ++j) {
        const uint32_t base = j * 1024 + roff;
        tk.scan(kk + base, pp + base, 16, j * 32);
        tk.scan(kk + base + 256, pp + base + 256, 16, j * 32 + 16);
    }
    route_weights(tk, rr);
}

}  // namespace nemo_moe
