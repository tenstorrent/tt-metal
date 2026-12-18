// SPDX-License-Identifier: Apache-2.0
// Fused decode attention (P2): split geometry shared by the reader, writer and compute kernels, so all three derive
// the same chunks and masks from the user's position. A user's keys [lo, p] (lo = p - WIN + 1 on sliding layers,
// 0 on global ones) are key tiles [t_lo, t_hi]; split j holds tiles [t_lo + j*c, min(t_lo + (j+1)*c, t_hi + 1)),
// c = ceil(n / (S*CK)) * CK, so the splits depend on p only (never on the batch or on the core count). Splits past
// the range are empty (a suffix: j >= nne). A chunk is always CK tiles; slots past a split's end repeat its last
// tile and are masked.
#pragma once
#include <stdint.h>

struct AtGeom {
    uint32_t p, lo, t_lo, t_hi, c, nne;
    bool mfirst;  // lo is not tile aligned: split 0's first chunk masks the keys below lo
};

inline AtGeom at_geom(int32_t pos, uint32_t WIN, uint32_t S, uint32_t CK) {
    AtGeom g;
    g.p = pos < 0 ? 0u : (uint32_t)pos;  // -1: inactive slot, computed as position 0 and ignored
    g.lo = (WIN != 0 && g.p + 1 > WIN) ? g.p + 1 - WIN : 0u;
    g.t_lo = g.lo >> 5;
    g.t_hi = g.p >> 5;
    const uint32_t n = g.t_hi - g.t_lo + 1;
    const uint32_t per = S * CK;
    g.c = ((n + per - 1) / per) * CK;
    g.nne = (n + g.c - 1) / g.c;
    g.mfirst = (g.lo & 31) != 0;
    return g;
}

inline uint32_t at_split_start(const AtGeom& g, uint32_t j) { return g.t_lo + j * g.c; }
inline uint32_t at_split_end(const AtGeom& g, uint32_t j) {
    const uint32_t e = g.t_lo + (j + 1) * g.c;
    return e < g.t_hi + 1 ? e : g.t_hi + 1;
}
inline uint32_t at_split_chunks(const AtGeom& g, uint32_t j, uint32_t CK) {
    return (at_split_end(g, j) - at_split_start(g, j) + CK - 1) / CK;
}
inline bool at_masked(const AtGeom& g, uint32_t j, uint32_t k, uint32_t nch) {
    return (j == 0 && k == 0 && g.mfirst) || (j == g.nne - 1 && k == nch - 1);
}
