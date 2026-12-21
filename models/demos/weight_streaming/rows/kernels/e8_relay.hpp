// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Relative to the home, even tokens have a long arm +4,+3,+2,+1
// and a short arm -3,-2,-1. Odd tokens mirror them. Mode 1 folds
// every edge. Mode 2 only folds disjoint pairs from the outer end.
inline uint32_t e8_parent(uint32_t c, uint32_t h, uint32_t t) {
    const uint32_t sign = (t & 1) ? 7 : 1;
    const uint32_t d = ((c - h) * sign) & 7;
#if E8_RELAY == 2
    if (d != 4 && d != 2 && d != 5) {
        return h;
    }
#endif
    return d == 0 ? h : (c + (d <= 4 ? 8 - sign : sign)) & 7;
}

// Bits 0..7 are final contributors at home. Bit 8 indicates an incoming
// partial for rank c. At most one child per non-home, including empty ranks.
inline uint32_t e8_fold(uint32_t mask, uint32_t h, uint32_t t, uint32_t c) {
    const uint32_t sign = (t & 1) ? 7 : 1;
    uint32_t incoming = 0;
    auto step = [&](uint32_t d) {
        const uint32_t src = (h + sign * d) & 7;
        const uint32_t dst = e8_parent(src, h, t);
        if (dst != h && ((mask >> src) & 1)) {
            mask = (mask & ~(1u << src)) | (1u << dst);
            incoming |= dst == c;
        }
    };
    step(4);
    step(3);
    step(2);
    step(5);
    step(6);
    return mask | (incoming << 8);
}
