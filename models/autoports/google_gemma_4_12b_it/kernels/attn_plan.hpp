// SPDX-License-Identifier: Apache-2.0
// Attention stage (gemma-4-12B decode): work split shared by the data-movement kernels.
//
// Segments s = (user b, kv group g), b < B active (pos >= 0), ordered user-major (s = b*G + g).
// Segment s covers tile rows t0..t1 of user b (t0 = lo/32, t1 = pos/32, lo = sliding ? max(0,pos-1023) : 0),
// split into nch = ceil(nt/KB) chunks of KB tile rows (the last chunk is padded and masked).
// All chunks of all segments form one sequence of U units, cut into Neff = min(N, U) contiguous core ranges
// [cs(c), cs(c+1)), cs(c) = floor(c*U/Neff); or, with a cumulative weight table cw[0..N] (cw[N] = 65536, every
// core weighted so that it gets >= 1 unit), cs(c) = floor(U*cw[c]/65536) when U >= WMIN_UNITS * N.
// A (core, segment) intersection is a piece; each piece yields one
// partial per q head of the group, sent to the reducers of that head at slot = (pieces of earlier users in group g)
// + (core - first core of the segment).
// One sweep over cores and segments (no divisions in the loop) fills per-segment tables.
#pragma once
#include <cstdint>

namespace attn {

constexpr uint32_t BMAX = 16;
constexpr uint32_t SMAX = 128;  // BMAX * max groups (8)
constexpr uint32_t WMIN_UNITS = 4;  // weighted split only when U >= WMIN_UNITS * N

struct Plan {
    uint32_t B, G, N, KB, U, Neff;
    const volatile uint32_t* cw;  // cumulative core weights (or nullptr: even split)
    bool sliding;
    int32_t pos[BMAX];
    uint32_t lo[BMAX], t0[BMAX], nt[BMAX], nch[BMAX], ubase[BMAX + 1];
    uint8_t first_core[SMAX], last_core[SMAX], slot0[SMAX];
    uint8_t tot[8];  // pieces per group

    void init(
        const volatile int32_t* p,
        uint32_t B_,
        uint32_t G_,
        uint32_t N_,
        uint32_t KB_,
        bool sliding_,
        const volatile uint32_t* cw_ = nullptr) {
        B = B_;
        G = G_;
        N = N_;
        KB = KB_;
        sliding = sliding_;
        uint32_t u = 0;
        for (uint32_t b = 0; b < BMAX; ++b) {
            ubase[b] = u;
            int32_t ps = b < B ? p[b] : -1;
            pos[b] = ps;
            if (ps < 0) {
                lo[b] = t0[b] = nt[b] = nch[b] = 0;
                continue;
            }
            uint32_t pp = (uint32_t)ps;
            uint32_t l = (sliding && pp >= 1023) ? pp - 1023 : 0;
            lo[b] = l;
            t0[b] = l >> 5;
            nt[b] = (pp >> 5) - t0[b] + 1;
            nch[b] = (nt[b] + KB - 1) / KB;
            u += G * nch[b];
        }
        ubase[BMAX] = u;
        U = u;
        Neff = U < N ? U : N;
        cw = (cw_ != nullptr && cw_[N] == 65536 && U >= WMIN_UNITS * N) ? cw_ : nullptr;
        for (uint32_t g = 0; g < 8; ++g) {
            tot[g] = 0;
        }
        if (U == 0) {
            return;
        }
        // sweep: c = current core, nxt = cs(c + 1) maintained incrementally
        const uint32_t q0 = U / Neff, r0 = U % Neff;
        uint32_t c = 0, nxt = cw ? core_start(1) : q0, rem = r0;
        auto advance = [&]() {
            ++c;
            if (cw) {
                nxt = core_start(c + 1);
                return;
            }
            nxt += q0;
            rem += r0;
            if (rem >= Neff) {
                rem -= Neff;
                ++nxt;
            }
        };
        for (uint32_t b = 0; b < BMAX; ++b) {
            if (nch[b] == 0) {
                continue;
            }
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t s0 = ubase[b] + g * nch[b], s1 = s0 + nch[b] - 1;
                while (nxt <= s0) {
                    advance();
                }
                const uint32_t f = c;
                while (nxt <= s1) {
                    advance();
                }
                const uint32_t s = b * G + g;
                first_core[s] = (uint8_t)f;
                last_core[s] = (uint8_t)c;
                slot0[s] = tot[g];
                tot[g] = (uint8_t)(tot[g] + c - f + 1);
            }
        }
    }
    uint32_t seg_start(uint32_t b, uint32_t g) const { return ubase[b] + g * nch[b]; }
    uint32_t core_start(uint32_t c) const {
        if (cw) {
            return (U * cw[c]) >> 16;  // U < 2^16
        }
        return (c * U) / Neff;
    }
    uint32_t npieces(uint32_t b, uint32_t g) const {
        return nch[b] ? (uint32_t)(last_core[b * G + g] - first_core[b * G + g] + 1) : 0;
    }
    uint32_t slot_base(uint32_t b, uint32_t g) const { return slot0[b * G + g]; }
    uint32_t total_pieces(uint32_t g) const { return tot[g]; }
    // chunk needs a mask: first chunk when lo is not tile aligned, last chunk when it runs past pos
    bool mask_first(uint32_t b) const { return (lo[b] & 31) != 0; }
    bool mask_last(uint32_t b) const { return ((t0[b] + nch[b] * KB) << 5) - 1 > (uint32_t)pos[b]; }
};

struct Piece {
    uint32_t b, g, k0, k1;  // chunks [k0, k1) of segment (b, g)
    uint32_t slot;          // reducer slot of this piece
};

// Pieces of core c, in order. Returns count (<= maxp).
inline uint32_t core_pieces(const Plan& P, uint32_t c, Piece* out, uint32_t maxp) {
    if (c >= P.Neff) {
        return 0;
    }
    const uint32_t a = P.core_start(c), e = P.core_start(c + 1);
    uint32_t n = 0;
    for (uint32_t b = 0; b < BMAX && n < maxp; ++b) {
        if (P.nch[b] == 0 || P.ubase[b + 1] <= a || P.ubase[b] >= e) {
            continue;
        }
        for (uint32_t g = 0; g < P.G && n < maxp; ++g) {
            const uint32_t s = b * P.G + g;
            if (c < P.first_core[s] || c > P.last_core[s]) {
                continue;
            }
            const uint32_t s0 = P.seg_start(b, g), s1 = s0 + P.nch[b];
            const uint32_t x0 = a > s0 ? a : s0, x1 = e < s1 ? e : s1;
            Piece& p = out[n++];
            p.b = b;
            p.g = g;
            p.k0 = x0 - s0;
            p.k1 = x1 - s0;
            p.slot = P.slot0[s] + (c - P.first_core[s]);
        }
    }
    return n;
}

}  // namespace attn
