// SPDX-License-Identifier: Apache-2.0
// Attention stage (gemma-4-12B decode): work split shared by the data-movement kernels.
//
// Segments s = (user b, kv group g), b < B active (pos >= 0), ordered user-major (s = b*G + g).
// Segment s covers tile rows t0..t1 of user b (t0 = lo/32, t1 = pos/32, lo = sliding ? max(0,pos-1023) : 0),
// split into nch = ceil(nt/KB) chunks of KB tile rows (the last chunk is padded and masked).
//
// Batch invariance: the chunks of a segment form npc = ceil(nch/ps) pieces of ps = max(1, ceil(nch/NPU)) chunks
// (the last may be shorter). Each piece is one partial softmax (computed on one core, chunks in order), and the
// reducer combines a user's pieces at fixed stack slots slot_base(b, g) + piece index. All of this depends only on
// the user's position and the layer kind, never on the other users or on which core computes which piece.
//
// Which core computes which piece is free: all chunks of all segments form one sequence of U units, cut into
// contiguous core ranges [cs(c), cs(c+1)) (cs(c) = floor(c*U/Neff), or floor(U*cw[c]/65536) with a cumulative
// weight table cw[0..N] when U >= WMIN_UNITS * N), each cut moved to the nearest piece boundary of its segment.
// A core can get no piece, or several pieces of one segment.
#pragma once
#include <cstdint>

namespace attn {

constexpr uint32_t BMAX = 16;
constexpr uint32_t SMAX = 128;  // BMAX * max groups (8)
constexpr uint32_t WMIN_UNITS = 5;  // weighted split only when U >= WMIN_UNITS * N

struct Plan {
    uint32_t B, G, N, KB, U, Neff, npu;
    const volatile uint32_t* cw;  // cumulative core weights (or nullptr: even split)
    bool sliding;
    int32_t pos[BMAX];
    uint32_t lo[BMAX], t0[BMAX], nt[BMAX], nch[BMAX], ps[BMAX], npc[BMAX], ubase[BMAX + 1], sbase[BMAX];
    uint32_t tot;  // pieces of all users in one group (the same for every group)

    void init(
        const volatile int32_t* p,
        uint32_t B_,
        uint32_t G_,
        uint32_t N_,
        uint32_t KB_,
        bool sliding_,
        uint32_t npu_,
        const volatile uint32_t* cw_ = nullptr) {
        B = B_;
        G = G_;
        N = N_;
        KB = KB_;
        npu = npu_;
        sliding = sliding_;
        uint32_t u = 0;
        tot = 0;
        for (uint32_t b = 0; b < BMAX; ++b) {
            ubase[b] = u;
            sbase[b] = tot;
            int32_t ps_ = b < B ? p[b] : -1;
            pos[b] = ps_;
            if (ps_ < 0) {
                lo[b] = t0[b] = nt[b] = nch[b] = ps[b] = npc[b] = 0;
                continue;
            }
            uint32_t pp = (uint32_t)ps_;
            uint32_t l = (sliding && pp >= 1023) ? pp - 1023 : 0;
            lo[b] = l;
            t0[b] = l >> 5;
            nt[b] = (pp >> 5) - t0[b] + 1;
            nch[b] = (nt[b] + KB - 1) / KB;
            ps[b] = (nch[b] + npu - 1) / npu;
            npc[b] = (nch[b] + ps[b] - 1) / ps[b];
            tot += npc[b];
            u += G * nch[b];
        }
        ubase[BMAX] = u;
        U = u;
        Neff = U < N ? U : N;
        cw = (cw_ != nullptr && cw_[N] == 65536 && U >= WMIN_UNITS * N) ? cw_ : nullptr;
    }
    uint32_t seg_start(uint32_t b, uint32_t g) const { return ubase[b] + g * nch[b]; }
    uint32_t raw_start(uint32_t c) const {
        if (c >= Neff) {
            return U;
        }
        if (cw) {
            return (U * cw[c]) >> 16;  // U < 2^16
        }
        return (c * U) / Neff;
    }
    // cut u moved to the nearest piece boundary of the segment that contains it
    uint32_t snap(uint32_t u) const {
        if (u >= U) {
            return U;
        }
        for (uint32_t b = 0; b < BMAX; ++b) {
            if (nch[b] == 0 || u >= ubase[b + 1]) {
                continue;
            }
            const uint32_t o = u - ubase[b];
            const uint32_t g = o / nch[b];
            const uint32_t k = o - g * nch[b];
            uint32_t v = ((k + ps[b] / 2) / ps[b]) * ps[b];
            v = v < nch[b] ? v : nch[b];
            return ubase[b] + g * nch[b] + v;
        }
        return U;
    }
    uint32_t core_start(uint32_t c) const { return snap(raw_start(c)); }
    uint32_t npieces(uint32_t b, uint32_t /*g*/) const { return npc[b]; }
    uint32_t slot_base(uint32_t b, uint32_t /*g*/) const { return sbase[b]; }
    uint32_t total_pieces(uint32_t /*g*/) const { return tot; }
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
    for (uint32_t b = 0; b < BMAX && n < maxp && a < e; ++b) {
        if (P.nch[b] == 0 || P.ubase[b + 1] <= a || P.ubase[b] >= e) {
            continue;
        }
        const uint32_t ps = P.ps[b];
        for (uint32_t g = 0; g < P.G && n < maxp; ++g) {
            const uint32_t s0 = P.seg_start(b, g), s1 = s0 + P.nch[b];
            if (s1 <= a || s0 >= e) {
                continue;
            }
            const uint32_t x0 = (a > s0 ? a : s0) - s0, x1 = (e < s1 ? e : s1) - s0;  // piece boundaries
            for (uint32_t k = x0 / ps; k * ps < x1 && n < maxp; ++k) {
                Piece& p = out[n++];
                p.b = b;
                p.g = g;
                p.k0 = k * ps;
                p.k1 = (k + 1) * ps < P.nch[b] ? (k + 1) * ps : P.nch[b];
                p.slot = P.sbase[b] + k;
            }
        }
    }
    return n;
}

}  // namespace attn
