// SPDX-License-Identifier: Apache-2.0
// Attention stage (gemma-4-12B decode): work split shared by the data-movement kernels.
//
// Segments (user b, kv group g), b < B active (pos >= 0). Segment covers tile rows t0..t1 of user b (t0 = lo/32,
// t1 = pos/32, lo = sliding ? max(0,pos-1023) : 0), split into nch = ceil(nt/KB) chunks of KB tile rows (the last
// chunk is padded and masked).
//
// Batch invariance: the chunks of a segment form npc = ceil(nch/ps) pieces of ps = max(PSMIN, ceil(nch/NPU)) chunks
// (the last may be shorter). Taper (CT_TAPER = F << 8 | T, 0 off): the segment's last ~T/16 of its chunks go into
// pieces of max(1, ps/F) chunks instead (nbig pieces of ps, then the small ones), so the pieces claimed last are
// short; still a function of the position only. Each piece is one partial softmax (on one core, its chunks in order). A
// reducer combines a user's pieces as consecutive rows of its stack of 32-row blocks. The reducer's matmul sums a
// block's rows in aligned groups (8, then 16, then 32: tests/probe_mm_position.py), so a user with <= 16 pieces takes a
// 16-row half block (rows 0..15 or 16..31 give the same sums) and a larger user starts at a block's row 0; rows of
// other users add exact zeros. The blocks are summed in a fixed order into rows that never mix users. All of this
// depends only on the user's position and the layer kind, never on the other users or on which core computes what.
//
// Which core computes which piece is free. Pieces are numbered n user-major (user, group, piece) and dealt to the
// cores in rounds of M = min(MROUND, total) pieces: core c takes [r*M + m(c), r*M + m(c+1)) of round r, with
// m(c) = floor(c*M/N), or floor(M*cw[c]/65536) with a cumulative weight table cw[0..N] (cw[N] = 65536) when there
// are >= WMIN_UNITS * N pieces. Each core works through its pieces in order, so users complete one after another:
// the reducer stack is a ring of RB blocks (users' rows in user order); a chunk core writes a piece of a block only
// after every reducer has freed that ring slot's previous block (each reducer's freed-block counter).
#pragma once
#include <cstdint>

namespace attn {

constexpr uint32_t BMAX = 16;
constexpr uint32_t WMIN_UNITS = 5;  // weighted split only when there are >= WMIN_UNITS * N pieces
constexpr uint32_t MROUND = 128;    // pieces per dealing round

struct Plan {
    uint32_t B, G, N, KB, npu, psmin, taper, ps2;
    uint32_t ntot, M, nblk;       // pieces (all groups), round size, stack blocks (per group)
    const volatile uint32_t* cw;  // cumulative core weights (or nullptr: even split)
    bool sliding;
    int32_t pos[BMAX];
    uint32_t lo[BMAX], t0[BMAX], nt[BMAX], nch[BMAX], ps[BMAX], npc[BMAX];
    uint32_t nbig[BMAX], pss[BMAX];  // pieces of ps chunks, then pieces of pss chunks (taper; else pss = ps)
    uint32_t nbase[BMAX + 1];  // first piece number of user b
    uint32_t hq[BMAX];         // first stack row of user b / 16 (half blocks; block hq / 2, ring slot block % RB)

    void init(
        const volatile int32_t* p,
        uint32_t B_,
        uint32_t G_,
        uint32_t N_,
        uint32_t KB_,
        bool sliding_,
        uint32_t npu_,
        uint32_t psmin_,
        const volatile uint32_t* cw_ = nullptr,
        uint32_t taper_ = 0,
        uint32_t ps2_ = 0) {
        taper = taper_;
        ps2 = ps2_;
        B = B_;
        G = G_;
        N = N_;
        KB = KB_;
        npu = npu_;
        psmin = psmin_;
        sliding = sliding_;
        ntot = 0;
        uint32_t h = 0;  // next free half block
        for (uint32_t b = 0; b < BMAX; ++b) {
            nbase[b] = ntot;
            hq[b] = h;
            int32_t pp_ = b < B ? p[b] : -1;
            pos[b] = pp_;
            if (pp_ < 0) {
                lo[b] = t0[b] = nt[b] = nch[b] = ps[b] = npc[b] = nbig[b] = pss[b] = 0;
                continue;
            }
            uint32_t pp = (uint32_t)pp_;
            uint32_t l = (sliding && pp >= 1023) ? pp - 1023 : 0;
            lo[b] = l;
            t0[b] = l >> 5;
            nt[b] = (pp >> 5) - t0[b] + 1;
            nch[b] = (nt[b] + KB - 1) / KB;
            uint32_t s = (nch[b] + npu - 1) / npu;
            ps[b] = s > psmin ? s : psmin;
            // long segments (CT_PS2 = PSBIG << 16 | NPU2): pieces above PSBIG chunks split into ~NPU2 pieces instead
            // (more pieces than cores, so the claims balance cores that read at different rates)
            if (ps2 != 0 && ps[b] > (ps2 >> 16)) {
                const uint32_t s2 = (nch[b] + (ps2 & 0xFFFF) - 1) / (ps2 & 0xFFFF);
                ps[b] = s2 > (ps2 >> 16) ? s2 : (ps2 >> 16);
            }
            npc[b] = (nch[b] + ps[b] - 1) / ps[b];
            nbig[b] = npc[b];
            pss[b] = ps[b];
            if (taper != 0) {
                const uint32_t f = taper >> 8, tl = nch[b] * (taper & 0xFF) / 16;
                const uint32_t sp = ps[b] / f;
                pss[b] = sp > 0 ? sp : 1;
                nbig[b] = (nch[b] - tl) / ps[b];
                npc[b] = nbig[b] + (nch[b] - nbig[b] * ps[b] + pss[b] - 1) / pss[b];
            }
            ntot += G * npc[b];
            if (npc[b] <= 16) {
                h += 1;
            } else {
                h = (h + 1) & ~1u;  // from a block's row 0
                hq[b] = h;
                h += 2 * ((npc[b] + 31) / 32);
            }
        }
        nbase[BMAX] = ntot;
        nblk = (h + 1) / 2;
        // even split: rounds of N pieces, one per core (a round of 128 gave the same 38 cores 2 pieces every round:
        // 16 vs 8 chunks per core at b16); weighted split: rounds of MROUND
        const uint32_t mr = cw_ != nullptr && cw_[N] == 65536 ? MROUND : N;
        M = ntot < mr ? ntot : mr;
        cw = (cw_ != nullptr && cw_[N] == 65536 && ntot >= WMIN_UNITS * N) ? cw_ : nullptr;
    }
    // first piece of core c within a round
    uint32_t mstart(uint32_t c) const {
        if (cw) {
            return (M * cw[c]) >> 16;
        }
        return (c * M) / N;
    }
    uint32_t npieces(uint32_t b) const { return npc[b]; }
    // chunks [k0, k1) of piece i of segment b
    void bounds(uint32_t b, uint32_t i, uint32_t& k0, uint32_t& k1) const {
        const uint32_t s = i < nbig[b] ? ps[b] : pss[b];
        k0 = i < nbig[b] ? i * ps[b] : nbig[b] * ps[b] + (i - nbig[b]) * pss[b];
        k1 = k0 + s < nch[b] ? k0 + s : nch[b];
    }
    uint32_t row(uint32_t b, uint32_t i) const { return hq[b] * 16 + i; }  // stack row of piece i of user b
    uint32_t first_block(uint32_t b) const { return hq[b] / 2; }
    uint32_t last_block(uint32_t b) const { return (hq[b] * 16 + npc[b] - 1) / 32; }  // active users only
    // stack blocks every reducer must have freed before piece i of user b may be written (ring of rb blocks)
    uint32_t need(uint32_t b, uint32_t i, uint32_t rb) const {
        const uint32_t blk = row(b, i) / 32;
        return blk >= rb ? blk - rb + 1 : 0;
    }
    // blocks to hand to the reducer after a piece with need `nd`: blocks [next, nd); advances `next`
    uint32_t blocks_before(uint32_t nd, uint32_t& next) const {
        const uint32_t e = nd < nblk ? nd : nblk;
        const uint32_t n = e > next ? e - next : 0;
        next += n;
        return n;
    }
    // chunk needs a mask: first chunk when lo is not tile aligned, last chunk when it runs past pos
    bool mask_first(uint32_t b) const { return (lo[b] & 31) != 0; }
    bool mask_last(uint32_t b) const { return ((t0[b] + nch[b] * KB) << 5) - 1 > (uint32_t)pos[b]; }
};

struct Piece {
    uint32_t b, g, k0, k1;  // chunks [k0, k1) of segment (b, g)
    uint32_t i;             // piece index within the segment: stack row P.row(b, i)
};

// Piece number n (all cores' pieces in one order: user, group, index).
inline Piece piece_of(const Plan& P, uint32_t n) {
    uint32_t b = 0;
    while (P.nbase[b + 1] <= n) {
        ++b;
    }
    const uint32_t o = n - P.nbase[b];
    Piece p;
    p.b = b;
    p.g = o / P.npc[b];
    p.i = o - p.g * P.npc[b];
    P.bounds(b, p.i, p.k0, p.k1);
    return p;
}

// Pieces of core c, in order. Returns count (<= maxp).
inline uint32_t core_pieces(const Plan& P, uint32_t c, Piece* out, uint32_t maxp, bool snake) {
    if (P.ntot == 0) {
        return 0;
    }
    const uint32_t a = P.mstart(c), e = P.mstart(c + 1);
    uint32_t n_ = 0, b = 0;
    for (uint32_t r = 0; r * P.M < P.ntot && n_ < maxp; ++r) {
        // snake: odd rounds deal from the last core, so the partial last round does not land on the first cores
        // (the H cores, which also run norm + RoPE) every time
        const bool rev = snake && (r & 1);
        const uint32_t lo = r * P.M + (rev ? P.M - e : a), hi = r * P.M + (rev ? P.M - a : e);
        for (uint32_t n = lo; n < hi && n < P.ntot && n_ < maxp; ++n) {
            while (P.nbase[b + 1] <= n) {
                ++b;
            }
            const uint32_t o = n - P.nbase[b];
            const uint32_t g = o / P.npc[b];
            const uint32_t i = o - g * P.npc[b];
            Piece& p = out[n_++];
            p.b = b;
            p.g = g;
            p.i = i;
            P.bounds(b, i, p.k0, p.k1);
        }
    }
    return n_;
}

}  // namespace attn
