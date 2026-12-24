// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// chunk_gated_delta_rule_bw: the circular buffers, block sizes and scratch layout, included by the program factory and
// by the three kernels, so the two sides cannot disagree.  A CB pushed with a block size the host did not size it for
// wraps its fifo, which is a hang rather than an error.

#pragma once

#include <cstdint>

namespace chunk_gated_delta_rule_bw_layout {

// Circular buffers.
constexpr uint32_t cb_const = 0;
constexpr uint32_t cb_colones = 1;
constexpr uint32_t cb_stage = 2;  // dataflow-local staging for the g/beta column gather and scatter
constexpr uint32_t cb_qin = 3;
constexpr uint32_t cb_kin = 4;
constexpr uint32_t cb_vin = 5;
constexpr uint32_t cb_doin = 6;
constexpr uint32_t cb_gatein = 7;
constexpr uint32_t cb_load_item = 8;
constexpr uint32_t cb_load_vb = 9;
constexpr uint32_t cb_ka = 10;
constexpr uint32_t cb_kb = 11;
constexpr uint32_t cb_kc = 12;
constexpr uint32_t cb_kd = 13;
constexpr uint32_t cb_ke = 14;
constexpr uint32_t cb_kf = 15;
constexpr uint32_t cb_ktr = 16;
constexpr uint32_t cb_va = 17;
constexpr uint32_t cb_vb = 18;
constexpr uint32_t cb_vc = 19;
constexpr uint32_t cb_ca = 20;
constexpr uint32_t cb_cbL = 21;
constexpr uint32_t cb_cc = 22;
constexpr uint32_t cb_cd = 23;
constexpr uint32_t cb_ce = 24;
constexpr uint32_t cb_sa = 25;
constexpr uint32_t cb_sb = 26;
constexpr uint32_t cb_veca = 27;
constexpr uint32_t cb_vecb = 28;
constexpr uint32_t cb_vecc = 29;
constexpr uint32_t cb_egr = 30;
constexpr uint32_t cb_gegr = 31;
constexpr uint32_t kNumCbs = 32;

// Named blocks inside the multi-slot CBs.
constexpr uint32_t kNumConstMasks = 5;  // LT, NSTRICT, UT, SLT, SUT
constexpr uint32_t kNumVecASlots = 5;   // decay, gamma, w, beta, dc1
constexpr uint32_t kNumVecBSlots = 9;   // stage-G column accumulators

// The factory fixes the compute config (half-sync DEST, fp32 accumulation), so DEST holds four tiles.
constexpr uint32_t kDestTiles = 4;

constexpr uint32_t kSemPrep = 0;  // Barrier 1: stage P -> stage S
constexpr uint32_t kSemScan = 1;  // Barrier 2: stage S -> stage G

constexpr uint32_t max_of(uint32_t a, uint32_t b) {
    return a > b ? a : b;
}

// The uniform push size of every CB whose block is not a plain product of the block extents.  A CB pushed with two
// different sizes would wrap its fifo, so where a stage needs fewer tiles than the block it leaves the tail unused.
struct CbBlocks {
    uint32_t nconst;    // cb_const: the masks, then the scale, -1, identity and zero tiles
    uint32_t maxv;      // cb_vin
    uint32_t lvb;       // cb_load_vb
    uint32_t litem;     // cb_load_item
    uint32_t maxblk;    // cb_egr
    uint32_t maxblk_g;  // cb_gegr: dq, dk (Ct*Kt) and dv (Ct*Vb); dg, dbeta and dh0 leave through cb_egr
};

constexpr CbBlocks cb_blocks(uint32_t Ct, uint32_t Kt, uint32_t Vb) {
    return {
        kNumConstMasks * Ct * Ct + 4,
        max_of(Ct, Kt) * Vb,
        max_of(
            2 * Ct * Kt + Ct * Vb + Kt * Vb + 1,  // stage-S reverse step
            2 * Ct * Vb + 2 * Kt * Vb),           // stage-G V slice
        Ct * Ct + 4 * Ct,
        max_of(max_of(Ct * Ct, Ct * Kt), max_of(max_of(Ct * Vb, Kt * Vb), 4 * Ct)),
        max_of(Ct * Kt, Ct * Vb),
    };
}

// Tiles per work item of each block the backward keeps in its fp32 DRAM scratch.  Tinv, S_i and v_new are not among
// them: they are the saved forward's A, h and v_new.
struct ItemTiles {
    uint32_t nkcdt, p, vec, u, c, ds, dvnew;
};

constexpr ItemTiles item_tiles(uint32_t Ct, uint32_t Kt, uint32_t Vt) {
    return {Ct * Kt, Ct * Kt, 4 * Ct /* g, beta, Gamma * I, w */, Ct * Vt, Kt * Vt, Kt * Vt, Ct * Vt};
}

// Tile index of each block's first item in the scratch, laid out block after block over the NI items, and its size.
struct ScratchLayout {
    uint32_t nkcdt, p, vec, u, c, ds, dvnew, tiles;
};

constexpr ScratchLayout scratch_layout(uint32_t NI, uint32_t Ct, uint32_t Kt, uint32_t Vt) {
    const ItemTiles item = item_tiles(Ct, Kt, Vt);
    ScratchLayout s{};
    s.nkcdt = 0;
    s.p = s.nkcdt + NI * item.nkcdt;
    s.vec = s.p + NI * item.p;
    s.u = s.vec + NI * item.vec;
    s.c = s.u + NI * item.u;
    s.ds = s.c + NI * item.c;
    s.dvnew = s.ds + NI * item.ds;
    s.tiles = s.dvnew + NI * item.dvnew;
    return s;
}

}  // namespace chunk_gated_delta_rule_bw_layout
