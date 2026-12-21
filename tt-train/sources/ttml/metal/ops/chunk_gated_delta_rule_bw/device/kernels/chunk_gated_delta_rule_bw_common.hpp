// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// chunk_gated_delta_rule_bw: compile-time geometry and tile-address math shared by the reader, writer and compute
// kernels.  The compile-time argument block (indices 0..CT_ACC_BASE-1) is identical across the three binaries; the
// dataflow kernels append their TensorAccessorArgs after it.  Everything else follows from those args and
// chunk_gated_delta_rule_bw_layout.hpp, which the program factory sizes the CBs and the scratch from.
//
// Layout: every tensor is token-major with the heads folded into the last dim, so a page is
// [32 tokens x 32 dims] of ONE head and every block moves as whole pages:
//   q, k        [B, 1, T, HK*K]      v, do   [B, 1, T, HV*V]      g, beta [B, 1, T, HV]
//   (do may instead be head-major [B*HV, 1, T, V])
//   dq, dk      [G*B, 1, T, HK*K]    plane g holds value head hk*G + g; the host sums the G planes (fp32 when
//                                    G > 1, else q's dtype)
//   dv          [B, 1, T, HV*V]      dg, dbeta [B, 1, T, HV]  (the gate dtype)
//   h0, dht, dh0 [B, HV, K, V]       dh0 is in h0's dtype
//   saved h [B*HV, NC, K, V], v_new [B*HV, 1, T, V], A [B*HV, 1, T, C] (f32), the forward's outputs:
//   item wi's block starts at tile wi * ST_S / ST_VNEW / ST_ATTN.  A is T_inv = (I + N)^-1 itself, so the
//   backward never rebuilds the inverse, the states or the corrected values.
// The work item is a VALUE head h; its key head is h / G.

#pragma once

#include <cstdint>

#include "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_bw/device/kernels/chunk_gated_delta_rule_bw_layout.hpp"

using namespace chunk_gated_delta_rule_bw_layout;

constexpr uint32_t gB = get_compile_time_arg_val(0);
constexpr uint32_t gH = get_compile_time_arg_val(1);   // value-head count HV
constexpr uint32_t gHK = get_compile_time_arg_val(2);  // key-head count
constexpr uint32_t Ct = get_compile_time_arg_val(3);   // tiles per chunk
constexpr uint32_t Kt = get_compile_time_arg_val(4);
constexpr uint32_t Vt = get_compile_time_arg_val(5);
constexpr uint32_t Vb = get_compile_time_arg_val(6);   // V tiles per compute pass
constexpr uint32_t NC = get_compile_time_arg_val(7);   // chunks per sequence
constexpr uint32_t ESZ = get_compile_time_arg_val(8);  // input element bytes
// g / beta element bytes: the gate dtype is independent of q's (BF16 or FP32 gates with either input dtype).  The
// reader's column gather reads it and the writer's dg / dbeta scatter writes it: both gradients are in the gate dtype.
constexpr uint32_t GATE_ESZ = get_compile_time_arg_val(9);
// dh0 element bytes: the dtype of the initial state (BF16 or FP32, independent of q's); 4 without one.
constexpr uint32_t STATE_ESZ = get_compile_time_arg_val(10);
constexpr uint32_t HAS_H0 = get_compile_time_arg_val(11);
constexpr uint32_t HAS_DHT = get_compile_time_arg_val(12);
constexpr uint32_t DO_HEAD_MAJOR = get_compile_time_arg_val(13);  // d_out is [B*HV, 1, T, V]

constexpr uint32_t CT_ACC_BASE = 14;

constexpr uint32_t gG = gH / gHK;  // value heads per key head
constexpr uint32_t NVB = Vt / Vb;
constexpr uint32_t Tt = NC * Ct;  // token tiles per sequence
constexpr uint32_t DEST_LIMIT = kDestTiles;
// dq / dk leave as fp32 planes when G > 1: the host sums each key head's G planes before the one rounding to q's dtype.
constexpr bool DQK_F32 = gG > 1;

constexpr uint32_t CHUNK = Ct * 32;
constexpr uint32_t CtCt = Ct * Ct;
constexpr uint32_t CtKt = Ct * Kt;
constexpr uint32_t CtVb = Ct * Vb;
constexpr uint32_t KtVb = Kt * Vb;
constexpr uint32_t CtVt = Ct * Vt;
constexpr uint32_t KtVt = Kt * Vt;

// Uniform CB block sizes (one push size per CB).
constexpr CbBlocks kBlocks = cb_blocks(Ct, Kt, Vb);
constexpr uint32_t NCONST = kBlocks.nconst;
constexpr uint32_t MAXV = kBlocks.maxv;
constexpr uint32_t LVB = kBlocks.lvb;
constexpr uint32_t LITEM = kBlocks.litem;
constexpr uint32_t MAXBLK = kBlocks.maxblk;
constexpr uint32_t MAXBLK_G = kBlocks.maxblk_g;

// Per-item strides of the scratch blocks, and of the saved forward's A / h / v_new.
constexpr ItemTiles kItem = item_tiles(Ct, Kt, Vt);
constexpr uint32_t ST_NKCDT = kItem.nkcdt;
constexpr uint32_t ST_P = kItem.p;
constexpr uint32_t ST_VEC = kItem.vec;
constexpr uint32_t ST_U = kItem.u;
constexpr uint32_t ST_C = kItem.c;
constexpr uint32_t ST_DS = kItem.ds;
constexpr uint32_t ST_DVNEW = kItem.dvnew;
constexpr uint32_t ST_ATTN = CtCt;
constexpr uint32_t ST_S = KtVt;
constexpr uint32_t ST_VNEW = CtVt;

// Tile-index bases of the per-item blocks inside the f32 scratch tensor.
constexpr ScratchLayout kScratch = scratch_layout(gB * gH * NC, Ct, Kt, Vt);
constexpr uint32_t SC_NKCDT = kScratch.nkcdt;
constexpr uint32_t SC_P = kScratch.p;
constexpr uint32_t SC_VEC = kScratch.vec;
constexpr uint32_t SC_U = kScratch.u;
constexpr uint32_t SC_C = kScratch.c;
constexpr uint32_t SC_DS = kScratch.ds;
constexpr uint32_t SC_DVNEW = kScratch.dvnew;

// dq / dk egress: cb_gegr in q's dtype, or cb_egr (fp32) under DQK_F32, each with its uniform push size.
constexpr uint32_t cb_dqk = DQK_F32 ? cb_egr : cb_gegr;
constexpr uint32_t DQK_BLK = DQK_F32 ? MAXBLK : MAXBLK_G;

// cb_const block offsets (tiles).  The reader pushes two blocks: first the masks of stages P and S and the single
// tiles, then the two masks only stage G reads, built after the reader has issued its stage-P loads.
constexpr uint32_t CST_LT = 0;                   // lower-triangular ones, diagonal included
constexpr uint32_t CST_SLT = CtCt;               // strictly-lower ones (the decay-span operand of L)
constexpr uint32_t CST_SUT = 2 * CtCt;           // strictly-upper ones (exclusive reverse cumsum)
constexpr uint32_t CST_SCALE = 3 * CtCt;         // column 0 == scale (stride-0 COL vector)
constexpr uint32_t CST_NEG_ONE = CST_SCALE + 1;  // column 0 == -1 (stride-0 COL vector)
constexpr uint32_t CST_IDENT = CST_SCALE + 2;    // the identity tile
constexpr uint32_t CST_ZERO = CST_SCALE + 3;     // all zeros
constexpr uint32_t NCONST_EARLY = CST_ZERO + 1;
constexpr uint32_t CST_NSTRICT = NCONST_EARLY;    // -1 on the strictly-lower triangle
constexpr uint32_t CST_UT = NCONST_EARLY + CtCt;  // upper-triangular ones, diagonal included
static_assert(kNumConstMasks == 5 && CST_UT + CtCt == NCONST, "cb_const layout above assumes five [C,C] masks");

// cb_veca: the per-item decay column list.  Exactly kNumVecASlots single-block pushes per item, all
// popped at the end, so the fifo cycles back to its base and no block straddles the wrap point.
constexpr uint32_t VA_DECAY = 0;
constexpr uint32_t VA_GAMMA = Ct;
constexpr uint32_t VA_W = 2 * Ct;
constexpr uint32_t VA_BETA = 3 * Ct;
constexpr uint32_t VA_DC1 = 4 * Ct;  // stage P: dc1, column 0 log(Gamma); stage G: Gamma * I, then zero tiles
static_assert(kNumVecASlots == 5, "cb_veca slot layout above assumes five column slots");

// cb_vecb: the stage-G column accumulators, same wrap rule as cb_veca.
constexpr uint32_t VB_DBETA_V = 0;   // rowsum_V(dv_beta . v), summed over V blocks
constexpr uint32_t VB_S1 = Ct;       // rowsum(ndU . U)
constexpr uint32_t VB_DGG = 2 * Ct;  // d(gamma) * gamma
constexpr uint32_t VB_RMC = 3 * Ct;  // rowsum(R - R^T)
constexpr uint32_t VB_DWW = 4 * Ct;  // d(w) * w
constexpr uint32_t VB_DBETA = 5 * Ct;
constexpr uint32_t VB_GAMMA = 6 * Ct;  // Gamma tile
constexpr uint32_t VB_DGGAM = 7 * Ct;  // LT_ones @ (dGamma * Gamma), as a column
constexpr uint32_t VB_UTE = 8 * Ct;    // UT_ones @ (rowsum(R - R^T) + dgg)
static_assert(kNumVecBSlots == 9, "cb_vecb slot layout above assumes nine column slots");

// Page index of tile (token-tile tt, head h, d-tile j) of a token-major [N,1,T,Hx*D] grid whose
// tile row holds hx_dt tiles (Hx * D/32).  `n` is the outermost index (batch, or plane*B + batch).
FORCE_INLINE uint32_t flat_page(uint32_t n, uint32_t tt, uint32_t hx_dt, uint32_t h, uint32_t dt, uint32_t j) {
    return (n * Tt + tt) * hx_dt + h * dt + j;
}
