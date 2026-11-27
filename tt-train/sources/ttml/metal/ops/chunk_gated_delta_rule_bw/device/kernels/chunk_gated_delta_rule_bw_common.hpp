// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// chunk_gated_delta_rule_bw: compile-time geometry and tile-address math shared by the reader,
// writer and compute kernels.  The compile-time argument block (indices 0..CT_ACC_BASE-1) is
// identical across the three binaries; the dataflow kernels append their TensorAccessorArgs after
// it.  Every value here is solved on the host (chunk_gated_delta_rule_bw_program_factory.cpp) and
// the two sides must agree exactly: a CB pushed with a block size the host did not size it for
// wraps its fifo, which is a hang rather than an error.
//
// Layout: every tensor is token-major with the heads folded into the last dim, so a page is
// [32 tokens x 32 dims] of ONE head and every block moves as whole pages:
//   q, k        [B, 1, T, HK*K]      v, do   [B, 1, T, HV*V]      g, beta [B, 1, T, HV]
//   (rank-3 [B, T, X] pages identically; do may instead be head-major [B*HV, 1, T, V])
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

#include "tt-train/sources/ttml/metal/ops/chunk_gated_delta_rule_common/chunk_gated_delta_rule_common.hpp"

constexpr uint32_t gB = get_compile_time_arg_val(0);
// Compile-time arg 1 (T) is host-only: the kernels use Tt (arg 17), and T is a multiple of the chunk size.
constexpr uint32_t gH = get_compile_time_arg_val(2);  // value-head count HV
// Compile-time args 3 (K) and 4 (V) are host-only: the kernels work in tiles (Kt, Vt).
constexpr uint32_t Ct = get_compile_time_arg_val(5);  // tiles per chunk
constexpr uint32_t Kt = get_compile_time_arg_val(6);
constexpr uint32_t Vt = get_compile_time_arg_val(7);
constexpr uint32_t Vb = get_compile_time_arg_val(8);   // V tiles per compute pass
constexpr uint32_t NVB = get_compile_time_arg_val(9);  // Vt / Vb
constexpr uint32_t NC = get_compile_time_arg_val(10);  // chunks per sequence
// Compile-time arg 11 (B*HV) is host-only too.
constexpr uint32_t ESZ = get_compile_time_arg_val(12);  // input element bytes
constexpr uint32_t DEST_LIMIT = get_compile_time_arg_val(13);
constexpr uint32_t HAS_H0 = get_compile_time_arg_val(14);
constexpr uint32_t HAS_DHT = get_compile_time_arg_val(15);
constexpr uint32_t Tt = get_compile_time_arg_val(16);

// Tile-index bases of the per-item blocks inside the f32 scratch tensor.
constexpr uint32_t SC_KCDT = get_compile_time_arg_val(17);
constexpr uint32_t SC_P = get_compile_time_arg_val(18);
constexpr uint32_t SC_VEC = get_compile_time_arg_val(19);
constexpr uint32_t SC_U = get_compile_time_arg_val(20);
constexpr uint32_t SC_C = get_compile_time_arg_val(21);
constexpr uint32_t SC_DS = get_compile_time_arg_val(22);
constexpr uint32_t SC_DVNEW = get_compile_time_arg_val(23);
constexpr uint32_t SEM_PREP = get_compile_time_arg_val(24);
constexpr uint32_t SEM_SCAN = get_compile_time_arg_val(25);

// Uniform CB block sizes (one push size per CB) and named-slot counts.
constexpr uint32_t NCONST = get_compile_time_arg_val(26);    // cb_const pages
constexpr uint32_t NCOL = get_compile_time_arg_val(27);      // cb_colones pages
constexpr uint32_t MAXV = get_compile_time_arg_val(28);      // cb_vin block
constexpr uint32_t LVB = get_compile_time_arg_val(29);       // cb_load_vb block
constexpr uint32_t LITEM = get_compile_time_arg_val(30);     // cb_load_item block
constexpr uint32_t MAXBLK = get_compile_time_arg_val(31);    // cb_egr block
constexpr uint32_t MAXBLK_G = get_compile_time_arg_val(32);  // cb_gegr block
constexpr uint32_t NUM_CONST_MASKS = get_compile_time_arg_val(33);
constexpr uint32_t VECA_BLOCKS = get_compile_time_arg_val(34);
constexpr uint32_t VECB_BLOCKS = get_compile_time_arg_val(35);
constexpr uint32_t gHK = get_compile_time_arg_val(36);            // key-head count
constexpr uint32_t gG = get_compile_time_arg_val(37);             // value heads per key head
constexpr uint32_t DO_HEAD_MAJOR = get_compile_time_arg_val(38);  // d_out is [B*HV, 1, T, V]

// g / beta element bytes: the gate dtype is independent of q's (BF16 or FP32 gates with either input
// dtype).  The reader's column gather reads it and the writer's dg / dbeta scatter writes it: both
// gradients are in the gate dtype.
constexpr uint32_t GATE_ESZ = get_compile_time_arg_val(39);
// dh0 element bytes: the dtype of the initial state (BF16 or FP32, independent of q's); 4 without one.
constexpr uint32_t STATE_ESZ = get_compile_time_arg_val(40);
// dq / dk leave as fp32 planes (1 when G > 1): the host sums each key head's G planes before the one rounding
// to q's dtype.
constexpr uint32_t DQK_F32 = get_compile_time_arg_val(41);

constexpr uint32_t CT_ACC_BASE = 42;

constexpr uint32_t CHUNK = Ct * 32;
constexpr uint32_t CtCt = Ct * Ct;
constexpr uint32_t CtKt = Ct * Kt;
constexpr uint32_t CtVb = Ct * Vb;
constexpr uint32_t KtVb = Kt * Vb;
constexpr uint32_t CtVt = Ct * Vt;
constexpr uint32_t KtVt = Kt * Vt;

// Per-item strides; must mirror the host's scratch map.  ST_ATTN / ST_S / ST_VNEW are the strides of the
// saved forward's A / h / v_new, the others those of the scratch tensor.
constexpr uint32_t ST_ATTN = CtCt;
constexpr uint32_t ST_KCDT = CtKt;
constexpr uint32_t ST_P = CtKt;
constexpr uint32_t ST_VEC = 4 * Ct;  // g, beta, Gamma, w
constexpr uint32_t ST_U = CtVt;
constexpr uint32_t ST_C = KtVt;
constexpr uint32_t ST_S = KtVt;
constexpr uint32_t ST_DS = KtVt;
constexpr uint32_t ST_VNEW = CtVt;
constexpr uint32_t ST_DVNEW = CtVt;

// Circular buffers; must mirror the kCb* constants on the host.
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
// dq / dk egress: cb_gegr in q's dtype, or cb_egr (fp32) under DQK_F32, each with its uniform push size.
constexpr uint32_t cb_dqk = DQK_F32 ? cb_egr : cb_gegr;
constexpr uint32_t DQK_BLK = DQK_F32 ? MAXBLK : MAXBLK_G;

// cb_const block offsets (tiles): NUM_CONST_MASKS [C,C] mask blocks, then the scale and zero tiles.
constexpr uint32_t CST_LT = 0;          // lower-triangular ones, diagonal included
constexpr uint32_t CST_NSTRICT = CtCt;  // -1 on the strictly-lower triangle
constexpr uint32_t CST_UT = 2 * CtCt;   // upper-triangular ones, diagonal included
constexpr uint32_t CST_SLT = 3 * CtCt;  // strictly-lower ones (the decay-span operand of L)
constexpr uint32_t CST_SUT = 4 * CtCt;  // strictly-upper ones (exclusive reverse cumsum)
static_assert(NUM_CONST_MASKS == 5, "cb_const mask layout above assumes five [C,C] mask blocks");
constexpr uint32_t CST_SCALE = NUM_CONST_MASKS * CtCt;     // column 0 == scale (stride-0 COL vector)
constexpr uint32_t CST_ZERO = NUM_CONST_MASKS * CtCt + 1;  // all zeros

// cb_veca: the per-item decay column list.  Exactly VECA_BLOCKS single-block pushes per item, all
// popped at the end, so the fifo cycles back to its base and no block straddles the wrap point.
constexpr uint32_t VA_DECAY = 0;
constexpr uint32_t VA_GAMMA = Ct;
constexpr uint32_t VA_W = 2 * Ct;
constexpr uint32_t VA_BETA = 3 * Ct;
constexpr uint32_t VA_DC1 = 4 * Ct;  // stage P: dc1, every element log(Gamma); stage G: Gamma itself
static_assert(VECA_BLOCKS == 5, "cb_veca slot layout above assumes five column slots");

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
static_assert(VECB_BLOCKS == 9, "cb_vecb slot layout above assumes nine column slots");

// Page index of tile (token-tile tt, head h, d-tile j) of a token-major [N,1,T,Hx*D] grid whose
// tile row holds hx_dt tiles (Hx * D/32).  `n` is the outermost index (batch, or plane*B + batch).
FORCE_INLINE uint32_t flat_page(uint32_t n, uint32_t tt, uint32_t hx_dt, uint32_t h, uint32_t dt, uint32_t j) {
    return (n * Tt + tt) * hx_dt + h * dt + j;
}
