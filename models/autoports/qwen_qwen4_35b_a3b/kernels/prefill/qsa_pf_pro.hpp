// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill prologue (tt/qsa_prefill.py): per tile-row of 32 tokens of the projection output xw [Sp, 3200] fp32
// (q 4 x 256 | gate 4 x 256 | k | v | q_idx 4 x 128 | k_idx):
//   q heads  -> RMSNorm(1 + w_q) + RoPE -> q16 [1, 4, Sp, 256] bf16 TILE (SDPA input)
//   k        -> RMSNorm(1 + w_k) + RoPE -> kv [Sp, 512] bf16 TILE columns 0..255
//   v        -> bf16                     -> kv columns 256..511
//   q_idx    -> RMSNorm(1 + w_iq) + RoPE -> iq [1, 4, Sp, 128] fp32 TILE (score kernel input)
// fp32 SFPU math in DST (as the decode prologue, kernels/stages/qsa_compute.hpp rmsnorm / rope_tile).
// Units per tile-row (in order): 0-3 q heads (8 tiles), 4 k (8), 5 v (8), 6-9 q_idx heads (4).
// Runtime args (all RISCs): me, NC, ntr (tile-rows), xw_addr, rope_addr (cos | sin [Sp, 64] fp32 TILE: 2 tiles per
// tile-row), w_addr (norm weight tiles [32, 640] fp32: q 0-7, k 8-15, q_idx 16-19), q_addr, kv_addr, iq_addr, Spt,
// rk_addr (0 = off; debug: the k unit's 1 / rms tile per tile-row, [Sp, 32] fp32 TILE, column 0).
#pragma once
#include <cstdint>

namespace qpro {
constexpr uint32_t CB_X = 0, CB_W = 1, CB_R = 2, CB_T = 3, CB_T2 = 4, CB_O16 = 5, CB_O32 = 6;
constexpr uint32_t CB_RK = 7;  // debug 1 / rms tile (own CB: a 1-tile push into CB_O32 would make its 4-tile pushes
                               // straddle the buffer end)
constexpr uint32_t NUNIT = 10;

struct Args {
    uint32_t me, NC, ntr, xw_addr, rope_addr, w_addr, q_addr, kv_addr, iq_addr, Spt, rk_addr;
};
#define QPRO_ARGS(a)                        \
    a.me = get_arg_val<uint32_t>(0);        \
    a.NC = get_arg_val<uint32_t>(1);        \
    a.ntr = get_arg_val<uint32_t>(2);       \
    a.xw_addr = get_arg_val<uint32_t>(3);   \
    a.rope_addr = get_arg_val<uint32_t>(4); \
    a.w_addr = get_arg_val<uint32_t>(5);    \
    a.q_addr = get_arg_val<uint32_t>(6);    \
    a.kv_addr = get_arg_val<uint32_t>(7);   \
    a.iq_addr = get_arg_val<uint32_t>(8);   \
    a.Spt = get_arg_val<uint32_t>(9);       \
    a.rk_addr = get_arg_val<uint32_t>(10);

// unit u: first xw tile column, tiles, weight tile offset (or NO_W: no norm), output kind
constexpr uint32_t NO_W = 0xFF;
inline uint32_t unit_col(uint32_t u) { return u < 4 ? 8 * u : u == 4 ? 64 : u == 5 ? 72 : 80 + 4 * (u - 6); }
inline uint32_t unit_nt(uint32_t u) { return u < 6 ? 8 : 4; }
inline uint32_t unit_w(uint32_t u) { return u < 4 ? 0 : u == 4 ? 8 : u == 5 ? NO_W : 16; }
inline bool unit_bf16(uint32_t u) { return u < 6; }
}  // namespace qpro
