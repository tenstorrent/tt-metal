// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes solve: one (value head, lane) item per core, the lane's R rows (tile rows row0 .. row0 + R - 1) at once.
// With S the 128 x 128 state, row r of the recurrence is
//   S'_r = d_r S_(r-1),  delta_r = beta_r (v_r - k_r S'_r),  S_r = S'_r + k_r^T delta_r,  o_r = q_r S_r / sqrt(128),
// so with D_r = d_1 .. d_r and P_rs = d_(s+1) .. d_r every row follows from the state before row 1 alone:
//   delta_r = beta_r (v_r - D_r k_r S_0) - sum over s < r of beta_r P_rs (k_r k_s^T) delta_s
//   o_r     = (D_r q_r S_0 + sum over s <= r of P_rs (q_r k_s^T) delta_s) / sqrt(128)
//   S_c     = D_c S_0 + sum over s <= c of P_cs k_s^T delta_s.
// K S_0 and Q S_0 are one tile product each for all rows; delta comes from R - 1 sweeps of its strictly triangular
// system. Nothing is stored per row but k, delta and d: the next pass applies the c rows it finds committed to the
// state first and writes that state back, so a pass needs no separate commit and a lane that committed nothing keeps
// its state.
#pragma once
#include <cstdint>

constexpr uint32_t CB_QKV = 0, CB_V = 1, CB_Z = 3, CB_AB = 4, CB_DTNA = 5, CB_W = 6, CB_STATE = 7, CB_KPREV = 8;
constexpr uint32_t CB_SCALER = 9, CB_CONVSUM = 10, CB_SQ = 12, CB_GALL = 13, CB_UNIT = 14, CB_QROW = 15, CB_KROW = 16;
constexpr uint32_t CB_KCOL = 17, CB_DPREV = 18, CB_WPREV = 19, CB_KW = 20, CB_S = 21, CB_SOUT = 22, CB_V0 = 23;
constexpr uint32_t CB_O0 = 24, CB_DIAG = 25, CB_M = 26, CB_L = 27, CB_X = 28, CB_DELTA = 29, CB_DOUT = 30, CB_O = 31;
constexpr uint32_t CB_OUTG = 32, CB_RS = 33, CB_KOUT = 34, CB_SCALAR = 35, CB_SCRATCH = 36;
// the gated norm's buffers share the l2 norm's
constexpr uint32_t CB_NRMW = CB_SQ, CB_NRM = CB_UNIT, CB_SIG = CB_KW, CB_SQO = CB_V0;
// CB_DIAG, diagonal tiles: beta_r, -beta_r D_r, D_r.  CB_M, triangular tiles: -beta_r P_rs (s < r), P_rs (s <= r).
constexpr uint32_t DIAG_BETA = 0, DIAG_READ = 1, DIAG_DECAY = 2, M_DELTA = 0, M_OUT = 1;
// Both RISCs read the state, most of what an item reads, each half of it on its own NoC: SEM_STATE says that the
// writer's half is in.  Neither asks for it before its small early reads are in: it would hold them up.
constexpr uint32_t SEM_STATE = 0;
constexpr uint32_t HT = 4, STATE_TILES = 16, TILE_BF16 = 2048, TILE_FP32 = 4096;

constexpr uint32_t element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ONE = 0x3F800000u, SIGN = 0x80000000u;

// fp32 product of normal numbers (zero and denormal operands or results give a signed zero), rounded to nearest even.
inline uint32_t fmul(uint32_t a, uint32_t b) {
    const uint32_t sign = (a ^ b) & SIGN;
    const int32_t ea = (a >> 23) & 0xFF, eb = (b >> 23) & 0xFF;
    if (ea == 0 || eb == 0) {
        return sign;
    }
    const uint64_t product = static_cast<uint64_t>((a & 0x7FFFFF) | 0x800000) * ((b & 0x7FFFFF) | 0x800000);
    const uint32_t up = static_cast<uint32_t>(product >> 47);
    const uint32_t shift = 23 + up;
    uint32_t mantissa = static_cast<uint32_t>(product >> shift);
    const uint32_t rest = static_cast<uint32_t>(product) & ((1u << shift) - 1), half = 1u << (shift - 1);
    mantissa += rest > half || (rest == half && (mantissa & 1));
    const int32_t exponent = ea + eb - 127 + static_cast<int32_t>(up);
    if (exponent <= 0) {
        return sign;
    }
    return sign | ((static_cast<uint32_t>(exponent) << 23) + (mantissa - 0x800000));
}
FORCE_INLINE void zero_tiles(uint32_t addr, uint32_t bytes) {  // the caller barriers
    for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + done, MEM_ZEROS_SIZE);
    }
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
// Tiles [first, first + STATE_TILES / 2) of the item's state to their places in the buffer at `to`.
template <typename State>
FORCE_INLINE void read_half_state(const State& state, uint32_t item, uint32_t first, uint32_t to) {
    for (uint32_t t = first; t < first + STATE_TILES / 2; ++t) {
        noc_async_read(state.get_noc_addr(item * STATE_TILES + t), to + t * TILE_FP32, TILE_FP32);
    }
}
#endif
