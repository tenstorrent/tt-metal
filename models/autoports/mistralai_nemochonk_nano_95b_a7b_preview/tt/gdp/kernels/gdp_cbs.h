// GDP decode stage: circular-buffer ids shared by the reader, compute and writer stage headers.
// One (user, head) item per loop iteration; every CB holds exactly one item's pages (see tt/gdp/decode.py CBS).
// "copy" CBs are unpacked to DST as exact fp32 (UnpackToDestFp32); "mm" CBs go through srcA/srcB (tf32 operands).
// The ids can be remapped by defining GDP_CB_BASE before including (all ids are GDP_CB_BASE + offset).
#pragma once
#include <cstdint>

#ifndef GDP_CB_BASE
#define GDP_CB_BASE 0
#endif

namespace gdp {
constexpr uint32_t B = GDP_CB_BASE;
// inputs (reader -> compute)
constexpr uint32_t cb_x = B + 0;    // bf16 1: item tile, row r = conv channels 32r..32r+31 of the head (rows 22-31 zero)
constexpr uint32_t cb_h = B + 1;    // bf16 3: conv history x_{t-3}, x_{t-2}, x_{t-1} in the item-tile layout
constexpr uint32_t cb_hc = B + 2;   // bf16 6: conv taps w0..w3 (item-tile layout), -o_norm at row 3 (2 tiles)
constexpr uint32_t cb_hf = B + 3;   // fp32 2 copy: dt_bias tile, -exp(A_log) tile (every element)
constexpr uint32_t cb_z = B + 4;    // bf16 2: output gate z at row 3 (64 values over 2 tiles), other rows zero
constexpr uint32_t cb_gt = B + 5;   // bf16 3: decay logit (every element); beta logits by column; by row
constexpr uint32_t cb_s = B + 6;    // fp32 8 mm  : state S^T [128 k, 64 v], tile (kt, vt) at kt*2+vt
constexpr uint32_t cb_sc = B + 7;   // fp32 8 copy: the same L1 as cb_s
constexpr uint32_t cb_cb = B + 8;   // bf16 14: constants (J, Gm, Esel0-3, Fsel0-1, EselT0-3, Lneg, I4), never popped
constexpr uint32_t cb_cf = B + 9;   // fp32 4 copy: constants (row scale, row add, q row scale, q col scale), never popped
// intermediates (compute only)
constexpr uint32_t cb_c = B + 10;   // fp32 1 copy: Graw = K4raw K4raw^T
constexpr uint32_t cb_c2 = B + 11;  // fp32 1 mm: D = Graw * I4
constexpr uint32_t cb_t1 = B + 12;  // fp32 2 copy (per item): rk by row (rr), rk by column (rc)
constexpr uint32_t cb_n = B + 13;   // fp32 1 mm (per item): the item tile after conv + silu (not normalized)
constexpr uint32_t cb_nt = B + 14;  // fp32 1 mm: its transpose
constexpr uint32_t cb_k4 = B + 15;  // fp32 4 mm: rows k0,k1,k2,q per k chunk (not normalized)
constexpr uint32_t cb_v = B + 16;   // fp32 2 mm: rows v0,v1,v2 per v chunk
constexpr uint32_t cb_k3 = B + 17;  // fp32 4 mm: columns k0,k1,k2 per k chunk
constexpr uint32_t cb_gb = B + 18;  // fp32 4 copy: g, Bc, -Bc*g, Br
constexpr uint32_t cb_r = B + 19;   // fp32 2 mm: K4 S^T
// id B + 20 is free (no CB): the fused block program may place one of its CBs there on the GDP cores
constexpr uint32_t cb_na = B + 21;  // fp32 1 mm: -A (strict lower, row scaled by b)
constexpr uint32_t cb_x1 = B + 22;  // fp32 1 mm: Horner step 1
constexpr uint32_t cb_x2 = B + 23;  // fp32 1 mm: Horner step 2
constexpr uint32_t cb_m = B + 24;   // fp32 2 mm: Winv diag(b), -Winv diag(b g rk); state update: diag(rk) U
constexpr uint32_t cb_u = B + 25;   // fp32 2 mm  : U4 (rows u0,u1,u2,-o)
constexpr uint32_t cb_uc = B + 26;  // fp32 2 copy: the same L1 as cb_u
constexpr uint32_t cb_p = B + 27;   // fp32 2 copy: -o * silu(z)
constexpr uint32_t cb_p2 = B + 28;  // fp32 2 mm: its square
// outputs (compute -> writer)
constexpr uint32_t cb_out = B + 29;  // bf16 2: p at row 3
constexpr uint32_t cb_sn = B + 30;   // fp32 8: new state S^T
// reader scratch (standalone mode: the projection tiles of one head)
constexpr uint32_t cb_prj = B + 31;  // bf16 25

constexpr uint32_t n_const_bf16 = 14, n_const_fp32 = 4;
constexpr uint32_t c_LQ = 2, c_QCOL = 3;  // cb_cf: Lneg with row 3 times 128^-0.5; 1 on cols 0..2, 128^-0.5 on col 3
constexpr uint32_t c_J = 0, c_GM = 1, c_ESEL = 2, c_FSEL = 6, c_ESELT = 8, c_LNEG = 12, c_I4 = 13;
constexpr uint32_t state_tiles = 8;
}  // namespace gdp
