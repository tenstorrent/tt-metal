// Chunked GDP prefill: CB ids of the three phases (tt/gdp/chunked.py CB tables must match).
#pragma once
#include <cstdint>
namespace gcb {
// phase 1 (transfer pairs) and phase 3 (outputs)
constexpr uint32_t cb_k = 0;      // bf16 12: K rows of the chunk, tile j*4+kt
constexpr uint32_t cb_v = 1;      // bf16 6: V, tile j*2+vt
constexpr uint32_t cb_ga = 2;     // fp32: reader scratch (the raw g and beta tiles)
constexpr uint32_t cb_sel = 3;    // fp32: column selectors (p1: E_h, E_{8+h}, E_{14+h}, E_{20+h}; p3: E_h)
constexpr uint32_t cb_c = 4;      // fp32 5: constants (chunk_compute.h C_*)
constexpr uint32_t cb_gs = 5;     // fp32 1: G
constexpr uint32_t cb_g = 6;      // fp32 4: G, Gamma, ratn, GLI (p3: Gamma)
constexpr uint32_t cb_b = 7;      // fp32 3 (reader): beta_j broadcast along rows, tf32-rounded
constexpr uint32_t cb_d = 8;      // fp32 1: Dt
constexpr uint32_t cb_kn = 9;     // fp32 12: normalized K
constexpr uint32_t cb_kt = 10;    // fp32 12: transposed tiles
constexpr uint32_t cb_pa = 11, cb_pb = 12, cb_ta = 13, cb_tb = 14;  // fp32 9 each (p3: 11/12 = hi/lo 8, 13 = Un 6)
constexpr uint32_t cb_kb = 15;    // fp32 12 (p3: QK 3)
constexpr uint32_t cb_vb = 16;    // fp32 6 (p3: O 2)
constexpr uint32_t cb_w = 17;     // fp32 12: W
constexpr uint32_t cb_u = 18;     // fp32 6: U0
constexpr uint32_t cb_a = 19;     // fp32 16: A (out)
constexpr uint32_t cb_bo = 20;    // fp32 8: B (out)
constexpr uint32_t cb_tmp = 21;   // fp32 4
constexpr uint32_t cb_tmp2 = 22;  // fp32 4 (p3: Qn)
constexpr uint32_t cb_gt = 23;    // fp32 1
constexpr uint32_t cb_wo = 24;    // fp32 12: W (out)
constexpr uint32_t cb_uo = 25;    // fp32 6: U0 (out)
constexpr uint32_t cb_rs = 26;    // fp32 1
constexpr uint32_t cb_q = 27;     // bf16 4: Q rows (p3)
constexpr uint32_t cb_sc = 28;    // fp32 8 UnpackToDestFp32: S^T at the chunk start (p3)
constexpr uint32_t cb_gx = 29;    // fp32 3 UnpackToDestFp32 (reader): G_t by row, G_t' by column, G_L (chunk_dm.h)
// phase 2 (scan)
constexpr uint32_t cb_s = 0;      // fp32 4 UnpackToDestFp32: S^T column vt (exact)
constexpr uint32_t cb_ain = 1;    // fp32 16: A
constexpr uint32_t cb_bin = 2;    // fp32 4 UnpackToDestFp32: B column vt
constexpr uint32_t cb_hi = 3, cb_lo = 4;  // fp32 4
constexpr uint32_t cb_so = 5;     // fp32 4: S^T at each chunk start, then the final state (out)
constexpr uint32_t cb_s0 = 6;     // fp32 4 UnpackToDestFp32: the initial state (reader; a CB has one producer)
}  // namespace gcb
