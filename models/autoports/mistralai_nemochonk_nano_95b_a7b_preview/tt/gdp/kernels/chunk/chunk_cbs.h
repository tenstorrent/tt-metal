// Chunked GDP prefill: CB ids of the three phases (tt/gdp/chunked.py CB tables must match).
// Rows of a chunk are t-major: r = 3 t + j (sub-step j of token t), 96 rows = 3 row tiles i.
// Lower tiles (i, s), s <= i, are numbered 0, 1, 2 = (0,0), (1,1), (2,2); 3 = (1,0), 4 = (2,0), 5 = (2,1).
#pragma once
#include <cstdint>
// profiler zones; GC_ZONES_OFF (chunked.py, NEMO_GDP_PROF_PHASE) drops them from the phases not being profiled (the
// device profiler's marker buffer holds about one phase's worth)
#ifndef GC_EXPT  // timing experiments (chunked.py NEMO_GDP_EXPT; wrong results)
#define GC_EXPT 0
#endif
#ifdef GC_ZONES_OFF
#define GC_ZONE(name)
#else
#define GC_ZONE(name) DeviceZoneScopedN(name)
#endif
namespace gcb {
// phase 1 (transfer pairs) and phase 3 (outputs)
constexpr uint32_t cb_k = 0;      // bf16 12 (reader): K rows t-major, tile i*4+kt
constexpr uint32_t cb_v = 1;      // bf16 6 (reader, p1): V rows t-major, tile i*2+vt
constexpr uint32_t cb_ga = 2;     // fp32 (reader scratch): the raw g and beta tiles
constexpr uint32_t cb_c = 4;      // fp32 12: constants (chunk_compute.h C_*)
constexpr uint32_t cb_g = 6;      // fp32 7: Gamma_i (0..2), ratn_i = -exp(G_L - G) (3..5), GLI (6) (p3: Gamma_t)
constexpr uint32_t cb_b = 7;      // fp32 3 (reader, p1): beta by row, tf32-rounded
constexpr uint32_t cb_d = 8;      // fp32 6: p1 F = b * exp(G_r - G_r') * (r' < r) per lower tile; p3 E_s (3)
constexpr uint32_t cb_kn = 9;     // fp32 12: normalized K (p3)
constexpr uint32_t cb_kt = 10;    // fp32 12: transposed tiles (Kn^T, then K~^T)
constexpr uint32_t cb_n = 11;     // fp32 6: N per lower tile (p3: S hi 8)
constexpr uint32_t cb_inv = 12;   // fp32 6: the diagonal tiles of T = (I + N)^-1 (queue of 2 x 3) (p3: S lo 8, bf16)
constexpr uint32_t cb_toff = 13;  // fp32 3: T (1,0), (2,1), (2,0) (p3: U 6)
constexpr uint32_t cb_ob = 14;    // fp32 3: N * M_k, then Z
constexpr uint32_t cb_kb = 15;    // fp32 12: diag(b Gamma) Kn, then K~neg (p3: QK 3)
constexpr uint32_t cb_vb = 16;    // fp32 6: diag(b) V (p3: O 2)
constexpr uint32_t cb_w = 17;     // fp32 12: W
constexpr uint32_t cb_u = 18;     // fp32 6: U0
constexpr uint32_t cb_a = 19;     // fp32 16: A (out)
constexpr uint32_t cb_bo = 20;    // fp32 8: B (out)
constexpr uint32_t cb_tmp = 21;   // fp32 4
constexpr uint32_t cb_tmp2 = 22;  // fp32 4 (p3: Qn)
constexpr uint32_t cb_xb = 23;    // fp32 3
constexpr uint32_t cb_wo = 24;    // fp32 12: W (out)
constexpr uint32_t cb_uo = 25;    // fp32 6: U0 (out)
constexpr uint32_t cb_rs = 26;    // fp32 1 (p3); p1 6: rk by row (0..2), rk by column (3..5) per row tile
constexpr uint32_t cb_br = 3;     // fp32 3 (p1): b * rk by row (cb_z is p3 only)
constexpr uint32_t cb_q = 27;     // bf16 4: Q rows (p3)
constexpr uint32_t cb_sc = 28;    // fp32 8 UnpackToDestFp32: S^T at the chunk start (p3)
constexpr uint32_t cb_gx = 29;    // fp32 UnpackToDestFp32 (reader): exact gate tiles (chunk_dm.h gate_tiles_p1 / _p3)
constexpr uint32_t cb_z = 3;      // bf16 2 (p3 reader, GDP_FUSE_NORM): z of the item's tokens
constexpr uint32_t cb_on = 5;     // fp32 2 (p3 reader, GDP_FUSE_NORM): o_norm weight row-broadcast tiles
constexpr uint32_t cb_negm = 5;   // fp32 4 (p1): -M_k, k = 2 .. 16 (never popped)
constexpr uint32_t cb_pn = 19;    // fp32 3 (p3, GDP_FUSE_NORM): p = o * silu(z) (2), sum of p^2 over the pair
constexpr uint32_t cb_kraw = 30;  // bf16 12 (reader scratch): the j-major K (12) or V (6) source tiles
// phase 2 (scan)
constexpr uint32_t cb_s = 0;      // fp32 4 UnpackToDestFp32: S^T column vt (exact)
constexpr uint32_t cb_ain = 1;    // fp32 16: A
constexpr uint32_t cb_bin = 2;    // fp32 4 UnpackToDestFp32: B column vt
constexpr uint32_t cb_hi = 3, cb_lo = 4;  // fp32 4
constexpr uint32_t cb_so = 5;     // fp32 4: S^T at each chunk start, then the final state (out)
constexpr uint32_t cb_sol = 7;    // bf16 4: S^T lo at each chunk start (out)
constexpr uint32_t cb_s0 = 6;     // fp32 4 UnpackToDestFp32: the initial state (reader; a CB has one producer)
// p1 gate tiles in cb_gx: GC_i (0..2: G of row 32 i + x), GR_s (3..5: G of column 32 s + c), GL (6)
constexpr uint32_t GX_P1 = 7, GX_GC = 0, GX_GR = 3, GX_GL = 6;
// p3 gate tiles in cb_gx: GCt (0: G of token row t), GR_s (1..3)
constexpr uint32_t GX_P3 = 4, GX3_GC = 0, GX3_GR = 1;
}  // namespace gcb
