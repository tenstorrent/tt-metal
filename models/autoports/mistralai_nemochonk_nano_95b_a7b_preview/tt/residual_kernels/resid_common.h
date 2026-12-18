// SPDX-License-Identifier: Apache-2.0
// Fused wide-residual kernels for prefill (tt/residual.py, tt/RESIDUAL.md).
//
// Work split: the [T, 3072] streams are R tile-rows x 96 column tiles. Column tile j of every interleaved tensor
// (X_s fp32, u, gamma, h) lives in DRAM bank j % G (G = 8 banks, 96 = 12 G), so a GROUP of G cores, core k reading
// the 12 column tiles j = k + G c, only touches bank k. Groups take tile-rows m, m + NG, ... Per tile-row:
//   pass 1  per column tile: [write X_s <- ret_s X_s + wr_s u (in place)], a_q = sum_s c_qs X_s, sq_q = tf32(a_q^2)
//   stats   part_q = row sums of sum_c sq_q,c (SFPU fp32, broadcast over the columns) -> every group core's landing slot k;
//           rs_q = rsqrt(sum_k part_q,k / 3072 + eps) (fixed slot order: identical bits on the G cores)
//   pass 2  h_q = bf16_rne(a_q * rs_q * gamma_q)
#pragma once

#include <cstdint>

namespace rk {

constexpr uint32_t CB_X = 0;     // X_s tiles of B column tiles, [s][b] (fp32, unpack-to-dest)
constexpr uint32_t CB_U = 1;     // u (bf16, srcA path; or fp32 unpack-to-dest)
constexpr uint32_t CB_XO = 2;    // updated X_s [s][b] (fp32)
constexpr uint32_t CB_A = 3;     // a_q of the core's 12 column tiles, [q][c] (fp32, unpack-to-dest)
constexpr uint32_t CB_SQ = 4;    // a_q^2, [q][c] (fp32, unpack-to-dest)
constexpr uint32_t CB_TMP = 5;   // partial elementwise sum of squares (fp32, unpack-to-dest)
constexpr uint32_t CB_PART = 6;  // partial row sums, [q] (fp32)
constexpr uint32_t CB_LAND = 7;  // landing of the group's partials, 2 x [q][slot] (fp32, unpack-to-dest)
constexpr uint32_t CB_RS = 8;    // rsqrt tiles [q] (fp32, unpack-to-dest)
constexpr uint32_t CB_G = 9;     // gamma tiles (32 equal rows) [q][c] (fp32, unpack-to-dest)
constexpr uint32_t CB_H = 10;    // h output tiles (bf16)

constexpr uint32_t NR = get_named_compile_time_arg_val("nreads");        // 0, 1, 2
constexpr bool WR = get_named_compile_time_arg_val("write") == 1;
constexpr uint32_t NCOL = get_named_compile_time_arg_val("ncol");        // column tiles per core (12)
constexpr uint32_t B = get_named_compile_time_arg_val("chunk");          // column tiles per CB push
constexpr uint32_t G = get_named_compile_time_arg_val("group");          // cores per group = DRAM banks (8)
constexpr uint32_t WT = get_named_compile_time_arg_val("wt");            // column tiles per row (96)
constexpr uint32_t UB = get_named_compile_time_arg_val("u_bytes");       // u tile bytes (2048 bf16, 4096 fp32)
// ablation (timing only, tests): 1 no SFPU math, 2 no unpack/pack in pass 1 / 2 (CB handshakes only),
// 4 no DRAM reads of X / u, 8 no DRAM writes of X' / h
constexpr uint32_t ABL = get_named_compile_time_arg_val("abl");
constexpr uint32_t NBUF = get_named_compile_time_arg_val("nbuf");  // chunks of buffering in CB_X / CB_U / CB_XO / CB_H
// writer: 1 = keep the previous chunk's X' writes in flight while issuing the next (pop after its own writes left)
constexpr uint32_t WLAG = get_named_compile_time_arg_val("wlag");
constexpr uint32_t FB = 4096;
constexpr uint32_t HB = 2048;
constexpr uint32_t NCH = NCOL / B;
static_assert(NCOL % B == 0, "chunk must divide ncol");
static_assert(WT == NCOL * G, "wt = ncol * group");

// compute common runtime args after R, NG
struct Coef {
    uint32_t ret[3], wr[3], c[2][3], inv_n, eps;
};

}  // namespace rk
