// SPDX-License-Identifier: Apache-2.0
// Prefill row-local RMSNorm (tt/pf_norm.py): shared constants of pf_norm_reader / pf_norm_compute / pf_norm_writer.
//
// A tile row (32 token rows) of the hidden width (WT tiles) is split into P fixed parts of T tiles. Each part's sum of
// squares is one tile (every column = the row sum); the row's total is the left-to-right sum of the P part tiles. The
// parts are the same whatever the core split (G cores per tile row, K = P / G parts per core; G = 1: a core owns
// whole rows), so a row's result does not depend on M or on the core count.
#pragma once
#include <cstdint>

namespace pfn {
constexpr uint32_t CB_A = 0;       // input a (unit's K * T tiles, kept for the apply pass)
constexpr uint32_t CB_X = 1;       // residual x, fp32 (stream, residual mode)
constexpr uint32_t CB_G = 2;       // gamma, rows replicated (stream)
constexpr uint32_t CB_SQ = 3;      // squares of one part, fp32
constexpr uint32_t CB_PART = 4;    // own part sums, fp32 (K tiles)
constexpr uint32_t CB_PARTS = 5;   // all P part sums of the row (written by the row's cores), fp32
constexpr uint32_t CB_PARTS2 = 6;  // same, second norm (residual mode)
constexpr uint32_t CB_S = 7;       // row scale rsqrt(mean + eps), fp32, every column
constexpr uint32_t CB_R = 8;       // residual mode: r = (x + norm(a) * g) * scalar, fp32 (unit's tiles, kept)
constexpr uint32_t CB_OUT = 9;     // output stream (plain: norm(a) [* g]; residual: norm(r)), bf16 or fp32
constexpr uint32_t CB_ONES = 10;   // one bf16 tile of ones
constexpr uint32_t CB_SYNC = 11;   // writer -> compute: r tiles written, CB_R may be reused
constexpr uint32_t CB_EYE = 12;    // one bf16 identity tile (fpu form: sums the part tiles by matmul)

constexpr uint32_t FTB = 4096;  // fp32 tile bytes
constexpr uint32_t BTB = 2048;  // bf16 tile bytes
}  // namespace pfn
