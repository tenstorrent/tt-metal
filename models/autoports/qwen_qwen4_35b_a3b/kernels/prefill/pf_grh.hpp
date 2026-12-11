// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR head: per branch b, n_b = r_b / sqrt(mean(r_b^2) + eps) * (1 + w_b) (fp32 SFPU), written as fp32 n_b
// [Sl, 2048] (the tail's input) and as bf16 into the concatenated W_down input n16 [Sl, 8192] (columns 2048 b ..).
// Replaces 4 rms_norm + 4 multiply + 4 typecast + concat (tt/prefill.py Prefill.gr, Opts.gr_head).
// r_b: fp32 TILE [Sl, 2048]; w_b: the fp32 TILE [1, 1, 1, 2048] scale (row 0 of each tile; read once into a compact
// 128 B per tile cache, rebuilt into a row-0 tile per use: the SFPU row broadcast reads row 0 only).
// Work unit = (row tile i, branch b), u = 4 i + b; a core takes a contiguous range. The unit's 64 r tiles stay in L1
// for the two passes (sum of squares, then normalize).
// -DPFGH_INJ: the inject of the previous block first (tt/prefill_gr.PfInject's math, same fp32 op order):
//    r_b <- y * c[:, b] + r_b, written back in place, and the norms run on that r_b (the reader streams r_b and y,
//    compute keeps r_b in CB_R for the two passes and sends a copy to the writer). Replaces the inject program.
// -DPFGH_CH (with PFGH_K): each of the unit's K cores injects / normalizes only its column chunk; the sum of squares is
//    chained: core k continues the fp32 accumulator tile of core k - 1 over its chunk (the same adds in the same order:
//    bitwise), the last core makes 1 / rms and sends it to the others (semaphores 1: partial in, 2: 1 / rms in).
// runtime args: r0..r3, w0..w3, n16, n0..n3 addresses, u0, nu (PFGH_INJ: then y, c addresses)
#pragma once

#include <cstdint>

namespace pfgh {
constexpr uint32_t CB_R = 0, CB_W = 1, CB_F = 2, CB_N = 3, CB_N16 = 4, CB_WC = 5;
constexpr uint32_t NT = 64, TB = 4096, TB16 = 2048;
constexpr uint32_t ARG_U0 = 13, ARG_NU = 14, ARG_Y = 15, ARG_C = 16;
constexpr uint32_t CB_RI = 6, CB_Y = 7, CB_C = 8, CB_RO = 9, CB_CT = 10;  // PFGH_INJ
constexpr uint32_t CB_P = 11, CB_PO = 12, CB_FO = 13;  // PFGH_CH: partial sum of squares in / out, 1 / rms out
}  // namespace pfgh
