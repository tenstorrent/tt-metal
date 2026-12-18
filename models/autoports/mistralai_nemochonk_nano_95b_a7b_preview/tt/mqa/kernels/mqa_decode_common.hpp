// SPDX-License-Identifier: Apache-2.0
// Shared constants of the sparse-MQA decode stage (mqa_decode_role.cpp). Keep in sync with tt/mqa/decode.py.
#pragma once
#include <cstdint>

namespace mqa {

// constant tiles (bf16), multicast once per step by each user group's leader, in this order
constexpr uint32_t K_P0 = 0;     // P_m, m = 0..7: P_m[4m+h, h] = 1 (h < 4)
constexpr uint32_t K_PALL = 8;   // sum_m P_m
constexpr uint32_t K_C0 = 9;     // C_r, r = 0..3: C_r[8r+m, 4m+h] = 1
constexpr uint32_t K_SEL = 13;   // Sel[h, r'] = 1 if r' % 4 == h (h < 4)
constexpr uint32_t K_ZERO = 14;  // zeros
constexpr uint32_t K_ONES = 15;  // ones (reduce scaler)
constexpr uint32_t N_CONST = 16;

// per-step input tiles (bf16) built by NCRISC in cb_in, in this order
constexpr uint32_t I_QT = 0;     // 4 tiles: indexer q, rows 0..3 = heads, d chunk k
constexpr uint32_t I_WT = 4;     // 1 tile: row 0 cols 0..3 = indexer weights (scaled)
constexpr uint32_t I_QA = 5;     // 8 tiles: attention q (this chip's 4 heads), rows 0..3
constexpr uint32_t I_KNEW = 13;  // 4 tiles: new indexer key at row t % 32 (owner of the last key group)
constexpr uint32_t I_KEEP = 17;  // 1 tile: 1.0 on rows < t % 32 (owner)
constexpr uint32_t N_IN = 18;

constexpr uint32_t TOPK = 2048;
constexpr uint32_t NBINS = 256;

// meta words (cb_meta, NCRISC -> TRISC; copy in xchg for BRISC)
constexpr uint32_t M_NGROUPS = 0, M_DENSE = 1, M_OWNER = 2, M_T = 3, M_JLAST = 4, M_NPUSH = 5;
// meta2 words (cb_meta2, BRISC -> TRISC)
constexpr uint32_t M2_NCHUNK = 0, M2_LASTVALID = 1;

// xchg region (DM-only CB, same L1 address on every core), word offsets
constexpr uint32_t X_HIST = 0;                      // local histogram [256]
constexpr uint32_t X_INBOX = X_HIST + NBINS;        // [2 rounds][256]
constexpr uint32_t X_MERGED = X_INBOX + 2 * NBINS;  // [2 rounds][256]
constexpr uint32_t X_MS = X_MERGED + 2 * NBINS;     // merged-slice staging [256]
constexpr uint32_t X_TIES = X_MS + NBINS;           // [64][4] (16 B per core, word 0 used)
constexpr uint32_t X_MX = X_TIES + 256;             // [64][4]
constexpr uint32_t X_MYMX = X_MX + 256;             // [4] staging of my 16-B sends
constexpr uint32_t X_META = X_MYMX + 16;            // copy of meta for BRISC [16]
constexpr uint32_t X_SEND = X_META + 16;            // send staging: [8 combiner chunks][128 words]
constexpr uint32_t X_WORDS = X_SEND + 8 * 128;

}  // namespace mqa
