// SPDX-License-Identifier: Apache-2.0
// Shared constants of the sparse-MQA decode stage (mqa_decode_role.cpp). Keep in sync with tt/mqa/decode.py.
#pragma once
#include <cstdint>

namespace mqa {

// constant tiles (bf16), multicast once per step by each user group's leader, in this order
constexpr uint32_t K_P0 = 0;      // P_m, m = 0..7: P_m[4m+h, h] = 1 (h < 4)
constexpr uint32_t K_PALL = 8;    // sum_m P_m
constexpr uint32_t K_C0 = 9;      // C_r, r = 0..3: C_r[8r+m, 4m+h] = 1
constexpr uint32_t K_SEL4 = 13;   // Sel4[h, r'] = 1 if r' % 4 == h (h < 4): sums the chips' rows 4c+h
constexpr uint32_t K_ZERO = 14;   // zeros
constexpr uint32_t K_ONES = 15;   // ones (reduce scaler)
constexpr uint32_t K_SEL16 = 16;  // Sel16[h, r'] = 1 if r' % 16 == h (h < 16): sums the cores' rows 16g+h
constexpr uint32_t N_CONST = 17;

// per-step input tiles (bf16) built by NCRISC in cb_in, in this order
constexpr uint32_t I_QT = 0;     // 4 tiles: indexer q, rows 0..3 = heads, d chunk k
constexpr uint32_t I_WT = 4;     // 1 tile: row 0 cols 0..3 = indexer weights (scaled)
constexpr uint32_t I_KNEW = 5;   // 4 tiles: new indexer key at row t % 32 (owner of the last key group)
constexpr uint32_t I_KEEP = 9;   // 1 tile: 1.0 on rows < t % 32 (owner)
constexpr uint32_t N_IN = 10;
constexpr uint32_t N_QA = 8;     // cb_qa: attention q of all 16 heads (rows 0..15), scaled by 1/16

constexpr uint32_t TOPK = 2048;
constexpr uint32_t NBINS = 256;
constexpr uint32_t NH = 16;      // attention heads (all, on every chip)

// meta words (cb_meta, NCRISC -> TRISC; copy in xchg for BRISC)
constexpr uint32_t M_NGROUPS = 0, M_DENSE = 1, M_OWNER = 2, M_T = 3, M_JLAST = 4, M_NPUSH = 5, M_LIM = 6;
// meta2 words (cb_meta2, BRISC -> TRISC)
constexpr uint32_t M2_NCHUNK = 0, M2_LASTVALID = 1;

// xchg region (DM-only, same L1 address on every core), word offsets
constexpr uint32_t X_HIST = 0;                          // local histogram [256]
constexpr uint32_t X_INBOX = X_HIST + NBINS;            // [2 rounds][256]: slice owner's inbox [core][slice bin]
constexpr uint32_t HWORDS = NBINS + 64;                 // chip histogram packet: 256 bins | slice totals [G]
constexpr uint32_t X_MERGED = X_INBOX + 2 * NBINS;      // leader: [2 rounds][HWORDS] chip histogram (merged slices)
constexpr uint32_t X_MS = X_MERGED + 2 * HWORDS;        // merged-slice staging [256]
constexpr uint32_t X_STOT = X_MS + NBINS + 4;           // leader: slice totals [64][4] (16 B per slice owner)
constexpr uint32_t X_RES1 = X_STOT + 256;              // leader result round 1 [16]: b1, above
constexpr uint32_t X_RES2 = X_RES1 + 16;                // leader result round 2 [16]: b2, above, ties, chip quota
constexpr uint32_t X_QUOTA = X_RES2 + 16;               // tie quotas of the cores [64] (from the slice owner)
constexpr uint32_t X_MAXR = X_QUOTA + 64;               // combiner: chip max per head [16] (fp32 bits)
constexpr uint32_t X_MYMX = X_MAXR + NH;                // staging of my sends [16]
constexpr uint32_t X_META = X_MYMX + NH;                // copy of meta for BRISC [16]
constexpr uint32_t X_ML = X_META + 16;                  // leader: M, l staging [16 heads][4 words]
constexpr uint32_t X_STG = X_ML + 64;                   // staging [256]
constexpr uint32_t X_SEND = X_STG + 256;                // partial staging: [8 d tiles][16 rows x 32 words]
constexpr uint32_t X_MX = X_SEND + 8 * 512;             // combiner: row maxima of the cores [64][16] (fp32 bits)
constexpr uint32_t X_WORDS = X_MX + 64 * NH;

// leader landing of the chips' partials (cb_land): rows r = 4c + h (chip c, head h of this chip), LROW bytes each:
// 256 bf16 of o_c (normalized partial), then fp32 M_c (chip max), fp32 l_c (chip sum), zero padding to 288 cols
constexpr uint32_t LROW = 576;
constexpr uint32_t LPAGES = 9;  // tilize width (tiles)
constexpr uint32_t M_EMPTY = 0xFF7FFFFFu;      // -3.4e38 (fp32 bits): row max of a core with no keys
constexpr uint16_t L_EMPTY = 0x0DA2;              // bf16 1e-30: l of a core with no keys (keeps 1/l finite)

}  // namespace mqa
