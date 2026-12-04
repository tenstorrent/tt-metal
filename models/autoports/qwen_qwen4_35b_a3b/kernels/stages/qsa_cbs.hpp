// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage circular-buffer indices: emitted as defines QSA_CB_<NAME> by tt/mk/qsa_stage.py (the builder assigns them;
// aliased CBs share one L1 region by phase lifetime: prologue / score / attention).
#pragma once

#include <cstdint>

namespace qsa {
constexpr uint32_t CB_CMD = QSA_CB_CMD;  // TRISC commands
// prologue (owner core u of user u)
constexpr uint32_t CB_XQK = QSA_CB_XQK;    // 8 fp32: rows 0-3 q heads, row 4 k
constexpr uint32_t CB_XG = QSA_CB_XG;      // 8 fp32: rows 0-3 gates
constexpr uint32_t CB_XV = QSA_CB_XV;      // 8 fp32: row 0 v
constexpr uint32_t CB_XIX = QSA_CB_XIX;    // 4 fp32: rows 0-3 indexer q heads
constexpr uint32_t CB_XCM = QSA_CB_XCM;    // 4 fp32: rows 0-3 the raw indexer keys of the completing group
constexpr uint32_t CB_ROPE = QSA_CB_ROPE;  // 4 fp32: cos, sin at pos (rows 0-4); cos, sin at pos - 3 (row 0)
constexpr uint32_t CB_WQK = QSA_CB_WQK;    // 8 fp32
constexpr uint32_t CB_WIX = QSA_CB_WIX;    // 4 fp32
constexpr uint32_t CB_WKC = QSA_CB_WKC;    // 4 fp32
constexpr uint32_t CB_M4 = QSA_CB_M4;      // 1 fp32 row mask (rows 0-3)
constexpr uint32_t CB_TMP = QSA_CB_TMP;    // 8 fp32 (TRISC internal)
constexpr uint32_t CB_TMP2 = QSA_CB_TMP2;  // 2 fp32 (TRISC internal; unpack-to-dest)
constexpr uint32_t CB_Q32 = QSA_CB_Q32;  // 8 fp32: q (normed, roped, / 16) rows 0-3 [persists: read by attention cores]
constexpr uint32_t CB_QK16 = QSA_CB_QK16;  // 8 bf16: row 4 = k for the cache
constexpr uint32_t CB_V16 = QSA_CB_V16;    // 8 bf16: row 0 = v for the cache
constexpr uint32_t CB_QI = QSA_CB_QI;      // 4 fp32: indexer q rows 0-3 [persists: read by score cores]
constexpr uint32_t CB_G = QSA_CB_G;        // 8 fp32: sigmoid(gate) rows 0-3 [persists until the combine]
constexpr uint32_t CB_KC16 = QSA_CB_KC16;  // 4 bf16: row 0 = the completed group's compressed key
// score
constexpr uint32_t CB_QIS = QSA_CB_QIS;  // 4 fp32: the segment's user's indexer q
constexpr uint32_t CB_KC = QSA_CB_KC;    // bf16 compressed-key tiles (ring)
constexpr uint32_t CB_SR = QSA_CB_SR;    // fp32 relu(S) (TRISC internal; unpack-to-dest)
constexpr uint32_t CB_SC = QSA_CB_SC;    // fp32 score rows (row 0) -> NCRISC
// attention
constexpr uint32_t CB_QA = QSA_CB_QA;      // 8 fp32: the partial's user's q
constexpr uint32_t CB_KVRM = QSA_CB_KVRM;  // bf16 row-major chunk (32 rows x 512), 16 pages of 2 KiB per chunk
constexpr uint32_t CB_KV = QSA_CB_KV;      // bf16 tilized chunks (16 tiles: K 0-7, V 8-15); score scratch arrays
constexpr uint32_t CB_MASK = QSA_CB_MASK;  // fp32 additive column mask (unpack-to-dest)
constexpr uint32_t CB_S = QSA_CB_S;        // fp32 S tiles (unpack-to-dest)
constexpr uint32_t CB_MX = QSA_CB_MX;      // fp32 row max (unpack-to-dest) -> NCRISC
constexpr uint32_t CB_P = QSA_CB_P;        // fp32 exp(S - m) (matmul operand)
constexpr uint32_t CB_E = QSA_CB_E;        // fp32 exp(S - m) (unpack-to-dest, for l)
constexpr uint32_t CB_L = QSA_CB_L;        // fp32 row sum -> NCRISC
constexpr uint32_t CB_O = QSA_CB_O;        // 8 fp32 partial O -> NCRISC
// owner combine
constexpr uint32_t CB_MST = QSA_CB_MST;    // fp32 stacked m (row 0, column 4 p + h) (unpack-to-dest)
constexpr uint32_t CB_LST = QSA_CB_LST;    // fp32 stacked l (row 4 p + h, column 0) (matmul operand)
constexpr uint32_t CB_OST = QSA_CB_OST;    // fp32 stacked O (rows 4 p + h) (matmul operand)
constexpr uint32_t CB_MB = QSA_CB_MB;      // fp32 per-head max broadcast (row 0) (unpack-to-dest)
constexpr uint32_t CB_W01 = QSA_CB_W01;    // fp32 head-sum pattern
constexpr uint32_t CB_EW = QSA_CB_EW;      // fp32 E rows
constexpr uint32_t CB_WS = QSA_CB_WS;      // fp32 weighted head-sum matrices (matmul operand)
constexpr uint32_t CB_LINV = QSA_CB_LINV;  // fp32 1 / l (unpack-to-dest)
constexpr uint32_t CB_OUT = QSA_CB_OUT;    // 8 bf16 output rows 0-3
// data-movement scratch
constexpr uint32_t CB_ZERO = QSA_CB_ZERO;    // one zero tile
constexpr uint32_t CB_SCR = QSA_CB_SCR;      // scratch (qsa_dm.hpp SCR_*)
constexpr uint32_t KC_PAGES = QSA_KC_PAGES;  // CB_KC capacity (tiles)
}  // namespace qsa
