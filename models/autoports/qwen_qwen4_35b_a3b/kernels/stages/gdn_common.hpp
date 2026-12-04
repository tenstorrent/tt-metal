// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GDN decode stage (tt/mk/gdn_stage.py): layouts shared by the three RISCs and the host.
//
// Work item = (user b, local v-head h), one item = one 128x128 fp32 state. Per item the compute works on "compact"
// fp32 tiles whose 32 DST planes (32 lanes each) hold 128-vectors (layout of kda_rec v2, adapted):
//   key layout (q, k, g):   value r -> plane base + r / 32, lane 8 (r % 4) + (r / 4) % 8
//   u-layout   (v, z, o):   value j -> plane base + j / 32, lane 8 (2 ((j / 16) % 2) + j % 2) + (j / 2) % 8
// A DST plane pair (2p, 2p + 1) is 64 contiguous fp32 words of the tile image (face-major), so groups of 4 planes are
// 512 contiguous bytes: the conv-state record and the head constants are stored in DRAM already in this layout and
// read / written with plain DMA, only the in_proj row (q | k | v | z | a | b) is scattered by the reader.
//
// Tiles per item (DST slot when loaded):
//   VEC (slot 4, reader-built): xq 0..3 (key), xk 4..7 (key), [g 8..11 by compute], xv 12..15 (u), z 16..19 (u),
//        [beta 20, scratch 21..27 by compute], a 28 (every lane), b 29 (every lane)
//   CONV record (slots 0..1, 36 planes, 4608 B): input slot s = 0 (oldest) .. 2, group g = q 0 / k 1 / v 2, m:
//        plane 12 s + 4 g + m  (q / k key layout, v u-layout)
//   HC head constants (slots 2..3 = planes 64..127, 8192 B, per local head): norm weight 64..67 (u), -exp(A_log) 68,
//        dt_bias 69 (every lane), conv tap j (0 = oldest .. 3 = current), group g, m: plane 72 + 12 j + 4 g + m
// The new conv record = (old slots 1, 2, current input): composed by the reader in CB_RECW from L1 (CONV planes
// 12..35, then VEC planes 0..7 and 12..15), stored by block 0's writer.
#pragma once

#include <cstdint>

namespace gdn {

constexpr uint32_t NH = 8;                // v-heads per chip
constexpr uint32_t D = 128;               // head dim
constexpr uint32_t ST_TILES = 16;         // state tiles per item
constexpr uint32_t REC_BYTES = 36 * 128;  // conv record: 36 planes x 32 fp32
constexpr uint32_t TILE32 = 4096, TILE16 = 2048;
constexpr uint32_t SCR_TAB = 33 * 64 + 64;  // reader scratch: 33 input chunks (+ the row offset), then the table
constexpr uint32_t TAB_BYTES = 256 * 4;
constexpr uint32_t SCR_BYTES = SCR_TAB + TAB_BYTES;
constexpr uint32_t HC_PAGE = 2 * TILE32 + TAB_BYTES;  // head constants row: 2 tiles + the scatter table

// in_proj row columns (per chip): q 512 | k 512 | v 1024 | z 1024 | a 8 | b 8 (= 3088, 97 column tiles padded)
constexpr uint32_t COL_Q = 0, COL_K = 512, COL_V = 1024, COL_Z = 2048, COL_A = 3072, COL_B = 3080;

// VEC planes
constexpr uint32_t VQ = 0, VK = 4, VG = 8, VV = 12, VGO = 16, VBETA = 20, VA = 28, VB = 29;

// element offset (fp32 words, face-major tile) of plane p, lane t
constexpr uint32_t plane_off(uint32_t p, uint32_t t) {
    return (p >> 3) * 256u + (((p & 7u) >> 1) * 4u + (t >> 3)) * 16u + 2u * (t & 7u) + (p & 1u);
}
constexpr uint32_t key_off(uint32_t base, uint32_t r) {
    return plane_off(base + (r >> 5), 8u * (r & 3u) + ((r >> 2) & 7u));
}
constexpr uint32_t val_off(uint32_t base, uint32_t j) {
    return plane_off(base + (j >> 5), 8u * (2u * ((j >> 4) & 1u) + (j & 1u)) + ((j >> 1) & 7u));
}

}  // namespace gdn
