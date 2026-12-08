// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm dataflow helpers shared by the reader (B windows; A windows when every core reads its own A) and the
// writer (A K-panel injection for the A multicast, Refinement 3): the face-granular K-pad zero-fill plan
// (op_design.md → Dataflow Strategy (R3)) and the A window load.
//
// The fill is face-granular (a tile is 4 row-major 16x16 faces, f0 f1 / f2 f3; KPadTilePlan, built once per
// kernel): the padded tile's bytes that hold valid K are read from DRAM, the bytes that hold only K padding are
// zeroed by a NoC loopback read from the zero page (Noc::async_write_zeros) instead of being read — disjoint
// L1 ranges, all on the read counter, so the window's ONE read barrier covers both (no extra barrier, no extra
// CB handshake, fewer DRAM bytes). K along tile rows (B, stored A^T) splits into contiguous byte runs, so it is
// NoC-only. K along tile columns (A, stored B^T) leaves, when K % 16 != 0, the partial columns of one face pair,
// which the RISC stores to zero after the barrier (<= 8 words per face row).
//
// transpose_a (Refinement 4): the A window load reads the STORED (k, m) tile into the logical slot (m, k) (a_row_page)
// and zeroes its K padding along the stored rows; the compute kernel transposes (bf16) or reads it transposed (fp32).

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "aten_mm_split_k.hpp"

namespace aten_mm {

// ---- K-padded tile plan ----
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACES_PER_TILE = 4;
constexpr uint32_t TILE_DATUMS = FACES_PER_TILE * FACE_DIM * FACE_DIM;

// Byte layout of the K-padded tile (K tile Kt-1). Offsets are relative to the tile; a zero length is unused.
struct KPadTilePlan {
    uint32_t read_off[2];
    uint32_t read_len[2];  // DRAM -> L1: bytes holding valid K
    uint32_t zero_off[2];
    uint32_t zero_len[2];   // NoC zero: bytes holding only K padding
    uint32_t cpu_face_off;  // partial-column face pair (cpu_face_off, cpu_face_off + 2 faces), or ...
    uint32_t cpu_col_byte;  // ... 0: no RISC stores. Else zero bytes [cpu_col_byte, face_row_bytes) of each face row
    uint32_t face_row_bytes;
};

// k_valid in [1, 31]: valid K positions of the tile. k_along_rows: K runs down the tile's rows (B as stored
// without transpose_b) rather than across its columns (A, B stored transposed).
FORCE_INLINE KPadTilePlan make_k_pad_plan(uint32_t tile_bytes, uint32_t k_valid, bool k_along_rows) {
    const uint32_t face_row_bytes = tile_bytes / (FACES_PER_TILE * FACE_DIM);
    const uint32_t face_bytes = FACE_DIM * face_row_bytes;
    KPadTilePlan p{};
    p.face_row_bytes = face_row_bytes;
    if (k_along_rows) {
        // Valid K = rows [0, k_valid): one contiguous run per face column (f0|f1 above row 16, f2|f3 below).
        const uint32_t top = k_valid <= FACE_DIM;
        const uint32_t r = top ? k_valid : k_valid - FACE_DIM;  // valid rows of the partial face pair
        const uint32_t pair_off = top ? 0 : 2 * face_bytes;     // partial face pair: (f0, f1) or (f2, f3)
        p.read_off[0] = 0;
        p.read_len[0] = pair_off + r * face_row_bytes;  // [all valid faces above] + valid rows of left face
        p.read_off[1] = pair_off + face_bytes;
        p.read_len[1] = r * face_row_bytes;  // valid rows of right face
        p.zero_off[0] = p.read_len[0];
        p.zero_len[0] = face_bytes - r * face_row_bytes;  // left face tail
        p.zero_off[1] = p.read_off[1] + p.read_len[1];
        p.zero_len[1] = tile_bytes - p.zero_off[1];  // right face tail + any face pair below
    } else {
        // Valid K = columns [0, k_valid) of every row: left faces (f0, f2) and right faces (f1, f3).
        if (k_valid <= FACE_DIM) {
            p.read_off[0] = 0;
            p.read_len[0] = face_bytes;  // f0
            p.read_off[1] = 2 * face_bytes;
            p.read_len[1] = face_bytes;  // f2
            p.zero_off[0] = face_bytes;
            p.zero_len[0] = face_bytes;  // f1
            p.zero_off[1] = 3 * face_bytes;
            p.zero_len[1] = face_bytes;  // f3
            p.cpu_face_off = 0;
            p.cpu_col_byte = (k_valid % FACE_DIM) * (face_row_bytes / FACE_DIM);  // 0 when k_valid == 16
        } else {
            p.read_off[0] = 0;
            p.read_len[0] = tile_bytes;  // every face holds valid K
            p.cpu_face_off = face_bytes;
            p.cpu_col_byte = (k_valid - FACE_DIM) * (face_row_bytes / FACE_DIM);
        }
    }
    return p;
}

// Issue the K-padded tile's DRAM reads and NoC zeros (completed by the window's read barrier).
template <typename Accessor>
FORCE_INLINE void read_k_padded_tile(
    const Accessor& acc,
    uint32_t page,
    uint32_t tile_l1,
    const KPadTilePlan& p,
    const Noc& noc,
    const CircularBuffer& cb) {
    // async_write_zeros addresses L1 relative to the CB's write pointer (the window base, or the A panel base).
    const uint32_t cb_write_base = cb.get_write_ptr();
    for (uint32_t s = 0; s < 2; ++s) {
        if (p.read_len[s] != 0) {
            noc_async_read(acc.get_noc_addr(page, p.read_off[s]), tile_l1 + p.read_off[s], p.read_len[s]);
        }
    }
    for (uint32_t s = 0; s < 2; ++s) {
        if (p.zero_len[s] != 0) {
            noc.async_write_zeros(cb, p.zero_len[s], {.offset_bytes = tile_l1 + p.zero_off[s] - cb_write_base});
        }
    }
}

// After the barrier: zero the partial K columns of the plan's face pair (no-op for K along rows / K % 16 == 0).
FORCE_INLINE void zero_k_pad_partial_cols(uint32_t tile_l1, const KPadTilePlan& p) {
    const uint32_t face_bytes = FACE_DIM * p.face_row_bytes;
    const bool half_word = (p.cpu_col_byte & 0x3) != 0;  // odd bfloat16 column: clear the upper half of its word
    const uint32_t first_word_byte = (p.cpu_col_byte + 0x3) & ~0x3u;
    const uint32_t words = (p.face_row_bytes - first_word_byte) >> 2;
    for (uint32_t pair = 0; pair < 2; ++pair) {
        uint32_t row_l1 = tile_l1 + p.cpu_face_off + pair * 2 * face_bytes;
        for (uint32_t r = 0; r < FACE_DIM; ++r, row_l1 += p.face_row_bytes) {
            if (half_word) {
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_l1 + p.cpu_col_byte) = 0;
            }
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1 + first_word_byte);
            for (uint32_t i = 0; i < words; ++i) {
                w[i] = 0;
            }
        }
    }
}

// ---- Window loads ----

// A plan of a stored-transposed A (transpose_a, Refinement 4): the stored tile (k, m) holds K down its rows.
FORCE_INLINE KPadTilePlan make_a_k_pad_plan(uint32_t tile_bytes, uint32_t k_valid, bool transpose_a) {
    return make_k_pad_plan(tile_bytes, k_valid, /*k_along_rows=*/transpose_a);
}

// Stored page of the logical A tile (m_global, k) of a batch group. A is stored (..., M, K) per image, or
// (..., K, M) with transpose_a: tile (img, k, m) at img * Mt * Kt + k * Mt + m, where (img, m) splits m_global per
// image (the batch is folded into M while B is shared; one image per group otherwise). Returns the page of k = k0
// and, in `k_stride`, the page step between consecutive K tiles of the row.
template <uint32_t tensor_k_tiles, bool transpose_a, uint32_t m_tiles_per_image>
FORCE_INLINE uint32_t a_row_page(uint32_t a_group_base_page, uint32_t m_global, uint32_t k0, uint32_t& k_stride) {
    if constexpr (transpose_a) {
        const uint32_t img = m_global / m_tiles_per_image;
        const uint32_t m = m_global - img * m_tiles_per_image;
        k_stride = m_tiles_per_image;
        return a_group_base_page + img * m_tiles_per_image * tensor_k_tiles + k0 * m_tiles_per_image + m;
    } else {
        k_stride = 1;
        return a_group_base_page + m_global * tensor_k_tiles + k0;
    }
}

// A window: rows [m0, m0 + valid_rows) of the block, K tiles [k0, k0 + k_width), landed as STORED tiles at the
// logical slot r * k_chunk_tiles + k (with transpose_a the compute kernel transposes each tile in its own L1). With
// has_k_pad the window's last K tile is K tile Kt-1 and is loaded through the K-pad plan.
template <
    uint32_t tensor_k_tiles,
    uint32_t k_chunk_tiles,
    bool transpose_a,
    uint32_t m_tiles_per_image,
    typename Accessor>
FORCE_INLINE void load_a_window(
    const Accessor& a_acc,
    uint32_t l1_base,
    uint32_t tile_bytes,
    uint32_t a_group_base_page,
    uint32_t m0,
    uint32_t valid_rows,
    uint32_t k0,
    uint32_t k_width,
    bool has_k_pad,
    const KPadTilePlan& k_pad_plan,
    const Noc& noc,
    const CircularBuffer& cb) {
    const uint32_t full_k = k_width - (has_k_pad ? 1 : 0);
    for (uint32_t r = 0; r < valid_rows; ++r) {
        uint32_t k_stride;
        const uint32_t row_page =
            a_row_page<tensor_k_tiles, transpose_a, m_tiles_per_image>(a_group_base_page, m0 + r, k0, k_stride);
        const uint32_t row_l1 = l1_base + r * k_chunk_tiles * tile_bytes;
        for (uint32_t k = 0; k < full_k; ++k) {
            noc_async_read_page(row_page + k * k_stride, a_acc, row_l1 + k * tile_bytes);
        }
        if (has_k_pad) {
            read_k_padded_tile(a_acc, row_page + full_k * k_stride, row_l1 + full_k * tile_bytes, k_pad_plan, noc, cb);
        }
    }
}

// A K-panel / window helper: zero the partial K columns of the valid rows of K tile Kt-1 in an A window laid out
// at the nominal stride (slot r * k_chunk_tiles + k); `last_k` is the window's column of K tile Kt-1.
template <uint32_t k_chunk_tiles>
FORCE_INLINE void zero_a_k_pad_partial_cols(
    uint32_t window_l1, uint32_t tile_bytes, uint32_t valid_rows, uint32_t last_k, const KPadTilePlan& p) {
    if (p.cpu_col_byte == 0) {
        return;
    }
    for (uint32_t r = 0; r < valid_rows; ++r) {
        zero_k_pad_partial_cols(window_l1 + (r * k_chunk_tiles + last_k) * tile_bytes, p);
    }
}

}  // namespace aten_mm
