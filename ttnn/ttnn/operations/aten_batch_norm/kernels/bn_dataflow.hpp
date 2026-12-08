// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — dataflow block operations shared by the eval (eval_outer_stream) and training
// (train_outer_resident / train_outer_stream) readers and writers. Dataflow kernels only.
//   issue_param_row_reads  — row 0 of parameter pages into the 64-B slot layout (load_param_rows)
//   copy_face_row / zero_row0_lanes_from — save-tile assembly (store_save_tiles)
//   issue_param_vec_reads / stage_param_vecs — BatchNorm1d layouts: row 0 of each parameter page of a block window
//                            into its own staging tile, as the block's row vector (last) or column vector
//                            (second_last, row0_to_col0) — the operand layout the compute broadcasts

#pragma once

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "channel_window.hpp"

namespace bn {

constexpr uint32_t SAVE_ELEM_BYTES = 4;  // saves are float32
constexpr uint32_t SAVE_FACE_BYTES = FACE_ELEMS * SAVE_ELEM_BYTES;

// Row 0 of pages [pt_lo, pt_lo + pt_count) of one parameter into its staging area: face-0 row 0 ->
// slot 2j, face-1 row 0 -> slot 2j+1 (slot_bytes apart, so every landing offset is 64-B aligned).
template <typename Accessor>
FORCE_INLINE void issue_param_row_reads(
    const Accessor& acc,
    uint32_t stage_l1,
    uint32_t pt_lo,
    uint32_t pt_count,
    uint32_t slot_bytes,
    uint32_t row_bytes,
    uint32_t face_bytes) {
    for (uint32_t j = 0; j < pt_count; ++j) {
        const uint64_t page = acc.get_noc_addr(pt_lo + j);
        noc_async_read(page, stage_l1 + (2 * j) * slot_bytes, row_bytes);
        noc_async_read(page + face_bytes, stage_l1 + (2 * j + 1) * slot_bytes, row_bytes);
    }
}

// last / second_last: row 0 of pages [pt_lo, pt_lo + pt_count) of one parameter, one staging tile per page (=
// per 32-channel block): face-0 row 0 -> tile j face 0 row 0, face-1 row 0 -> tile j face 1 row 0. Landing offsets
// j * page_bytes and j * page_bytes + face_bytes: the DRAM offsets 0 and face_bytes modulo 64, as Blackhole needs.
template <typename Accessor>
FORCE_INLINE void issue_param_vec_reads(
    const Accessor& acc,
    uint32_t stage_l1,
    uint32_t pt_lo,
    uint32_t pt_count,
    uint32_t page_bytes,
    uint32_t row_bytes,
    uint32_t face_bytes) {
    for (uint32_t j = 0; j < pt_count; ++j) {
        const uint64_t page = acc.get_noc_addr(pt_lo + j);
        const uint32_t tile_l1 = stage_l1 + j * page_bytes;
        noc_async_read(page, tile_l1, row_bytes);
        noc_async_read(page + face_bytes, tile_l1 + face_bytes, row_bytes);
    }
}

// second_last: a staged row vector (channel k at row 0, column k) becomes the column vector the compute
// broadcasts across the columns (channel k at row k, column 0), in place: 31 element moves, never a whole tile.
// Lanes 16..31 move first (face 1 row 0 -> face 2 column 0), then lanes 1..15 (face 0 row 0 -> face 0 column 0:
// destination k * 16 > 15, so no source is overwritten before it is read).
template <uint32_t elem_bytes>
FORCE_INLINE void row0_to_col0(uint32_t tile_l1) {
    using Elem = std::conditional_t<elem_bytes == 4, uint32_t, uint16_t>;
    volatile tt_l1_ptr Elem* face0 = reinterpret_cast<volatile tt_l1_ptr Elem*>(tile_l1);
    volatile tt_l1_ptr Elem* face1 = face0 + FACE_ELEMS;
    volatile tt_l1_ptr Elem* face2 = face0 + 2 * FACE_ELEMS;
    for (uint32_t k = 0; k < FACE_DIM; ++k) {
        face2[k * FACE_DIM] = face1[k];
    }
    for (uint32_t k = 1; k < FACE_DIM; ++k) {
        face0[k * FACE_DIM] = face0[k];
    }
}

// The given parameters' block vectors of a window, one staging tile per block (last: row vectors; second_last:
// column vectors). The column rewrite needs the rows landed, so second_last takes the read barrier itself; last
// leaves it to the caller (shared with x reads).
template <uint32_t layout, uint32_t elem_bytes, typename Accessor>
FORCE_INLINE void stage_param_vecs(
    const Accessor& acc,
    uint32_t stage_l1,
    uint32_t pt_lo,
    uint32_t pt_count,
    uint32_t page_bytes,
    uint32_t row_bytes,
    uint32_t face_bytes) {
    issue_param_vec_reads(acc, stage_l1, pt_lo, pt_count, page_bytes, row_bytes, face_bytes);
    if constexpr (layout == LAYOUT_SECOND_LAST) {
        noc_async_read_barrier();
        for (uint32_t j = 0; j < pt_count; ++j) {
            row0_to_col0<elem_bytes>(stage_l1 + j * page_bytes);
        }
    }
}

FORCE_INLINE void copy_face_row(uint32_t dst_l1, uint32_t src_l1) {
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_l1);
    for (uint32_t k = 0; k < FACE_DIM; ++k) {
        dst[k] = src[k];
    }
}

// Zero lanes [first_lane, 32) of row 0 (face 0 lanes 0..15, face 1 lanes 16..31) of an fp32 tile.
FORCE_INLINE void zero_row0_lanes_from(uint32_t tile_l1, uint32_t first_lane) {
    volatile tt_l1_ptr uint32_t* face0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
    volatile tt_l1_ptr uint32_t* face1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1 + SAVE_FACE_BYTES);
    for (uint32_t lane = first_lane; lane < TILE_DIM; ++lane) {
        if (lane < FACE_DIM) {
            face0[lane] = 0;
        } else {
            face1[lane - FACE_DIM] = 0;
        }
    }
}

}  // namespace bn
