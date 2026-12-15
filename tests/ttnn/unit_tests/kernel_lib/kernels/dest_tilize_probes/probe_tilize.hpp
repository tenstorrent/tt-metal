// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Two candidate LLK-API functions for llk_unpack_tilize_api.h, written here in the probe kernel so the probes run
// them before anything is added to tt_metal/hw. They call the tt-llk lib (_llk_*) the
// way llk_unpack_tilize_init / llk_unpack_tilize_block do (llk_unpack_tilize_api.h:33-108), with block_ct_dim
// passed through instead of 1 (to-DEST) or full_ct_dim (SrcA), and a DEST base instead of 0.
//
// Unpack thread only. The input ring's entry layout is row-major: an entry holds whole 32-row tile-rows of
// full_ct_dim tiles, as llk_unpack_tilize_block assumes.

#pragma once

#include <cstdint>

#ifdef TRISC_UNPACK
#include "llk_unpack_tilize_api.h"

namespace probe {

// L1 index (in rows one tile wide) of tile-row `tile_row` of the entry at the read cursor.
inline uint32_t tilize_l1_base(uint32_t operand_id, uint32_t full_ct_dim, uint32_t tile_row) {
    const ckernel::TensorShape shape = get_operand_tensor_shape(operand_id);
    const LocalDFBInterface& d = get_local_dfb_interface(operand_id);
    const uint32_t rd_entry_idx = d.tc_slots[d.tc_idx].rd_entry_idx;
    const uint32_t face_row_16B = SCALE_DATUM_SIZE(unpack_src_format[operand_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const uint32_t l1_index_per_entry = d.entry_size / (face_row_16B * shape.num_faces_c_dim);
    return rd_entry_idx * l1_index_per_entry + tile_row * (full_ct_dim * shape.total_row_dim());
}

// The debug guards llk_unpack_tilize_block runs (llk_unpack_tilize_api.h:70-74). Under LLK asserts (--dev), a pop_front
// after a wait_front with no noted TDMA on the ring ebreaks (TEN-4746, llk_tdma_guard.h): the new API must keep the note.
inline void guards(uint32_t operand) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0, operand, "probe tilize operand DFB differs from the one the init programmed");
}

// --- to-DEST route (UNP_DEST) ---

inline void unpack_tilize_to_dest_init(uint32_t operand, uint32_t full_ct_dim, uint32_t block_ct_dim) {
    const uint32_t id = get_operand_id(operand);
    const ckernel::TensorShape shape = get_operand_tensor_shape(id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(id);
    _llk_unpack_tilize_to_dest_init_(ckernel::trisc::BFD_ID_UNP0, full_ct_dim, block_ct_dim, shape);
}

// One MOP run: block_ct_dim tiles of column block `block_c_index` into DEST [dst_base, dst_base + block_ct_dim) of
// the borrowed section. No loan inside: the caller brackets it with tile_regs_borrow / tile_regs_return.
inline void unpack_tilize_block_to_dest(
    uint32_t operand,
    uint32_t full_ct_dim,
    uint32_t block_ct_dim,
    uint32_t tile_row,
    uint32_t block_c_index,
    uint32_t dst_base) {
    guards(operand);
    const uint32_t id = get_operand_id(operand);
    const ckernel::TensorShape shape = get_operand_tensor_shape(id);
    _llk_unpack_tilize_to_dest_set_src_offset_(shape, tilize_l1_base(id, full_ct_dim, tile_row));
    _llk_unpack_tilize_to_dest_(block_c_index * block_ct_dim, dst_base);
}

// --- SrcA route (UNP_A) ---

inline void unpack_tilize_srca_init(uint32_t operand, uint32_t full_ct_dim, uint32_t block_ct_dim) {
    const uint32_t id = get_operand_id(operand);
    const ckernel::TensorShape shape = get_operand_tensor_shape(id);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(id);  // 32x32 only here: not strided
    _llk_unpack_tilize_init_<p_unpacr::UNP_A, DST_ACCUM_MODE>(ckernel::trisc::BFD_ID_UNP0, full_ct_dim, block_ct_dim, shape);
}

inline void unpack_tilize_block_srca(
    uint32_t operand, uint32_t full_ct_dim, uint32_t block_ct_dim, uint32_t tile_row, uint32_t block_c_index) {
    guards(operand);
    const uint32_t id = get_operand_id(operand);
    const ckernel::TensorShape shape = get_operand_tensor_shape(id);
    _llk_unpack_tilize_<p_unpacr::UNP_A>(
        tilize_l1_base(id, full_ct_dim, tile_row) + block_c_index * block_ct_dim, block_ct_dim, shape);
}

}  // namespace probe
#endif
