// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d strided_h: the horizontal pass's unpack and pack issued as plain instructions beside the vertical pass's
// MOPs, and the -inf fill of the guard slot, so the loop that alternates a V row and an output row re-initializes
// nothing.
//
// Raw LLK instead of copy_init / _llk_unpack_tilize_init_ / pack_untilize_dest_init at every switch: every LLK init
// programs MOP bank 0 (ckernel_template::program_bank0_sw_cntl) after waiting in mop_sync() for every MOP of its thread
// to finish, so each of the 14 switches a NEO makes drained its unpacker and its packer, and rewrote stride registers
// that never change. Here bank 0 keeps the vertical pass's programs for the whole
// loop (the unary operand unpack of cb_input_tiles, the pack untilize to cb_vrows), and the horizontal pass issues the
// instructions its MOP would expand to, one tile each: UNPACR_NOP (the opposite unpacker's dvalid, 32-bit DEST) +
// UNPACR_TILIZE with the counter reset (_llk_unpack_tilize_mop_config_ with one tile: its last-outer-loop instruction
// replaces the tile's), and cbw PACR_UNTILIZE, the last with the counter reset (_llk_pack_untilize_mop_config_). The
// unpacker's two rings keep a buffer descriptor each (BFD_ID_UNP0, BFD_ID_UNP1); the packer has one (BFD_ID_PACK0),
// re-programmed with the frames or the output at each pass switch, nothing else. The math datacopy (A2D, the same
// format for both rings) and the SFPU addressing are programmed once. A second MOP bank (software-control mode, the MOP
// instruction's `done` bit) would hold both programs, but ttsim stops on it (UnimplementedFunctionality:
// tensix_mop_cfg_wr32 bank1). The library has no unpack or pack call on a named descriptor. Faster on ResNet-50's stem
// pool (batch 16) than an init at every switch.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"

#ifdef TRISC_UNPACK
// The register half of _llk_unpack_tilize_init_<UNP_A>(bfd, full_ct_dim, 1, shape) for 32x32 tiles (no MOP).
inline void vsh_unpack_tilize_regs(const std::uint32_t full_ct_dim, const ckernel::TensorShape& shape) {
    LLK_ASSERT(!_llk_unpack_tilize_is_strided_(shape), "vsh: 32x32 tiles only");
    ckernel::unpack::unpack_tilize_cfg_u unpk_cfg = {};
    unpk_cfg.f.src_z_stride = shape.num_faces_c_dim;
    unpk_cfg.f.dst_z_stride = 1;
    unpk_cfg.f.stride_val_source = 0;
    unpk_cfg.f.stride_offset_0 = full_ct_dim * shape.num_faces_c_dim;
    cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
    cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    cfg[THCON_UNPACKER0_REG1_UNPACK_TILIZE_SRC_Z_STRIDE_ADDR32] = unpk_cfg.val[0];
    cfg[THCON_UNPACKER0_REG2_UNPACK_STRIDE_OFFSET_0_ADDR32] = unpk_cfg.val[2];
}

// _llk_unpack_tilize_<UNP_A>(l1_tile_idx, 1, shape) on descriptor bfd, 32x32 tiles, without the MOP.
template <bool EN_32BIT_DEST>
inline void vsh_unpack_tilize(const std::uint32_t bfd, const std::uint32_t l1_tile_idx, const ckernel::TensorShape& shape) {
    _llk_unpack_tilize_set_src_offset_<p_unpacr::UNP_A>(shape, l1_tile_idx);
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_unpacr::UNP_A, 0);
    if constexpr (EN_32BIT_DEST) {
        TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Dvalid*/, 0, 0, 0, 0);
    }
    TT_UNPACR_TILIZE(0, 1 /*Cntr_Reset_Mask*/, 0, 0, p_unpacr::UNP_A, bfd, 1 /*SetDatValid*/);
}
#endif

#ifdef TRISC_PACK
// llk_pack_untilize<block_ct_dim, full_ct_dim>(1, output, block_c_index, dest_idx) for 32x32 tiles. MOP = true runs
// the MOP in bank 0 (programmed by _llk_pack_untilize_init_ on this ring's descriptor); MOP = false issues its
// instructions on descriptor bfd.
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim, bool MOP>
inline void vsh_pack_untilize(
    const std::uint32_t bfd, const std::uint32_t output_id, const std::uint32_t block_c_index, const std::uint32_t dest_idx) {
    LLK_TDMA_GUARD_NOTE_TDMA(output_id);  // TEN-4746: real pack (PACR) disarms this dfb
    const ckernel::TensorShape shape = get_output_tensor_shape(output_id);
    const LocalDFBInterface& d = get_local_dfb_interface(output_id);
    const std::uint32_t face_row_16B = SCALE_DATUM_SIZE(pack_dst_format[output_id], ckernel::trisc::FACE_C_DIM) >> 4;
    const std::uint32_t per_entry = d.entry_size / (face_row_16B * shape.num_faces_c_dim);
    const std::uint32_t l1_tile_idx = d.tc_slots[d.tc_idx].wr_entry_idx * per_entry + block_c_index * block_ct_dim;
    const std::uint32_t dest_bank1_offset_idx = (dest_register_offset == ckernel::trisc::DEST_REGISTER_HALF_SIZE)
                                                    ? ckernel::DEST_NUM_TILES_FP16_HALF
                                                    : ckernel::DEST_NUM_TILES_FP16_HALF >> 1;
    const std::uint32_t dest_reg_offset_idx = (dest_register_offset == 0) ? 0 : dest_bank1_offset_idx;
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, dest_reg_offset_idx + dest_idx);
    _llk_pack_untilize_set_dst_offset_(shape, l1_tile_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, 0);
    if constexpr (MOP) {
        ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
    } else {
#pragma GCC unroll 4
        for (std::uint32_t t = 0; t + 1 < block_ct_dim; ++t) {
            TT_PACR_UNTILIZE(0, 0, 1 /*inc Dst (L1) ctr*/, 1 /*inc Src ctr*/, 0, bfd, 0);
        }
        TT_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, bfd, 0);
    }
}

#ifdef VINPLACE
// vsh_pack_untilize<.., MOP = true> on a frame that is not a ring entry (the in-place feed's frames are a
// scratchpad's): the MOP of bank 0 was programmed by _llk_pack_untilize_init_ on the frames' descriptor; frame_row0 is
// the frame's first row (rows one tile wide, the descriptor's unit) from the NEO's frame region.
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim>
inline void vsh_pack_untilize_frame(
    const ckernel::TensorShape& shape, const std::uint32_t frame_row0, const std::uint32_t block_c_index,
    const std::uint32_t dest_idx) {
    const std::uint32_t l1_tile_idx = frame_row0 + block_c_index * block_ct_dim;
    const std::uint32_t dest_bank1_offset_idx = (dest_register_offset == ckernel::trisc::DEST_REGISTER_HALF_SIZE)
                                                    ? ckernel::DEST_NUM_TILES_FP16_HALF
                                                    : ckernel::DEST_NUM_TILES_FP16_HALF >> 1;
    const std::uint32_t dest_reg_offset_idx = (dest_register_offset == 0) ? 0 : dest_bank1_offset_idx;
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, dest_reg_offset_idx + dest_idx);
    _llk_pack_untilize_set_dst_offset_(shape, l1_tile_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, 0);
    ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
}
#endif

#ifdef PACK_IN_PLACE
// pack_in_place: vsh_pack_untilize's instructions on descriptor bfd at L1 index l1_tile_idx (tile widths from
// the descriptor's base) instead of a ring entry: the packer writes the output row's sticks straight into the result
// shard. The untilize stride registers are the ones _llk_pack_untilize_init_ set for the frames (full_ct_dim ct).
template <std::uint32_t block_ct_dim>
inline void pip_pack_untilize(
    const std::uint32_t bfd, const ckernel::TensorShape& shape, const std::uint32_t l1_tile_idx,
    const std::uint32_t dest_idx) {
    const std::uint32_t dest_bank1_offset_idx = (dest_register_offset == ckernel::trisc::DEST_REGISTER_HALF_SIZE)
                                                    ? ckernel::DEST_NUM_TILES_FP16_HALF
                                                    : ckernel::DEST_NUM_TILES_FP16_HALF >> 1;
    const std::uint32_t dest_reg_offset_idx = (dest_register_offset == 0) ? 0 : dest_bank1_offset_idx;
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, dest_reg_offset_idx + dest_idx);
    _llk_pack_untilize_set_dst_offset_(shape, l1_tile_idx);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, 0);
#pragma GCC unroll 4
    for (std::uint32_t t = 0; t + 1 < block_ct_dim; ++t) {
        TT_PACR_UNTILIZE(0, 0, 1 /*inc Dst (L1) ctr*/, 1 /*inc Src ctr*/, 0, bfd, 0);
    }
    TT_PACR_UNTILIZE(0, 3 /*Cntr_Reset_Mask*/, 0, 0, 0, bfd, 0);
}
#endif
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// DEST tile `out` = -inf (0xFF800000) with the fold's own addressing (ADDR_MOD_6, dest.incr = 2, binary_max_tile_init),
// so no fill_tile_init and no binary_max_tile_init after it.
inline void vsh_fill_neg_inf_tile_(const std::uint32_t out) {
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
    _llk_math_eltwise_sfpu_start_<trisc::DstTileShape::Tile32x32>(0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0xFF80);
#pragma GCC unroll 0
    for (std::uint32_t face = 0; face < 4; ++face) {
#pragma GCC unroll 8
        for (std::uint32_t d = 0; d < SFPU_ITERATIONS; ++d) {
            TT_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0, out * tile_stride);
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace ckernel::sfpu

// The operand copy of strided_h a MOVA2D, set once after the datacopy init. Raw LLK
// in place of the library's datacopy: with a 32-bit DEST, llk_math_eltwise_unary_datacopy_init builds an ELWADD of SrcA
// and SrcB, and the unpack MOP clears SrcB with an UNPACR_NOP on every tile (llk_unpack_unary_operand.h), a clear that
// waits for the bank the FPU reads; so each copy held both source registers and an extra unpacker operation, and the
// unpacker could hardly run ahead of the math. No init selects the MOVA2D form for a bfloat16 source in a 32-bit DEST.
// This is that form (the 16-bit DEST's MOP: MOVA2D x 8 + CLEARDVALID of SrcA), with addressing that steps the source
// and DEST counters 8 rows a MOV and clears the source counter on a tile's last MOV. Exact: a MOV writes the bfloat16
// datum, and every word strided_h writes to DEST is a bfloat16 value held as fp32 with a zero low half (an operand, a
// maximum of operands, -inf), on a DEST the math thread zeroes at kernel start: so the fp32 word is the operand's
// value. Measured on ResNet-50's stem pool (batch 16): the copies are markedly faster so. The pair UNP_A/UNP_B with
// MOVA2D/MOVB2D measured no better.
inline void vsh_mov_datacopy_init() {
    addr_mod_t{
        .srca = {.incr = ELTWISE_MATH_ROWS},
        .srcb = {.incr = ELTWISE_MATH_ROWS},
        .dest = {.incr = ELTWISE_MATH_ROWS},
    }
        .set(ADDR_MOD_0);
    addr_mod_t{
        .srca = {.clr = 1},
        .srcb = {.clr = 1},
        .dest = {.incr = ELTWISE_MATH_ROWS},
    }
        .set(ADDR_MOD_1);
    _llk_math_eltwise_unary_datacopy_mop_config_<DataCopyType::A2D, false>(64, 1);
}
#endif

ALWI void vsh_fill_neg_inf_tile(uint32_t out) { MATH((ckernel::sfpu::vsh_fill_neg_inf_tile_(out))); }
