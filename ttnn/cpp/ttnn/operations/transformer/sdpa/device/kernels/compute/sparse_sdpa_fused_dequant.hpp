// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Fused scaled-FP8 KV dequant for sparse_sdpa (Blackhole): tilize the FP8 latent and multiply it by its per-row,
// per-128-column scale in a single FPU pass.
//
// The plain path is two passes per latent tile: tilize (srcA -> ELWADD with a zeroed srcB -> fp32 dest -> bfp8
// pack), then unpack that bfp8 tile again and mul_tiles_bcast_cols by the FP32 scale tile (-> second bfp8 pack).
// The BH 8-bit tilize already routes srcA through the FPU, so here srcB carries the scale instead of zeros and
// the FPU op is ELWMUL with SRCB_BCAST_COL: one unpack, one FPU pass and one pack per tile.
//
//   srcA rows  0..15 = tile face 0, 16..31 = face 1, 32..47 = face 2, 48..63 = face 3   (8-bit tilize layout)
//   srcB rows  0..15 = scale face 0, 16..31 = face 0, 32..47 = face 2, 48..63 = face 2 (column 0 = row scale)
//
// so one 8-instruction ELWMUL sweep (8 rows each, srcA/srcB/dest all +8) scales every row by its own scale.
// FP8 unpacks to FP16 in srcA and the FPU needs one exponent family, so the scale tile is FP16 (see
// sparse_sdpa_common.hpp for the 2^FUSED_DEQUANT_EXP_OFFSET range offset and how it is undone). The scale CB is
// declared UInt16 on the host (the JIT rejects mixing an FP16 CB with the BF16 ones); srcB is reprogrammed to
// Float16 here.
#pragma once

#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"

namespace sparse_sdpa::fused_dequant {

#ifdef TRISC_UNPACK
// ch0_z selects the L1 face and ch1_z selects its slot in srcB. The last face marks srcB valid.
template <uint32_t slot, uint32_t face>
inline void unpack_scale_face() {
    TTI_SETADCZW(p_setadc::UNP_B, 0, slot, 0, face, 0b0101);
    TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, (slot == 3), p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
}

// One context covers the consecutive latent tiles that share this scale.
template <uint32_t tiles>
inline void unpack_block(uint32_t address_a, uint32_t address_b) {
    volatile uint tt_reg_ptr* cfg = get_cfg_pointer();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(address_a, address_b, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

    // Each scale face supplies the two horizontally adjacent latent faces.
    unpack_scale_face<0, 0>();
    unpack_scale_face<1, 0>();
    unpack_scale_face<2, 2>();
    unpack_scale_face<3, 2>();

    for (uint32_t tile = 0; tile < tiles; ++tile) {
        if (tile > 0) {
            // Restore the top-face base after the previous tile's bottom-face jump.
            const uint32_t top = address_a + 2 * tile;
            TT_SETDMAREG(0, LOWER_HALFWORD(top), 0, LO_16(p_gpr_unpack::TMP0));
            TT_SETDMAREG(0, UPPER_HALFWORD(top), 0, HI_16(p_gpr_unpack::TMP0));
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
            if (unp_cfg_context == 0) {
                TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
            } else {
                TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
            }
            TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
        }
        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
#ifdef ARCH_BLACKHOLE  // the op rejects fp8 kv elsewhere, so this is only compiled, never run, off Blackhole
        if (unp_cfg_context == 0) {
            TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC0_REG3_Base_address_ADDR32);
        } else {
            TTI_CFGSHIFTMASK(1, 0b011, 32 - 1, 0, 0b11, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
        }
#endif
        TTI_NOP;
        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#ifdef TRISC_MATH
// One LoFi pass regardless of the op's math fidelity: exact for the FP8 srcA (4 significant bits) times a
// power-of-two scale.
inline void math_init() {
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_2);
    ckernel_template tmp(1, 8, TT_OP_ELWMUL(0, 0, p_elwise::SRCB_BCAST_COL, ADDR_MOD_2, 0));
    // Rewind both operands, keeping the scale valid until the last tile of its block.
    tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_AB));
    tmp.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
    // FP8 zeros widen into srcA with a nonzero residual unless the src zero flags flush them (as the FP8
    // datacopy does).
    math::_configure_src_zero_flag_(false);
}

inline void math_tile(uint32_t dst_index) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    ckernel_template::run();
    math::clear_dst_reg_addr();
}
#endif

// Dequantize the latent field of `num_slabs` 32-row packed slabs (the front of cb_packed, contiguous in its FIFO) into
// tile rows row_tile0.. of cb_out, reading each slab's `scale_blocks` FP16 scale tiles from the front of cb_scale (not
// popped here). One init covers every slab.
template <
    uint32_t cb_packed,
    uint32_t cb_scale,
    uint32_t cb_out,
    uint32_t latent_physical_ct,
    uint32_t scale_blocks,
    uint32_t tiles_per_scale_block,
    uint32_t out_row_tiles>
ALWI void latent_slabs(uint32_t row_tile0, uint32_t num_slabs) {
    static_assert(tiles_per_scale_block <= 4, "one scale block per FP32 half-DEST");
    reconfig_data_format_srca(cb_packed);
    UNPACK((_llk_unpack_reconfig_data_format_srcb_impl_<DST_ACCUM_MODE, p_dim_stride_target::FACE_ROW_MAJOR>(
        static_cast<uint32_t>(DataFormat::Float16),
        static_cast<uint32_t>(DataFormat::Float16),
        get_local_cb_interface(cb_scale).fifo_page_size,
        FACE_R_DIM,
        4)));
    MATH((_llk_math_reconfig_data_format_srcb_<DST_ACCUM_MODE>(static_cast<uint32_t>(DataFormat::Float16))));
    pack_reconfig_data_format(cb_out);
    PACK((llk_pack_init<PackMode::Default>(cb_out)));
    UNPACK((llk_unpack_tilize_init(cb_packed, latent_physical_ct)));
    UNPACK((TTI_SETADCXX(p_setadc::UNP_B, FACE_R_DIM * FACE_C_DIM - 1, 0x0)));
    MATH((math_init()));

    uint32_t base_a = 0, base_b = 0, page_b = 0;
    UNPACK(base_a = get_local_cb_interface(cb_packed).fifo_rd_ptr - 1;
           base_b = get_local_cb_interface(cb_scale).fifo_rd_ptr - 1;
           page_b = get_local_cb_interface(cb_scale).fifo_page_size;);
    // A slab is 32 packed rows of latent_physical_ct * 32 bytes, in 16-byte L1 address units.
    constexpr uint32_t slab_units = tt::constants::TILE_HEIGHT * latent_physical_ct * tt::constants::TILE_WIDTH / 16;
    for (uint32_t slab = 0; slab < num_slabs; ++slab) {
        const uint32_t row_tile = row_tile0 + slab;
        for (uint32_t block = 0; block < scale_blocks; ++block) {
            tile_regs_acquire();
            const uint32_t column = block * tiles_per_scale_block;
            UNPACK((unpack_block<tiles_per_scale_block>(
                base_a + slab * slab_units + column * 2, base_b + (slab * scale_blocks + block) * page_b)));
            for (uint32_t tile = 0; tile < tiles_per_scale_block; ++tile) {
                MATH((math_tile(tile)));
            }
            MATH((TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_AB)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t tile = 0; tile < tiles_per_scale_block; ++tile) {
                pack_tile<true>(tile, cb_out, row_tile * out_row_tiles + column + tile);
            }
            tile_regs_release();
        }
    }
    UNPACK((llk_unpack_tilize_uninit(cb_packed)));
}

namespace ckl = compute_kernel_lib;

// Chain specs for tiles read and rewritten in place at strided positions of a CB whose lifecycle the caller owns.
constexpr ckl::InputSpec held_input(uint32_t cb, ckl::DataFormatReconfig reconfig = ckl::DataFormatReconfig::Enabled) {
    return ckl::input(
        cb,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Block,
        reconfig,
        ckl::TileAddressing::Strided);
}
constexpr ckl::OutputSpec held_output(
    uint32_t cb, ckl::DataFormatReconfig reconfig = ckl::DataFormatReconfig::Enabled) {
    return ckl::output(cb, ckl::ReservePolicy::None, ckl::PushPolicy::None, reconfig, ckl::TileAddressing::Strided);
}

// Multiply Q's RoPE columns (the tiles past latent_tiles in each tile row) by 2^FUSED_DEQUANT_EXP_OFFSET in place, so
// every score Q . K is 2^OFFSET times the true one (the latent part through K's 2^OFFSET, the RoPE part through
// this); the host folds 2^-OFFSET into the softmax scale. (A RoPE value above ~2^118 would overflow; real activations
// are far below.) cb_q holds exactly one token, so after its push the write
// pointer is back at the front and pack_tile<true> rewrites the tiles in place.
template <uint32_t cb_q, uint32_t q_row_tiles, uint32_t row_tiles, uint32_t latent_tiles>
ALWI void prescale_q_rope() {
    constexpr uint32_t rope_tiles = row_tiles - latent_tiles;
    static_assert(rope_tiles > 0, "the fused dequant needs a RoPE field to carry 2^OFFSET");
    constexpr uint32_t offset_fp32 = static_cast<uint32_t>(127 + FUSED_DEQUANT_EXP_OFFSET) << 23;
    // The caller owns cb_q's lifecycle; the RoPE tiles of tile row r are tiles r * row_tiles + latent_tiles + [0,
    // rope).
    CircularBuffer(cb_q).wait_front(q_row_tiles * row_tiles);
    DataflowBuffer q(cb_q);
    constexpr ckl::StridedTileRange rope_range{latent_tiles, row_tiles};
    ckl::eltwise_chain(
        ckl::IterationShape::grid(q_row_tiles, rope_tiles),
        ckl::CopyTile<held_input(cb_q)>{q, rope_range},
        ckl::MulUnary<>{offset_fp32},
        ckl::PackTile<held_output(cb_q)>{q, rope_range});
}

}  // namespace sparse_sdpa::fused_dequant
