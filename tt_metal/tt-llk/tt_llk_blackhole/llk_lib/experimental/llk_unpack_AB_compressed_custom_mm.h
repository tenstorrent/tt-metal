// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "experimental/llk_custom_mm_common.h"
#include "llk_assert.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32] or [32, 32]
// in1 tile shape: [32, 32]
// rt_dim: any integer of 1 or more, as long as the rt_dim * ct_dim output tiles fit in the DEST sync region
// ct_dim: any integer from 1 to 64, with the same DEST bound (custom_mm_tile_rows of the CustomMmDestLayout per
//         output tile); nothing else bounds it
// kt_dim: even number from 2 to 254 (inclusive); a short in0 tile's SrcB face walk covers
//         CUSTOM_MM_MAX_FACES_PER_WALK faces, a [32, 32] one takes its base address per tile instead
// fidelity: LoFi only
// throttle: not supported
//
// in0 is [rt_dim, kt_dim] tiles in row-major order and the output [rt_dim, ct_dim] tiles. The block is done one in0
// tile-row at a time: each row is a pass over the whole weight stream, which unpacks every in0 tile once and every
// weight tile rt_dim times. A [32, 32] in0 tile puts 32 activation rows behind one weight unpack, four times what
// the short tiles reach, so prefer it to stacking short tile-rows.

// Records the SrcB unpack of one in0 tile, two replay slots in either case.
inline void _llk_unpack_AB_compressed_custom_mm_in0_insns_(const bool full_in0)
{
    constexpr std::uint8_t set_dvalid = 1;
    if (full_in0)
    {
        // The whole [32, 32] tile in one instruction: four faces from L1 into SrcB rows 0 to 63, and SrcB starts at
        // row 0 again without a counter to rewind. The L1 counters stay at the tile's start: the execute moves the
        // SrcB base address to the next tile instead (see _llk_unpack_AB_compressed_custom_mm_issue_), which also
        // holds for a block-float in0 tile, whose exponents lead the tile, so a counter step would not reach the next
        // tile's data.
        TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00000000, set_dvalid);
        TTI_NOP;
    }
    else
    {
        // One face per instruction, at SrcB rows 0 and 16; CH1 Z += 3 after the second wraps SrcB back to row 0.
        TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00010001, 0);
        TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00110100, set_dvalid);
    }
}

inline void _llk_unpack_AB_compressed_custom_mm_mop_config_(const bool full_in0)
{
    constexpr std::uint8_t set_dvalid = 1;
    load_replay_buf(
        0,
        25,
        [full_in0]
        {
            // Bfp8
            TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0, 0, 1, 0, 0, p_unpacr_nop::CLR_SRC);
            TTI_WRCFG(p_gpr_unpack::PERF_UNPACK_NUM_TILES_3, p_cfg::WRCFG_32b, THCON_SEC0_REG0_TileDescriptor_ADDR32);
            TTI_NOP;
            TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000000, set_dvalid);
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_NOP;
            _llk_unpack_AB_compressed_custom_mm_in0_insns_(full_in0);
            // Bfp4
            TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0, 0, 1, 0, 0, p_unpacr_nop::CLR_SRC);
            TTI_WRCFG(p_gpr_unpack::PERF_UNPACK_NUM_TILES_2, p_cfg::WRCFG_32b, THCON_SEC0_REG0_TileDescriptor_ADDR32);
            TTI_NOP;
            TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000000, set_dvalid);
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 1, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_NOP;
            _llk_unpack_AB_compressed_custom_mm_in0_insns_(full_in0);
            // Bfp2
            TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0, 0, 1, 0, 0, p_unpacr_nop::CLR_SRC);
            TTI_WRCFG(p_gpr_unpack::PERF_UNPACK_NUM_TILES_1, p_cfg::WRCFG_32b, THCON_SEC0_REG0_TileDescriptor_ADDR32);
            TTI_NOP;
            TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000000, set_dvalid);
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 2, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_NOP;
            _llk_unpack_AB_compressed_custom_mm_in0_insns_(full_in0);
            TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0, 0, 1, 0, 0, p_unpacr_nop::CLR_SRC);
        });
}

/**
 * @brief Configure the unpack thread for a compressed custom_mm block matmul, whose weight tiles each carry their own
 *        BFP format.
 *
 * Records the per-format unpack sequences into the replay buffer, sets the unpacker X ends, and loads the per-format
 * SrcA tile-size increments (SCRATCH_SEC0-2) and tile descriptors (GPRs PERF_UNPACK_NUM_TILES_1-3) the execute uses.
 *
 * @tparam transpose: Transpose the SrcA read, values = <true/false>
 * @tparam clear_src: Zero both SrcB banks once here, values = <true/false>. Power only. No default: it must match the
 *                    clear_src of the math init, which gives back the first cleared bank.
 * @param unpB_face_r_dim: Activation rows per face: 1, 2, 4 or 8 for a short tile, 16 for a [32, 32] one. Sets
 *                         unpacker 1's X end.
 * @param unpB_num_faces: Faces in an activation tile: 2 for [{1, 2, 4, 8}, 32], 4 for [32, 32].
 * @param unpB_tile_size: L1 size of an activation tile in 16-byte words. Read for a [32, 32] activation tile only
 *                        (the execute steps the SrcB base address by it), which may be bf16 or block float.
 * @note Call this before @ref _llk_unpack_AB_compressed_custom_mm_, and again after any other op has run, in
 *       particular one that writes SrcB, SCRATCH_SEC0-2 or those GPRs (a custom_mm execute rewrites SCRATCH_SEC0/1):
 *       the execute relies on all of them and sets none.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_init_, giving it the same face count.
 */
template <bool transpose, bool clear_src>
inline void _llk_unpack_AB_compressed_custom_mm_init_(
    const std::uint32_t unpB_face_r_dim, const std::uint32_t unpB_num_faces = CUSTOM_MM_SHORT_IN0_NUM_FACES, const std::uint32_t unpB_tile_size = 0)
{
    LLK_ASSERT(custom_mm_legal_in0(unpB_face_r_dim, unpB_num_faces), "compressed custom_mm: in0 must be a [{1, 2, 4, 8}, 32] or a [32, 32] tile");
    volatile std::uint32_t* cfg = get_cfg_pointer();
    const bool full_in0         = custom_mm_full_in0(unpB_num_faces);
    LLK_ASSERT(!full_in0 || unpB_tile_size > 0, "compressed custom_mm: a [32, 32] in0 needs its tile size");

    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(transpose ? 1 : 0);

    constexpr std::uint32_t unpA_x_end = TILE_NUM_FACES * FACE_R_DIM * FACE_C_DIM - 1;
    // A short in0 tile goes in one face per instruction, a [32, 32] one whole
    const std::uint32_t unpB_x_end = (full_in0 ? TILE_NUM_FACES : 1) * unpB_face_r_dim * FACE_C_DIM - 1;
    TTI_SETADCXX(p_setadc::UNP_A, unpA_x_end, 0x0);
    TT_SETADCXX(p_setadc::UNP_B, unpB_x_end, 0x0);

    _llk_unpack_AB_compressed_custom_mm_mop_config_(full_in0);

    if constexpr (clear_src)
    {
        // Zero both SrcB banks: only unpB_face_r_dim rows per face are unpacked, so the FPU multiplies zeros in the
        // rest (power only). One bank at a time: the first clear hands its bank to math, whose init gives it back,
        // and the second clear waits for that and zeroes the other bank.
        TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::CLR_SRC);
        TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, 0, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::CLR_SRC);
    }

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);

    // These are RISC-V stores, so they can overtake unpacks still queued from the previous op (e.g. a
    // tilize whose CFGSHIFTMASK reads SCRATCH_SEC0); wait for its contexts to retire first.
    wait_for_next_context(1);

    cfg[SCRATCH_SEC0_val_ADDR32]                     = 68;
    cfg[SCRATCH_SEC1_val_ADDR32]                     = 36;
    cfg[SCRATCH_SEC2_val_ADDR32]                     = 20;
    regfile[p_gpr_unpack::PERF_UNPACK_NUM_TILES_3]   = 0x10 | static_cast<std::uint32_t>(DataFormat::Bfp8_b);
    regfile[p_gpr_unpack::PERF_UNPACK_NUM_TILES_2]   = 0x10 | static_cast<std::uint32_t>(DataFormat::Bfp4_b);
    regfile[p_gpr_unpack::PERF_UNPACK_NUM_TILES_1]   = 0x10 | static_cast<std::uint32_t>(DataFormat::Bfp2_b);
    regfile[p_gpr_unpack::COMPRESSED_MM_TILE_SIZE_B] = unpB_tile_size;
}

// Issues one weight tile's unpack (its FMTABLE replay). With a [32, 32] in0, a tile that also unpacks the in0 tile of
// its k-row (the use_b bit, 0b100 of the combo) first points the SrcB base address at that in0 tile, then steps it to
// the next. As for the standard matmul's in0 walk, the address write waits for the unpackers to go idle.
template <bool full_in0>
inline void _llk_unpack_AB_compressed_custom_mm_issue_(const std::uint32_t insn, const std::uint32_t combo)
{
    if constexpr (full_in0)
    {
        if (combo & 0b100)
        {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
            TTI_WRCFG(p_gpr_unpack::COMPRESSED_MM_ADDR_B, p_cfg::WRCFG_32b, THCON_SEC1_REG3_Base_address_ADDR32);
            TTI_NOP; // (WRCFG takes 2 cycles)
            TT_INSN(insn);
            TTI_ADDDMAREG(0, p_gpr_unpack::COMPRESSED_MM_ADDR_B, p_gpr_unpack::COMPRESSED_MM_ADDR_B, p_gpr_unpack::COMPRESSED_MM_TILE_SIZE_B);
            return;
        }
    }
    TT_INSN(insn);
}

constexpr std::uint32_t get_replay_insn_for_combo(const std::uint8_t combo)
{
    std::uint8_t prev = combo & 0b11;
    std::uint8_t curr = (combo >> 3) & 0b11;

    bool use_b         = (combo >> 2) & 0b1;
    bool need_reconfig = prev != curr;
    bool need_stall    = need_reconfig && (prev == 1 || curr == 1);

    std::uint32_t start_idx    = curr == 3 ? 0 : curr == 2 ? 8 : 16;
    std::uint32_t start_offset = 3;
    std::uint32_t replay_len   = 3;

    if (use_b)
    {
        replay_len += 2;
    }
    if (need_reconfig)
    {
        start_offset -= 2;
        replay_len += 2;
    }
    if (need_stall)
    {
        start_offset -= 1;
        replay_len += 1;
    }

    if (curr == 0)
    {
        if (use_b)
        {
            return TT_OP_REPLAY(22, need_stall ? 3 : 2, 0, 0);
        }
        else
        {
            return need_stall ? TT_OP_REPLAY(24, 1, 0, 0) : TT_OP_NOP;
        }
    }

    return TT_OP_REPLAY(start_idx + start_offset, replay_len, 0, 0);
}

/**
 * @brief Unpack an rt_dim x kt_dim block of activation tiles into SrcB and, once per activation tile-row, a
 *        kt_dim x ct_dim block of compressed weight tiles into SrcA, switching the SrcA format per tile as the
 *        metadata says.
 *
 * @param base_address_a: L1 address of the compressed weight stream (SrcA), in the 16-byte-word encoding of
 *                        L1_ADDRESS(). Tiles are packed back to back at their own format's size; zero tiles take no
 *                        space.
 * @param base_address_b: L1 address of the activations (SrcB), in the same encoding. Tiles are in row-major
 *                        (r, k) order.
 * @param base_address_meta: Byte address of the per-tile metadata, read by the RISC-V (so not L1_ADDRESS()). Each
 *                           word holds 10 tiles: the previous tile's format in bits 1:0, then per tile a use_b bit
 *                           and a 2-bit format (0 zero, 1 bfp2, 2 bfp4, 3 bfp8).
 * @param kt_dim: Inner dimension in tiles, an even number from 2 to 254.
 * @param ct_dim: Output width in tiles, 1 to 64; DEST capacity bounds it, see @ref _llk_math_compressed_custom_mm_.
 * @param rt_dim: Activation tile-rows, 1 or more; each one is a pass over the weight stream and its metadata.
 * @tparam full_in0: The activation tiles are [32, 32]; must match the init's face count.
 * @param tile_size_b: L1 size of an activation tile, in 16-byte words. Places the tile-rows after the first, and
 *                     with a [32, 32] in0 steps the walk from one k tile to the next.
 * @param in0_k_stride: [32, 32] in0 only. 1: the activations are row-major [rt_dim][kt_dim] tiles. N > 1: they are
 *                      k-major, a k tile's N row tiles together ([kt_dim][N], N >= rt_dim), so k tiles are N tiles
 *                      apart and tile-rows one tile apart.
 * @note Call @ref _llk_unpack_AB_compressed_custom_mm_init_ first.
 * @note Every pass ends on the to/from-bfp2 format stall, so the next pass or call can start its metadata from the
 *       previous-format sentinel (0) without encoding one.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_ with the same rt_dim.
 */
template <bool full_in0 = false>
inline void _llk_unpack_AB_compressed_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim       = 1,
    const std::uint32_t rt_dim       = 1,
    const std::uint32_t tile_size_b  = 0,
    const std::uint32_t in0_k_stride = 1)
{
    static constexpr std::uint32_t FMTABLE[32] = {
        get_replay_insn_for_combo(0b000'00), // 0b000'00 zero to zero
        get_replay_insn_for_combo(0b000'01), // 0b000'01 bfp2 to zero
        get_replay_insn_for_combo(0b000'10), // 0b000'10 bfp4 to zero
        get_replay_insn_for_combo(0b000'11), // 0b000'11 bfp8 to zero

        get_replay_insn_for_combo(0b001'00), // 0b001'00 zero to zero with b
        get_replay_insn_for_combo(0b001'01), // 0b001'01 bfp2 to zero with b
        get_replay_insn_for_combo(0b001'10), // 0b001'10 bfp4 to zero with b
        get_replay_insn_for_combo(0b001'11), // 0b001'11 bfp8 to zero with b

        get_replay_insn_for_combo(0b010'00), // 0b010'00 zero to bfp2
        get_replay_insn_for_combo(0b010'01), // 0b010'01 bfp2 to bfp2
        get_replay_insn_for_combo(0b010'10), // 0b010'10 bfp4 to bfp2
        get_replay_insn_for_combo(0b010'11), // 0b010'11 bfp8 to bfp2

        get_replay_insn_for_combo(0b011'00), // 0b011'00 zero to bfp2 with b
        get_replay_insn_for_combo(0b011'01), // 0b011'01 bfp2 to bfp2 with b
        get_replay_insn_for_combo(0b011'10), // 0b011'10 bfp4 to bfp2 with b
        get_replay_insn_for_combo(0b011'11), // 0b011'11 bfp8 to bfp2 with b

        get_replay_insn_for_combo(0b100'00), // 0b100'00 zero to bfp4
        get_replay_insn_for_combo(0b100'01), // 0b100'01 bfp2 to bfp4
        get_replay_insn_for_combo(0b100'10), // 0b100'10 bfp4 to bfp4
        get_replay_insn_for_combo(0b100'11), // 0b100'11 bfp8 to bfp4

        get_replay_insn_for_combo(0b101'00), // 0b101'00 zero to bfp4 with b
        get_replay_insn_for_combo(0b101'01), // 0b101'01 bfp2 to bfp4 with b
        get_replay_insn_for_combo(0b101'10), // 0b101'10 bfp4 to bfp4 with b
        get_replay_insn_for_combo(0b101'11), // 0b101'11 bfp8 to bfp4 with b

        get_replay_insn_for_combo(0b110'00), // 0b110'00 zero to bfp8
        get_replay_insn_for_combo(0b110'01), // 0b110'01 bfp2 to bfp8
        get_replay_insn_for_combo(0b110'10), // 0b110'10 bfp4 to bfp8
        get_replay_insn_for_combo(0b110'11), // 0b110'11 bfp8 to bfp8

        get_replay_insn_for_combo(0b111'00), // 0b111'00 zero to bfp8 with b
        get_replay_insn_for_combo(0b111'01), // 0b111'01 bfp2 to bfp8 with b
        get_replay_insn_for_combo(0b111'10), // 0b111'10 bfp4 to bfp8 with b
        get_replay_insn_for_combo(0b111'11), // 0b111'11 bfp8 to bfp8 with b
    };

    LLK_ASSERT(kt_dim <= 254, "compressed custom_mm: kt_dim above 254 needs the SrcB walk split");
    LLK_ASSERT(rt_dim >= 1, "compressed custom_mm: rt_dim must be at least 1");
    LLK_ASSERT(full_in0 || in0_k_stride == 1, "compressed custom_mm: a k-major in0 needs [32, 32] tiles");
    LLK_ASSERT(in0_k_stride == 1 || in0_k_stride >= rt_dim, "compressed custom_mm: k-major in0 holds every tile-row");

    volatile std::uint32_t* cfg = get_cfg_pointer();

    const std::uint32_t address_a  = base_address_a;
    const std::uint32_t full_iters = (kt_dim * ct_dim) / 10;
    const std::uint32_t rem_iters  = (kt_dim * ct_dim) % 10;
    const std::uint32_t* meta_ptr  = reinterpret_cast<const std::uint32_t*>(base_address_meta);
    // in0 strides in 16-byte words: k tile to k tile (the walk's step), tile-row to tile-row
    const std::uint32_t k_step   = in0_k_stride * tile_size_b;
    const std::uint32_t row_step = in0_k_stride == 1 ? kt_dim * tile_size_b : tile_size_b;
    if constexpr (full_in0)
    {
        // (in the instruction stream, so in order with the previous call's walk)
        TT_SETDMAREG(0, LOWER_HALFWORD(k_step), 0, LO_16(p_gpr_unpack::COMPRESSED_MM_TILE_SIZE_B));
        TT_SETDMAREG(0, UPPER_HALFWORD(k_step), 0, HI_16(p_gpr_unpack::COMPRESSED_MM_TILE_SIZE_B));
    }

    // One pass over the weights per activation tile-row: each restarts the weight stream and its metadata, and
    // takes its SrcB base from the row's first tile, so the face walk never grows with rt_dim.
    for (std::uint32_t r = 0; r < rt_dim; ++r)
    {
        const std::uint32_t address_b = base_address_b + r * row_step;

        wait_for_next_context(1);
        reset_config_context();

        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
        cfg[THCON_SEC1_REG3_Base_address_ADDR32] = address_b;

        semaphore_post(semaphore::UNPACK_SYNC);

        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

        if constexpr (full_in0)
        {
            // The row's first in0 tile; _llk_unpack_AB_compressed_custom_mm_issue_ walks it on from there
            TT_SETDMAREG(0, LOWER_HALFWORD(address_b), 0, LO_16(p_gpr_unpack::COMPRESSED_MM_ADDR_B));
            TT_SETDMAREG(0, UPPER_HALFWORD(address_b), 0, HI_16(p_gpr_unpack::COMPRESSED_MM_ADDR_B));
        }

        for (std::uint32_t i = 0; i < full_iters; ++i)
        {
            std::uint32_t meta = meta_ptr[i];

            std::uint32_t idx0 = (meta >> 0) & 0b11111;
            std::uint32_t idx1 = (meta >> 3) & 0b11111;
            std::uint32_t idx2 = (meta >> 6) & 0b11111;
            std::uint32_t idx3 = (meta >> 9) & 0b11111;
            std::uint32_t idx4 = (meta >> 12) & 0b11111;
            std::uint32_t idx5 = (meta >> 15) & 0b11111;
            std::uint32_t idx6 = (meta >> 18) & 0b11111;
            std::uint32_t idx7 = (meta >> 21) & 0b11111;
            std::uint32_t idx8 = (meta >> 24) & 0b11111;
            std::uint32_t idx9 = (meta >> 27) & 0b11111;

            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx0], idx0);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx1], idx1);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx2], idx2);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx3], idx3);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx4], idx4);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx5], idx5);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx6], idx6);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx7], idx7);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx8], idx8);
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx9], idx9);
        }
        std::uint32_t meta = meta_ptr[full_iters];
        for (std::uint32_t i = 0; i < rem_iters; ++i)
        {
            std::uint32_t idx0 = (meta >> 0) & 0b11111;
            _llk_unpack_AB_compressed_custom_mm_issue_<full_in0>(FMTABLE[idx0], idx0);
            meta >>= 3;
        }

        t6_semaphore_get(semaphore::UNPACK_SYNC);

        // The to/from bfp2 stall is encoded per tile only within a pass; the first tile's prev format is a
        // metadata sentinel, not the last format of the previous pass or call, so always end on the stall. It only
        // has to precede the next unpacks, so it goes after the SEMGET to keep it out of the context handshake.
        TTI_UNPACR_NOP(p_srcs::SrcA, 0, 0, 0, 0, 1 /* Stall_Clr_Cntrl */, 0, 0, p_unpacr_nop::CLR_SRC);

        wait_for_next_context(1);
        reset_config_context();

        TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
        TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
    }
}
