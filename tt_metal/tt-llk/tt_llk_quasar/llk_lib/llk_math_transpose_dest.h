// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "tensor_shape.h"

using namespace ckernel;

// True when execute issues the transpose from the RISC at fixed Dest rows through ADDR_MOD_1, with no recording and no MOP (all 8-row modes; the 4-row arch
// keeps its MOP / replay paths). Init and execute both ask this gate.
constexpr bool transpose_dest_8row_from_risc_mode()
{
    return ELTWISE_MATH_ROWS == 8;
}

// Zero-increment address-mod slot for transpose moves: ADDR_MOD_2 on the 8-row arch so transpose_dest
// leaves datacopy's ADDR_MOD_0 and ADDR_MOD_1 intact; ADDR_MOD_1 on the 4-row arch (whose 32-bit modes
// use ADDR_MOD_2 for dest - MAX_FACE_R_DIM).
constexpr std::uint8_t transpose_dest_zero_addrmod()
{
    return transpose_dest_8row_from_risc_mode() ? ADDR_MOD_2 : ADDR_MOD_1;
}

/**
 * @brief Sets up addr mods for transpose dest operations; writes only the addr mods the transpose selected by the template arguments reads.
 *
 * @tparam TRANSPOSE_OF_FACES: Set to true to transpose the faces of the tile, not only to transpose within the faces
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit mode
 * @note On the 8-row arch only ADDR_MOD_2 is written (all increments zero), leaving ADDR_MOD_0 and ADDR_MOD_1
 *       untouched for ops such as datacopy. On the 4-row arch ADDR_MOD_1 is always written, and ADDR_MOD_0 and
 *       ADDR_MOD_2 are written for 32-bit Dest.
 */
template <bool TRANSPOSE_OF_FACES, bool EN_32BIT_DEST>
inline void _llk_math_transpose_dest_addrmod_()
{
    // All 8-row modes read ADDR_MOD_2 only; 4-row 16-bit modes read ADDR_MOD_1; 4-row 32-bit modes read ADDR_MOD_0, ADDR_MOD_1 and ADDR_MOD_2.
    if constexpr (EN_32BIT_DEST && !transpose_dest_8row_from_risc_mode())
    {
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = ckernel::MAX_FACE_R_DIM},
        }
            .set(ADDR_MOD_0);
    }

    addr_mod_t {
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 0},
    }
        .set(transpose_dest_zero_addrmod());

    // ADDR_MOD_2 (dest - MAX_FACE_R_DIM) is the lo16 final addr mod of the 4-row 32-bit faces-No mop and is read by the 4-row issue-from-RISC swap.
    if constexpr (EN_32BIT_DEST && ELTWISE_MATH_ROWS == 4)
    {
        addr_mod_t {
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 0x3ff & -ckernel::MAX_FACE_R_DIM},
        }
            .set(ADDR_MOD_2);
    }
}

// The row bases and addr mods become instruction immediates, so these helpers must be inlined: a
// non-inlined copy (GCC can make one when a kernel uses several transpose modes) fails to build.
// low_final_addr_mod applies only to the final lo16 MOV in 32-bit mode.
template <bool EN_32BIT_DEST>
inline __attribute__((always_inline)) void _llk_math_transpose_dest_emit_face_read_(
    const std::uint32_t srcb_row_base, const std::uint32_t dest_row_base, const std::uint8_t low_final_addr_mod = transpose_dest_zero_addrmod())
{
    constexpr std::uint8_t zero_am = transpose_dest_zero_addrmod();
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>())
    {
        TTI_MOVD2B(p_mov::DEST_NORM, srcb_row_base + row, zero_am, ckernel::math::FPU_MOV_ROWS, p_movd2b::TRANSPOSE_ON, dest_row_base + row);
    }

    if constexpr (EN_32BIT_DEST)
    {
#pragma GCC unroll 4
        for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>())
        {
            const std::uint8_t addr_mod = (row + ELTWISE_MATH_ROWS == ckernel::FACE_R_DIM) ? low_final_addr_mod : zero_am;
            TTI_MOVD2B(
                p_mov::DEST_32B_LOW,
                srcb_row_base + ckernel::FACE_R_DIM + row,
                addr_mod,
                ckernel::math::FPU_MOV_ROWS,
                p_movd2b::TRANSPOSE_ON,
                dest_row_base + row);
        }
    }
}

// final_addr_mod applies only after both planes have been written in 32-bit mode.
template <bool EN_32BIT_DEST>
inline __attribute__((always_inline)) void _llk_math_transpose_dest_emit_face_write_(
    const std::uint32_t srcb_row_base, const std::uint32_t dest_row_base, const std::uint8_t final_addr_mod = transpose_dest_zero_addrmod())
{
    constexpr std::uint8_t zero_am = transpose_dest_zero_addrmod();
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>())
    {
        const std::uint8_t addr_mod = (!EN_32BIT_DEST && row + ELTWISE_MATH_ROWS == ckernel::FACE_R_DIM) ? final_addr_mod : zero_am;
        TTI_MOVB2D(p_mov::DEST_NORM, srcb_row_base + row, addr_mod, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, dest_row_base + row);
    }

    if constexpr (EN_32BIT_DEST)
    {
#pragma GCC unroll 4
        for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>())
        {
            const std::uint8_t addr_mod = (row + ELTWISE_MATH_ROWS == ckernel::FACE_R_DIM) ? final_addr_mod : zero_am;
            TTI_MOVB2D(
                p_mov::DEST_32B_LOW,
                srcb_row_base + ckernel::FACE_R_DIM + row,
                addr_mod,
                ckernel::math::FPU_MOV_ROWS,
                p_movb2d::BCAST_OFF,
                dest_row_base + row);
        }
    }
}

// The 16-bit transpose: read the four faces into SrcB, then write them back, F1 and F2 swapped when TRANSPOSE_OF_FACES. Every move reads
// transpose_dest_zero_addrmod() (ADDR_MOD_2 on 8-row, ADDR_MOD_1 on 4-row), so no counter moves.
template <bool TRANSPOSE_OF_FACES>
inline __attribute__((always_inline)) void _llk_math_transpose_dest_emit_16b_reads_()
{
    _llk_math_transpose_dest_emit_face_read_<false /*EN_32BIT_DEST*/>(0 /*srcb_row_base*/, 0 /*dest_row_base*/);
    _llk_math_transpose_dest_emit_face_read_<false /*EN_32BIT_DEST*/>(16 /*srcb_row_base*/, 16 /*dest_row_base*/);
    _llk_math_transpose_dest_emit_face_read_<false /*EN_32BIT_DEST*/>(32 /*srcb_row_base*/, 32 /*dest_row_base*/);
    _llk_math_transpose_dest_emit_face_read_<false /*EN_32BIT_DEST*/>(48 /*srcb_row_base*/, 48 /*dest_row_base*/);
}

template <bool TRANSPOSE_OF_FACES>
inline __attribute__((always_inline)) void _llk_math_transpose_dest_emit_16b_writes_()
{
    _llk_math_transpose_dest_emit_face_write_<false /*EN_32BIT_DEST*/>(0 /*srcb_row_base*/, 0 /*dest_row_base*/);
    _llk_math_transpose_dest_emit_face_write_<false /*EN_32BIT_DEST*/>(16 /*srcb_row_base*/, TRANSPOSE_OF_FACES ? 32 : 16 /*dest_row_base*/);
    _llk_math_transpose_dest_emit_face_write_<false /*EN_32BIT_DEST*/>(32 /*srcb_row_base*/, TRANSPOSE_OF_FACES ? 16 : 32 /*dest_row_base*/);
    _llk_math_transpose_dest_emit_face_write_<false /*EN_32BIT_DEST*/>(48 /*srcb_row_base*/, 48 /*dest_row_base*/);
}

template <bool TRANSPOSE_OF_FACES>
inline __attribute__((always_inline)) void _llk_math_transpose_dest_emit_16b_moves_()
{
    _llk_math_transpose_dest_emit_16b_reads_<TRANSPOSE_OF_FACES>();
    _llk_math_transpose_dest_emit_16b_writes_<TRANSPOSE_OF_FACES>();
}

// Slots one REPLAY can address (one bank); the paired 32-bit face layout does not fit them on the 4-row arch, so the RISC issues F0 and F3 there.
constexpr std::uint32_t TRANSPOSE_DEST_REPLAY_DEPTH = 32;

// Replay slots of one face read or write block, and the 4-block F1/F2 swap (read, read, write, write) with its trailing F0 write.
constexpr std::uint32_t TRANSPOSE_DEST_FACE_BLOCK_LEN        = 2 * (ckernel::FACE_R_DIM / ELTWISE_MATH_ROWS);
constexpr std::uint32_t TRANSPOSE_DEST_SWAP_REPLAY_LEN       = 4 * TRANSPOSE_DEST_FACE_BLOCK_LEN;
constexpr std::uint32_t TRANSPOSE_DEST_F0_WRITE_REPLAY_START = 3 * TRANSPOSE_DEST_FACE_BLOCK_LEN;
static_assert(TRANSPOSE_DEST_SWAP_REPLAY_LEN <= TRANSPOSE_DEST_REPLAY_DEPTH, "transpose dest F1/F2 swap recording must fit the replay buffer");

// The paired layout is 7 face groups (shared F0 read, then one read and two writes each for {F0,F3} and {F1,F2}); slot 31 is the bank-1 switch slot.
constexpr std::uint32_t TRANSPOSE_DEST_PAIRED_FACE_GROUPS = 7;
constexpr std::uint32_t TRANSPOSE_DEST_BANK0_FREE_SLOTS   = TRANSPOSE_DEST_REPLAY_DEPTH - 1;

// True when the paired layout does not fit bank 0: the recording then holds only the F1/F2 swap and the RISC issues F0 and F3.
template <bool TRANSPOSE_OF_FACES, bool EN_32BIT_DEST>
constexpr bool transpose_dest_issue_from_risc_mode()
{
    return TRANSPOSE_OF_FACES && EN_32BIT_DEST && TRANSPOSE_DEST_PAIRED_FACE_GROUPS * TRANSPOSE_DEST_FACE_BLOCK_LEN > TRANSPOSE_DEST_BANK0_FREE_SLOTS;
}

// Replay slots of the 4-row 32-bit faces-No recording: two face reads and two face writes.
constexpr std::uint32_t TRANSPOSE_DEST_32B_FACES_NO_REPLAY_LEN = 4 * TRANSPOSE_DEST_FACE_BLOCK_LEN;

/**
 * @brief Sets up the replay recording and, where the transpose runs as a MOP, the MOP config for transpose dest operations.
 *
 * @tparam TRANSPOSE_OF_FACES: Set to true to transpose the faces of the tile, not only to transpose within the faces
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit mode
 * @note On the 8-row arch (@ref transpose_dest_8row_from_risc_mode), this records nothing and writes no MOP config, because
 *       @ref _llk_math_transpose_dest_ issues the transpose from the RISC; replay slots and the MOP keep what other ops loaded.
 */
template <bool TRANSPOSE_OF_FACES, bool EN_32BIT_DEST>
inline void _llk_math_transpose_dest_mop_config_()
{
    static_assert(ELTWISE_MATH_ROWS == 8 || ELTWISE_MATH_ROWS == 4, "transpose dest supports MATH_ROWS of 8 (Quasar) or 4 (4row_arch)");

    constexpr std::uint32_t face_moves      = ckernel::FACE_R_DIM / ELTWISE_MATH_ROWS;
    constexpr std::uint32_t face_replay_len = EN_32BIT_DEST ? (4 * face_moves) : (2 * face_moves);

    if constexpr (transpose_dest_8row_from_risc_mode())
    {
        // _llk_math_transpose_dest_ issues all 8-row modes from the RISC, so there is nothing to record.
    }
    else if constexpr (!EN_32BIT_DEST)
    {
        // On the 4-row arch this fills slots 0-31; slot 31 is the bank switch slot that ema and cumsum overwrite, so re-init after them.
        constexpr std::uint32_t replay_buf_len = 4 * face_replay_len;
        load_replay_buf<0 /*start*/, replay_buf_len>([] { _llk_math_transpose_dest_emit_16b_moves_<TRANSPOSE_OF_FACES>(); });

        ckernel_template temp(1, 1, TT_OP_REPLAY(0, replay_buf_len, 0, 0, 0, 0));
        temp.set_end_op(TT_OP_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else if constexpr (!TRANSPOSE_OF_FACES)
    {
        // Two batches of two faces; each batch batches its SrcB reads before its writes.
        // On the 4-row arch this fills slots 0-31; slot 31 is the bank switch slot that ema and cumsum overwrite, so re-init after them.
        constexpr std::uint32_t replay_buf_len = TRANSPOSE_DEST_32B_FACES_NO_REPLAY_LEN;
        static_assert(
            replay_buf_len == 2 * face_replay_len,
            "the 32-bit faces-No recording is two batches of two faces; the MOP replays TRANSPOSE_DEST_32B_FACES_NO_REPLAY_LEN slots");
        load_replay_buf<0, replay_buf_len>(
            []
            {
                _llk_math_transpose_dest_emit_face_read_<true>(0, 0, ADDR_MOD_0);
                _llk_math_transpose_dest_emit_face_read_<true>(32, 0, ADDR_MOD_2);
                _llk_math_transpose_dest_emit_face_write_<true>(0, 0, ADDR_MOD_0);
                _llk_math_transpose_dest_emit_face_write_<true>(32, 0, ADDR_MOD_0);
            });

        ckernel_template temp(1, 2, TT_OP_REPLAY(0, replay_buf_len, 0, 0, 0, 0));
        temp.set_end_op(TT_OP_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        // 4-row 32-bit faces-Yes: F1/F2 swap (read, read, write, write) fills the buffer; the F0/F3 reads are issued directly in _llk_math_transpose_dest_.
        // On the 4-row arch this fills slots 0-31; slot 31 is the bank switch slot that ema and cumsum overwrite, so re-init after them.
        static_assert(
            transpose_dest_issue_from_risc_mode<TRANSPOSE_OF_FACES, EN_32BIT_DEST>(), "4-row 32-bit faces-Yes runs through the issue-from-RISC swap path");
        load_replay_buf<0, TRANSPOSE_DEST_SWAP_REPLAY_LEN>(
            []
            {
                _llk_math_transpose_dest_emit_face_read_<true>(0, 0, ADDR_MOD_0);
                _llk_math_transpose_dest_emit_face_read_<true>(32, 0, ADDR_MOD_2);
                _llk_math_transpose_dest_emit_face_write_<true>(32, 0, ADDR_MOD_0);
                _llk_math_transpose_dest_emit_face_write_<true>(0, 0, ADDR_MOD_0);
            });
    }
}

/**
 * @brief Initializes a 32x32 in place transpose operation on a tile in the destination register.
 *
 * @tparam TRANSPOSE_OF_FACES: Set to true to transpose the faces of the tile, not only to transpose within the faces
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit mode
 * @note @ref _llk_math_transpose_dest_ runs the configured transpose with matching template args.
 * @note On the 8-row arch this writes only ADDR_MOD_2 and resets counters: it records nothing and programs no MOP,
 *       leaving datacopy's ADDR_MOD_0/1 and bank-0 MOP intact; @ref _llk_math_transpose_dest_ with the same template
 *       args issues the moves from the RISC.
 * @note On the 4-row arch, the bank0 MOP is programmed here in the 16-bit modes and the 32-bit faces-No mode; the
 *       32-bit faces-Yes mode records only the F1/F2 swap in the replay buffer.
 */
template <bool TRANSPOSE_OF_FACES, bool EN_32BIT_DEST>
inline void _llk_math_transpose_dest_init_()
{
    _llk_math_transpose_dest_addrmod_<TRANSPOSE_OF_FACES, EN_32BIT_DEST>();
    _llk_math_transpose_dest_mop_config_<TRANSPOSE_OF_FACES, EN_32BIT_DEST>();

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Performs a 32x32 in place transpose operation on a tile in the destination register at tile_idx.
 *
 * @tparam TRANSPOSE_OF_FACES: Set to true to transpose the faces of the tile, not only to transpose within the faces
 * @tparam EN_32BIT_DEST: Set to true if the destination register is in 32-bit mode
 * @param tile_idx: Tile index into the destination register
 * @note Call @ref _llk_math_transpose_dest_init_ with the same template args before this function.
 * @note On the 8-row arch (all modes) and the 4-row 32-bit faces-Yes mode this function issues the moves from the RISC
 *       and runs no MOP. On the other 4-row modes it runs the bank0 MOP that init programmed.
 * @note On the unpack thread, @ref _llk_unpack_set_srcB_dummy_valid_ (T0) must set a dummy SrcB dvalid, since the MOVD2B reads here stall on SrcB validity.
 */
template <bool TRANSPOSE_OF_FACES, bool EN_32BIT_DEST, bool HOLD_SRCB = false, bool USE_SETRWC = false>
inline void _llk_math_transpose_dest_(const std::uint32_t tile_idx)
{
    if constexpr (USE_SETRWC)
    {
        const std::uint32_t dst_row =
            (tile_idx << ckernel::trisc::get_dest_tile_size_log2(DstTileShape::Tile32x32)) + ckernel::trisc::_get_dest_buffer_base_();
        TT_SETRWC(p_setrwc::CLR_NONE, 0, dst_row, p_setrwc::SET_D);
    }
    else
    {
        _set_dst_write_addr_<DstTileShape::Tile32x32>(tile_idx);
    }

    // Wait condition SRCB_VLD is required as MOVD2B doesn't automatically wait
    // for SrcB[MatrixUnit.SrcBBank].AllowedClient == SrcClient::MatrixUnit. MATH drains the
    // preceding math instructions so their source-bank release has landed before SRCB_VLD tests it.
    if constexpr (!HOLD_SRCB)
    {
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    }

    // The Quasar LLK CI jobs build the eight-row arch; the four-row path is built by the emulator nightly.
    if constexpr (transpose_dest_issue_from_risc_mode<TRANSPOSE_OF_FACES, EN_32BIT_DEST>())
    {
        // Same transposes as the 8-row path, issued as F0, F1/F2 swap via replay, F3 as F0: the paired layout does not
        // fit one REPLAY here; then clear SrcB valid.
        for (std::uint32_t face = 0; face < 2; face++)
        {
            _llk_math_transpose_dest_emit_face_read_<true>(0, 0);
            TTI_REPLAY(TRANSPOSE_DEST_F0_WRITE_REPLAY_START, TRANSPOSE_DEST_FACE_BLOCK_LEN, 0, 0, 0, 0);
            if (face == 0)
            {
                TTI_REPLAY(0, TRANSPOSE_DEST_SWAP_REPLAY_LEN, 0, 0, 0, 0);
            }
        }
        TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
        _reset_counters_<p_setrwc::SET_ABD_F>();
    }
    else if constexpr (transpose_dest_8row_from_risc_mode() && !EN_32BIT_DEST)
    {
        _llk_math_transpose_dest_emit_16b_moves_<TRANSPOSE_OF_FACES>();
        if constexpr (!HOLD_SRCB)
        {
            TTI_CLEARDVALID(
                p_cleardvalid::CLR_SRCB_VLD,
                0 /*cleardvalid_S*/,
                0 /*dest_dvalid_reset*/,
                0 /*dest_dvalid_client_bank_reset*/,
                0 /*dest_pulse_last*/,
                0 /*reset*/);
        }
    }
    else if constexpr (transpose_dest_8row_from_risc_mode() && EN_32BIT_DEST && !TRANSPOSE_OF_FACES)
    {
        // F0/F1, then F2/F3: each pair reads both faces into SrcB before writing them back, at fixed Dest rows through ADDR_MOD_2, so no counter moves.
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 0 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 16 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 0 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 16 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 32 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 48 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 32 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 48 /*dest_row_base*/);
        if constexpr (!HOLD_SRCB)
        {
            TTI_CLEARDVALID(
                p_cleardvalid::CLR_SRCB_VLD,
                0 /*cleardvalid_S*/,
                0 /*dest_dvalid_reset*/,
                0 /*dest_dvalid_client_bank_reset*/,
                0 /*dest_pulse_last*/,
                0 /*reset*/);
        }
    }
    else if constexpr (transpose_dest_8row_from_risc_mode() && EN_32BIT_DEST && TRANSPOSE_OF_FACES)
    {
        // Pair A {F0, F3} identity write-back, then Pair B {F1, F2} swapped: each pair reads both faces into SrcB before writing them back, at fixed Dest
        // rows through ADDR_MOD_2, so no counter moves.
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 0 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 48 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 0 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 48 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 16 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_read_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 32 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(32 /*srcb_row_base*/, 16 /*dest_row_base*/);
        _llk_math_transpose_dest_emit_face_write_<EN_32BIT_DEST>(0 /*srcb_row_base*/, 32 /*dest_row_base*/);
        if constexpr (!HOLD_SRCB)
        {
            TTI_CLEARDVALID(
                p_cleardvalid::CLR_SRCB_VLD,
                0 /*cleardvalid_S*/,
                0 /*dest_dvalid_reset*/,
                0 /*dest_dvalid_client_bank_reset*/,
                0 /*dest_pulse_last*/,
                0 /*reset*/);
        }
    }
    else
    {
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        _reset_counters_<p_setrwc::SET_ABD_F>();
    }
}
