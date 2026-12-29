// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cpack_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::trisc;

/**
 * @brief Configures packer ReLU (mode and threshold) for the selected packer only.
 *
 * Programs RELU_MODE and RELU_THRESHOLD via THCON_PACKER*_REG3_*_RMW (cfg_defines.h).
 * Quasar layout (see tt_llk_quasar/common/inc/cfg_defines.h):
 *   - RELU_MODE: NO_RELU, ZERO_RELU, MIN_THRESHOLD_RELU, MAX_THRESHOLD_RELU.
 *   - RELU_THRESHOLD: separate 32-bit register. Format depends on pack input: FP16 path expects 16-bit
 *     threshold in low 16 bits; FP32 path expects BF16/FP16 threshold in high 16 bits.
 *
 * @tparam PACK_SEL: Which packer to configure, values = <p_pacr::PACK0/PACK1>
 * @tparam EN_32BIT_DEST: Set to true when datums in the dst register are 32-bit, values = <true/false>
 * @param relu_config: ReLU config (mode + threshold). Default ReluConfig::none() = no ReLU.
 */
template <std::uint32_t PACK_SEL, bool EN_32BIT_DEST>
inline void _llk_pack_relu_config_(const ckernel::ReluConfig& relu_config = ckernel::ReluConfig::none())
{
    static_assert((PACK_SEL == p_pacr::PACK0) || (PACK_SEL == p_pacr::PACK1), "PACK_SEL can only be set to p_pacr::PACK0/PACK1");

    // Select register constants for the chosen packer (PACK0 or PACK1). Avoiding branching and duplicated code.
    constexpr std::uint32_t packer_relu_mode_mask = (PACK_SEL == p_pacr::PACK0) ? THCON_PACKER0_REG3_RELU_MODE_MASK : THCON_PACKER1_REG3_RELU_MODE_MASK;
    constexpr std::uint32_t packer_relu_threshold_mask =
        (PACK_SEL == p_pacr::PACK0) ? THCON_PACKER0_REG3_RELU_THRESHOLD_MASK : THCON_PACKER1_REG3_RELU_THRESHOLD_MASK;

    // Apply packer-specific masks and extract mode and threshold.
    const std::uint32_t mode = static_cast<std::uint32_t>(relu_config.get_mode()) & packer_relu_mode_mask;
    std::uint32_t threshold  = static_cast<std::uint32_t>(relu_config.get_threshold()) & packer_relu_threshold_mask;

    // FP32 path: 32-bit register holds float; threshold in high 16 bits must shift left by 16 bits.
    // FP16 path: HW compares 16-bit values; threshold in low 16 bits.
    threshold = EN_32BIT_DEST ? (threshold << 16) : threshold;

    // Branch on PACK_SEL since each *_RMW macro expands to (addr, shamt, mask); a ternary would see a comma expression
    // and not a single value, so we must call cfg_rmw with the correct macro per packer.
    if constexpr (PACK_SEL == p_pacr::PACK0)
    {
        cfg_rmw(THCON_PACKER0_REG3_RELU_MODE_RMW, mode);
        cfg_rmw(THCON_PACKER0_REG3_RELU_THRESHOLD_RMW, threshold);
    }
    else
    {
        cfg_rmw(THCON_PACKER1_REG3_RELU_MODE_RMW, mode);
        cfg_rmw(THCON_PACKER1_REG3_RELU_THRESHOLD_RMW, threshold);
    }
}

/**
 * @brief Enables or disables packer L1 accumulation for the selected packer.
 *
 * @tparam PACK_SEL: Packer to configure, values = <p_pacr::PACK0/PACK1>
 * @param l1_acc_en: True to enable L1 accumulation, false to disable.
 */
template <std::uint32_t PACK_SEL>
inline void _llk_pack_set_l1_acc_(const bool l1_acc_en)
{
    if constexpr (PACK_SEL == p_pacr::PACK0)
    {
        cfg_rmw(THCON_PACKER0_REG0_L1_ACC_RMW, l1_acc_en);
    }
    else
    {
        cfg_rmw(THCON_PACKER1_REG0_L1_ACC_RMW, l1_acc_en);
    }
}

/**
 * @brief Programs the packer input data format (THCON) for the selected packer and the packer ReLU (mode and threshold).
 *
 * L1 output encoding is not programmed here: it lives in buffer descriptors, which op inits
 * program via the engine's fixed id (see ckernel_buf_desc.h).
 *
 * PACK1 instructions require autoloop setup: use _llk_pack_srcs_config_ / _llk_pack_srcs_ in
 * llk_srcs.h — do not drive Packer 1 via the llk_pack.h MOP APIs.
 *
 * @tparam PACK_SEL: Packer to configure, values = <p_pacr::PACK0/PACK1> (PACK0 = math dest -> L1, PACK1 = SrcS -> L1)
 * @tparam EN_32BIT_DEST: Dest register 32-bit/16-bit mode, values = <true/false>
 * @param pack_src_format: Packer input (dest register) data format.
 * @param relu_config: ReLU config (mode + threshold).
 */
template <std::uint32_t PACK_SEL, bool EN_32BIT_DEST>
inline void _llk_pack_hw_configure_(const DataFormat pack_src_format, const ckernel::ReluConfig& relu_config)
{
    static_assert((PACK_SEL == p_pacr::PACK0) || (PACK_SEL == p_pacr::PACK1), "PACK_SEL can only be set to p_pacr::PACK0/PACK1");

    // RT: make defines to aggregate the packer input format address, to make the below a single function
    // Program math destination register format
    if constexpr (PACK_SEL == p_pacr::PACK0)
    {
        cfg_rmw(THCON_PACKER0_REG0_IN_DATA_FORMAT_RMW, static_cast<std::uint8_t>(pack_src_format));
    }
    else
    {
        cfg_rmw(THCON_PACKER1_REG0_IN_DATA_FORMAT_RMW, static_cast<std::uint8_t>(pack_src_format));
    }
    _llk_pack_relu_config_<PACK_SEL, EN_32BIT_DEST>(relu_config);
    _llk_pack_set_l1_acc_<PACK_SEL>(false /*l1_acc_en*/);
}

/**
 * Quasar pack dynamic input format: reprograms only THCON `PACKER*_REG0_IN_DATA_FORMAT`.
 * L1 output encoding stays in the buffer descriptor; `pack_dst_format` is the BD/L1 DataFormat
 * and is not written to packer config here.
 *
 * @tparam PACK_SEL           Packer to update (p_pacr::PACK0 or p_pacr::PACK1).
 * @param pack_src_format     IN_DATA_FORMAT register value to program (packer gasket input).
 * @param pack_dst_format     BD/L1 output DataFormat (used only for the conversion check).
 */
template <std::uint32_t PACK_SEL>
inline void _llk_pack_reconfig_data_format_(const std::uint32_t pack_src_format, const std::uint32_t pack_dst_format)
{
    static_assert((PACK_SEL == p_pacr::PACK0) || (PACK_SEL == p_pacr::PACK1), "PACK_SEL can only be set to p_pacr::PACK0/PACK1");

    LLK_ASSERT(
        ckernel::pack::is_quasar_pack_reconfig_pair_supported(pack_src_format, pack_dst_format),
        "Unsupported Quasar packer IN_DATA_FORMAT for this dest register and L1 format.");

    const auto in_fmt = static_cast<std::uint8_t>(pack_src_format);

    // No STALLWAIT needed: THCON_PACKER<N>_REG0_IN_DATA_FORMAT is a shadow register on Quasar.
    if constexpr (PACK_SEL == p_pacr::PACK0)
    {
        cfg_rmw(THCON_PACKER0_REG0_IN_DATA_FORMAT_RMW, in_fmt);
    }
    else
    {
        cfg_rmw(THCON_PACKER1_REG0_IN_DATA_FORMAT_RMW, in_fmt);
    }
}

/**
 * @brief Clears the dest register data valid after Packer 0 finishes packing and zeroes the dest bank(s) it used.
 *
 * Uses ADDR_MOD_0 from the math thread, but since ZEROACC here only does CLR_HALF or CLR_ALL mode the
 * addr_mod should not matter; it is the duty of the math operation to clear the counters set by addrmods
 * before using the cleared bank. This function uses the dest data-valid client synchronization scheme and
 * updates the dest register address offset accordingly. Only one sync scheme may be used at a time (data
 * valids or semaphores), so do not mix this with the semaphore variant @ref _llk_pack_dest_semaphore_section_done_.
 *
 * @tparam DST: Destination register buffering mode, values = <DstSync::SyncHalf/DstSync::SyncFull>
 * @tparam EN_32BIT_DEST: True if the math destination register is set to 32-bit mode, values = <true/false>
 */
template <DstSync DST, bool EN_32BIT_DEST>
inline void _llk_pack_dest_dvalid_section_done_()
{
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::WAIT_SFPU, p_stall::PACK);

    constexpr std::uint32_t ZEROACC_CLR_MODE = (DST == DstSync::SyncHalf) ? p_zeroacc::CLR_HALF : p_zeroacc::CLR_ALL;
    if constexpr (DST == DstSync::SyncFull)
    {
        TTI_ZEROACC(ZEROACC_CLR_MODE, EN_32BIT_DEST, 0, ADDR_MOD_0, 0);
    }
    else
    {
        TT_ZEROACC(ZEROACC_CLR_MODE, EN_32BIT_DEST, 0, ADDR_MOD_0, ckernel::pack::clear_dest_bank_id);
    }
    TTI_CLEARDVALID(0, 0, 0, 0, p_cleardvalid::PACK, 0);
    if constexpr (DST == DstSync::SyncFull)
    {
        // For DstSync::SyncFull issue a CLEARDVALID instruction for dest bank1 as well in order to use full dest register
        // Reset dest bank id to 0 for the given dest client to ensure SyncFull starts from bank0
        TTI_CLEARDVALID(0, 0, 0, p_cleardvalid::PACK, p_cleardvalid::PACK, 0);
    }

    if constexpr (DST == DstSync::SyncHalf)
    {
        ckernel::pack::_update_clear_dest_bank_id_();
    }
}

/**
 * @brief Configures Packer 0 edge-mask programming for reduce operations.
 *
 * @tparam REDUCE_DIMENSION: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc.
 * @note On the unpack thread, pair with @ref _llk_unpack_reduce_init_ (T0); on the math thread, pair with @ref _llk_math_reduce_init_ (T1).
 * @note Call @ref _llk_pack_reduce_mask_clear_ to restore the default pass-through masks.
 * @note Only 32x32 tiles drop the faces outside the result. Smaller tiles with a second face along the reduced
 *       dimension still pack it as it is in Dst (https://github.com/tenstorrent/tt-metal/issues/69850).
 */
template <ReduceDim REDUCE_DIMENSION>
inline void _llk_pack_reduce_mask_config_(const TensorShape& tensor_shape)
{
    cfg_rmw(THCON_PACKER0_REG1_EDGE_MASK_MODE_RMW, ckernel::pack::EDGE_MASK_MODE_ZERO);

    // This register specifies which datums will not have the mask applied
    // The register is 16 bits, each bit corresponds to a datum in the 1x16 row in dest
    cfg_rmw(THCON_PACKER0_REG1_EDGE_MASK0_RMW, ckernel::pack::EDGE_MASK_ROW_DATUMS_ALL);
    // TODO: (RT) Clean this up using pack edge struct to match addresses
    //  Make it unified
    if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW)
    {
        cfg_rmw(THCON_PACKER0_REG1_EDGE_MASK1_RMW, ckernel::pack::EDGE_MASK_ROW_DATUMS_EXCEPT_0);

        // The registers below are 32 bits each, each 2 bits correspond to a row in a face
        // each 2 bits specify the mask that will be applied (there are 4 masks possible)
        cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE0_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_1);
        cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE1_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_1);
        cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE2_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_1);
        cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE3_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_1);
    }
    else
    {
        if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_COL)
        {
            cfg_rmw(THCON_PACKER0_REG1_EDGE_MASK1_RMW, ckernel::pack::EDGE_MASK_ROW_DATUMS_NONE);
        }
        else
        {
            cfg_rmw(THCON_PACKER0_REG1_EDGE_MASK1_RMW, ckernel::pack::EDGE_MASK_ROW_DATUMS_EXCEPT_0);
        }

        if (tensor_shape.face_r_dim < FACE_R_DIM)
        {
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE0_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_ROW8_MASK_1);
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE1_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_ROW8_MASK_1);
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE2_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_ROW8_MASK_1);
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE3_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_ROW8_MASK_1);
        }
        else
        {
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE0_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_MASK_1);
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE1_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_MASK_1);
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE2_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_MASK_1);
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE3_RMW, ckernel::pack::EDGE_MASK_FACE_ROW0_MASK_1);
        }
    }

    // The result holds only faces 0 and 2 (row), 0 and 1 (column) or 0 (scalar).
    // Mask 0 (all datums, set above) drops every datum of the other faces, whatever is left in Dst there.
    // Only 32x32 tiles are handled: smaller tiles number their faces differently and still leak
    // (https://github.com/tenstorrent/tt-metal/issues/69850).
    if (tensor_shape.total_num_faces() == NUM_FACES && tensor_shape.face_r_dim == FACE_R_DIM)
    {
        cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE3_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
        if constexpr (REDUCE_DIMENSION != ReduceDim::REDUCE_COL)
        {
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE1_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
        }
        if constexpr (REDUCE_DIMENSION != ReduceDim::REDUCE_ROW)
        {
            cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE2_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
        }
    }
}

/**
 * @brief Restores the default Packer 0 edge masks (pass-through) after a reduce operation.
 *
 * @note Pairs with @ref _llk_pack_reduce_mask_config_.
 */
inline void _llk_pack_reduce_mask_clear_()
{
    // Edge mask mode is disabled
    cfg_rmw(THCON_PACKER0_REG1_EDGE_MASK0_RMW, ckernel::pack::EDGE_MASK_ROW_DATUMS_NONE);

    // All packer faces are set to point to Mask0, which preserves all datums
    cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE0_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
    cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE1_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
    cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE2_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
    cfg_rmw(THCON_PACKER0_REG2_EDGE_MASK_SELECT_FACE3_RMW, ckernel::pack::EDGE_MASK_FACE_ALL_ROWS_MASK_0);
}

/**
 * @brief No-op pack: one PACR_STRIDE on Packer 0 with every row masked and stores off, so nothing is written to L1.
 *
 * It is a real packer TDMA op: callers use it to order a tile push after its wait on a buffer that is not packed
 * (TEN-4746). The Dest valid bits are preserved for a later real pack, and the strided-pack config is restored to
 * pass-through afterwards so a following pack-untilize (also PACR_STRIDE) is unaffected.
 *
 * @note Zeroes Packer 0's source and destination tile / face / row counters, as the pack inits do.
 * @note Suppressing the store does not suppress the descriptor fetch: Packer 0's buffer descriptor entry must be
 * programmed, so a pack init must have run on this thread.
 */
inline void _llk_pack_nop_()
{
    // No-write + mask every row so the PACR_STRIDE below stores nothing to L1.
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 1);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0xF);

    // PACR_STRIDE reads Dest at the source tile counter, which an earlier pack can leave anywhere (PACR_UNTILIZE
    // advances it and resets only the face counter, #66474). Zero the counters so the read stays in Dest. This
    // leaves them as the pack inits do, so the next pack sees init state.
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);

    // Absolute src/dst index 0, no increment, Packer0, ClrDatValid=0 (must not clear DEST valids). Arg 6 names a
    // bd_table entry. NO_WRITE suppresses the store but NOT the descriptor fetch: the entry is still read and its
    // tile size validated, so it must be programmed. Use this thread's own pack-partition entry.
    TT_PACR_STRIDE(0, 0, 0, 0, 0, ckernel::trisc::BFD_ID_PACK0, 0 /*Packer0*/, 0 /*ClrDatValid*/);

    // Restore pass-through so a later real pack-untilize (PACR_STRIDE) is unaffected.
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_RMW, 0);
}

/**
 * All the following functions are added to enable Math <-> Pack synchronization
 * on destination register due to dest dvalid issue:
 * The following functions should be removed once the above issue is resolved
 */

/**
 * @brief Stalls the packer until the math thread has produced data to pack.
 */
inline void _llk_packer_wait_for_math_done_()
{
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC, p_stall::STALL_ON_ZERO, 0, semaphore::t6_sem(semaphore::MATH_PACK));
}

/**
 * @brief Signals the MATH_PACK semaphore (decrements it via SEMGET) to release the math thread to write again.
 *
 * @tparam WaitRes: p_stall resource mask to stall on before signalling; default p_stall::NOTHING issues no stall.
 */
template <std::uint32_t WaitRes = p_stall::NOTHING>
inline void _llk_packer_set_math_semaphore_()
{
    t6_semaphore_get<WaitRes>(semaphore::MATH_PACK); // Indicate that packer is done and header is written into L1
}

/**
 * @brief Finishes a dest section: waits for pack, clears the dest section, and signals math it is ready to reuse.
 *
 * Uses the semaphore math <-> pack synchronization scheme (the alternative to @ref _llk_pack_dest_dvalid_section_done_).
 *
 * @tparam PACK_SEL: Packer to configure, values = <p_pacr::PACK0/PACK1>
 * @tparam DST: Destination register buffering mode, values = <DstSync::SyncHalf/DstSync::SyncFull>
 * @tparam EN_32BIT_DEST: True if the math destination register is set to 32-bit mode, values = <true/false>
 * @note Call @ref _llk_tile_regs_return_ first if this section is on loan.
 * @note Kept noinline to save TRISC2 .text space.
 */
template <std::uint32_t PACK_SEL, DstSync DST, bool EN_32BIT_DEST>
NOINLINE void _llk_pack_dest_semaphore_section_done_()
{
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::NOTHING, p_stall::PACK); // wait for pack to finish

    // ZEROACC with CLR_ALL or CLR_HALF ignores addr_mod so ADDR_MOD_0 is just a placeholder
    if constexpr (DST == DstSync::SyncFull)
    {
        TTI_ZEROACC(p_zeroacc::CLR_ALL, EN_32BIT_DEST, 0, ADDR_MOD_0, 0);
    }
    else
    {
        static_assert(DST == DstSync::SyncHalf);
        TT_ZEROACC(p_zeroacc::CLR_HALF, EN_32BIT_DEST, 0, ADDR_MOD_0, dest_register_offset != 0);
    }

    // Tell math that it can write again
    _llk_packer_set_math_semaphore_();

    if constexpr (DST == DstSync::SyncHalf)
    {
        _update_dest_register_offset_<EN_32BIT_DEST>();
        _set_packer_dest_registers_<PACK_SEL, DST>();
    }
}

/**
 * @brief Reset the pack thread's dest-bank tracking to bank 0 at the start of a program.
 *
 * @tparam PACK_SEL: Packer to configure, values = <p_pacr::PACK0/PACK1>
 * @tparam DST: Destination register buffering mode, values = <DstSync::SyncHalf/DstSync::SyncFull>
 * @note Pair with @ref _llk_math_pack_sync_init_ (T1); call once per program before the first pack.
 */
template <std::uint32_t PACK_SEL, DstSync DST>
inline void _llk_pack_dest_init_()
{
    _reset_dest_register_offset_();
    _set_packer_dest_registers_<PACK_SEL, DST>();
}
