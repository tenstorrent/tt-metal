// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_mutex_guard.h"
#include "ckernel_ops.h"
#include "cpack_common.h"
#include "llk_defs.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::packer;

/**
 * @brief Stall the packer until the math thread has produced data to pack.
 *
 * Waits on the MATH_PACK semaphore so the packer does not run ahead of the math result.
 */
// wait until math is done and has produced something to pack
inline void _llk_packer_wait_for_math_done_()
{
    // The mask must cover STALL_SYNC as well as STALL_TDMA: the Wait Gate only blocks classes named in it, so with a
    // TDMA-only mask the Sync-class ATGETM of a mutexed _llk_pack_ slips past this unmet wait and takes
    // mutex::THREAD2_ADC, the SETADC behind it blocks head-of-line, and the ATRELM is stranded behind that. The packer
    // then waits on MATH_PACK holding the mutex the unpack thread needs every iteration: deadlock. Naming the Sync
    // class costs nothing when unmutexed.
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
}

/**
 * @brief Signal the MATH_PACK semaphore (decrement via SEMGET) to release the math thread.
 *
 * Tells math it may overwrite the destination register again now that the packer has consumed it.
 *
 * @tparam WaitRes: p_stall resource mask to stall on before signalling (e.g. p_stall::NONE, p_stall::PACK); default p_stall::NONE issues no stall.
 */
// Tell math that it can write again
template <std::uint32_t WaitRes = p_stall::NONE>
inline void _llk_packer_set_math_semaphore_()
{
    t6_semaphore_get<WaitRes>(semaphore::MATH_PACK); // Indicate that packer is done and header is written into L1
}

inline void llk_pack_pre_dst_write();

// The early offset write is one RMWCIB of the offset's second byte: a WRCFG holds the config unit the other threads share for two
// cycles, which delays a math re-init in the same window (a moe gate combine). Fast untilize moves the GPR offsets.
static_assert((DEST_REGISTER_HALF_SIZE & 0xff) == 0 && (DEST_REGISTER_HALF_SIZE >> 8) <= 0xf, "the DEST half offset is in bits 8-11");
constexpr std::uint32_t PACK_DEST_OFFSET_B1_MASK = 0xf;

// ttsim does not model the cfg read of RMWCIB on the offset register and aborts there: it writes the offset from the GPRs.
#if defined(TT_METAL_TTSIM)
inline constexpr bool llk_pack_offset_rmw_modeled = false;
#else
inline constexpr bool llk_pack_offset_rmw_modeled = true;
#endif

// One SyncHalf release with the half known at compile time: the ZEROACC and WRCFG words are fixed, so the RISC computes none.
template <bool is_fp32_dest_acc_en, bool clear_dest, std::uint32_t half, bool offset_first, bool offset_nops, bool pre = false, bool offset_by_gpr = true>
inline void _llk_pack_dest_half_done_()
{
    constexpr std::uint32_t next_half_gpr = half ? p_gpr_pack::DEST_OFFSET_LO : p_gpr_pack::DEST_OFFSET_HI;
    if constexpr (offset_first && !offset_by_gpr)
    {
        TTI_RMWCIB1(PACK_DEST_OFFSET_B1_MASK, half ? 0 : DEST_REGISTER_HALF_SIZE >> 8, DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
    }
    else if constexpr (offset_first)
    {
        TTI_WRCFG(next_half_gpr, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
    }
    if constexpr (offset_first)
    {
        if constexpr (pre)
        {
            llk_pack_pre_dst_write();
        }
    }
    if constexpr (clear_dest)
    {
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
        TTI_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_1, half);
        _llk_packer_set_math_semaphore_<p_stall::NONE>();
    }
    else
    {
        _llk_packer_set_math_semaphore_<p_stall::PACK>();
    }
    if constexpr (!offset_first)
    {
        TTI_WRCFG(next_half_gpr, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
        if constexpr (offset_nops)
        {
            TTI_DMANOP;
            TTI_DMANOP;
        }
    }
}

/**
 * @brief Finish a destination-register section: wait for pack, optionally clear dest, and release math.
 *
 * Waits until the pack completes, then signals the MATH_PACK semaphore. If clear_dest is true,
 * first zeroes the just-packed dest region (all of dest for SyncFull, the active half for SyncHalf).
 * For SyncHalf it also flips the dest-offset id and re-selects the packer dest registers so the
 * next half can be packed.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @tparam clear_dest: Clear on release (default). If false, MATH must clear after acquiring each section.
 */
// Wait for all writes to complete in L1 (header + data)
// Tell math it can write again
// Clear dest only when clear_dest is true
template <DstSync Dst, bool is_fp32_dest_acc_en, bool clear_dest = true, std::uint32_t words = 0>
inline void _llk_pack_dest_section_done_()
{
    constexpr bool offset_nops = (words & 1) == 0;
    constexpr bool by_branch   = (words & 2) != 0;
    // words bit 2: main's release whatever the kernel's traits (fast tilize, whose uninit waits on the last tilize MOP).
    constexpr bool main_order  = (words & 4) != 0;
    // words bit 3: the release keeps the early next-half offset (tilize_block passes it). Where pack_release_after_push is set
    // (compute API, pack API shim) every other half-sync release keeps main's order; where it is not (direct LLK calls) the
    // early offset applies.
    constexpr bool after_pacr  = (words & 8) != 0 || !pack_release_after_push<Dst>;
    // The packer takes the DEST offset when it accepts a PACR, so the next half's offset goes ahead of the drain wait, except with
    // fp32 DEST and an unpack to DEST, or an unpack-bound matmul (llk_pack_late_start), where the earlier pack start contends
    // with the unpackers for L1; a pack-bound matmul takes it there too. Kernels whose math waits on the release keep main's order
    // (pack_main_release).
    constexpr bool pack_bound   = ckernel::packer::llk_pack_matmul_pack_bound<static_cast<std::uint32_t>(Dst)>();
    constexpr bool offset_first = Dst == DstSync::SyncHalf && !pack_size_mode<Dst> && !main_order && after_pacr && !ckernel::packer::llk_pack_main_release<static_cast<std::uint32_t>(Dst)>() &&
                                  (pack_bound || !((is_fp32_dest_acc_en && pack_reconfig_u2d<Dst>) ||
                                                   ckernel::packer::llk_pack_late_start<static_cast<std::uint32_t>(Dst)>(is_fp32_dest_acc_en) ||
                                                   ckernel::packer::llk_pack_copy<static_cast<std::uint32_t>(Dst)>(is_fp32_dest_acc_en)));
    constexpr bool offset_by_gpr = pack_fast_untilize_linked<Dst> || !llk_pack_offset_rmw_modeled;
    if constexpr (Dst == DstSync::SyncHalf && by_branch)
    {
        if (dest_offset_id == 0)
        {
            _llk_pack_dest_half_done_<
                is_fp32_dest_acc_en,
                clear_dest,
                0,
                offset_first,
                offset_nops,
                !is_fp32_dest_acc_en && ckernel::packer::llk_pack_pre_dst_sync<Dst>(),
                offset_by_gpr>();
        }
        else
        {
            _llk_pack_dest_half_done_<
                is_fp32_dest_acc_en,
                clear_dest,
                1,
                offset_first,
                offset_nops,
                !is_fp32_dest_acc_en && ckernel::packer::llk_pack_pre_dst_sync<Dst>(),
                offset_by_gpr>();
        }
        flip_packer_dest_offset_id();
    }
    else if constexpr (offset_first)
    {
        const std::uint32_t done_half = dest_offset_id % 2;
        flip_packer_dest_offset_id();
        // Arithmetic pick of the next half's offset: a branch on the parity here lets GCC duplicate the loop body per half
        if constexpr (offset_by_gpr)
        {
            TT_WRCFG(
                p_gpr_pack::DEST_OFFSET_HI - (p_gpr_pack::DEST_OFFSET_HI - p_gpr_pack::DEST_OFFSET_LO) * done_half,
                p_cfg::WRCFG_32b,
                DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
        }
        else
        {
            TT_RMWCIB1(PACK_DEST_OFFSET_B1_MASK, (DEST_REGISTER_HALF_SIZE >> 8) * (1 - done_half), DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
        }
        if constexpr (!is_fp32_dest_acc_en && ckernel::packer::llk_pack_pre_dst_sync<Dst>())
        {
            llk_pack_pre_dst_write();
        }
        if constexpr (clear_dest)
        {
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
            TT_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_1, done_half);
            _llk_packer_set_math_semaphore_<p_stall::NONE>();
        }
        else
        {
            _llk_packer_set_math_semaphore_<p_stall::PACK>();
        }
    }
    else if constexpr (Dst == DstSync::SyncHalf && !offset_nops)
    {
        if constexpr (clear_dest)
        {
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK);
            TT_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_1, dest_offset_id % 2);
            _llk_packer_set_math_semaphore_<p_stall::NONE>();
        }
        else
        {
            _llk_packer_set_math_semaphore_<p_stall::PACK>();
        }
        flip_packer_dest_offset_id();
        TT_WRCFG(get_packer_dest_offset_index(), p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
    }
    else
    {
        if constexpr (clear_dest)
        {
            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK); // wait for pack to finish

            if constexpr (Dst == DstSync::SyncFull)
            {
                TTI_ZEROACC(p_zeroacc::CLR_ALL, is_fp32_dest_acc_en, 0, ADDR_MOD_1, 0);
            }
            else
            {
                static_assert(Dst == DstSync::SyncHalf);
                TT_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_1, dest_offset_id % 2);
            }

            // Tell math that it can write again
            _llk_packer_set_math_semaphore_<p_stall::NONE>();
        }
        else
        {
            // Without ZEROACC, block SEMGET itself until PACK has finished reading DST.
            _llk_packer_set_math_semaphore_<p_stall::PACK>();
        }

        if constexpr (Dst == DstSync::SyncHalf)
        {
            flip_packer_dest_offset_id();
            select_packer_dest_registers<Dst>();
        }
    }
}

// The same release for the forms beyond main's signature, under a name no kernel renames: a kernel may wrap
// _llk_pack_dest_section_done_ with main's two template arguments (hybrid_llk_shims.hpp).
template <DstSync Dst, bool is_fp32_dest_acc_en, bool clear_dest, std::uint32_t words>
inline void _llk_pack_dest_section_done_ext_()
{
    _llk_pack_dest_section_done_<Dst, is_fp32_dest_acc_en, clear_dest, words>();
}
/**
 * @brief Initialize the packer destination-offset GPRs and select the dest registers.
 *
 * Programs the low/high dest-offset GPRs for row-major order and selects the packer destination
 * registers for the chosen sync mode.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 */
template <DstSync Dst>
inline void _llk_init_packer_dest_offset_registers_()
{
    TTI_STALLWAIT(p_stall::STALL_TDMA | p_stall::STALL_THCON, p_stall::PACK); // wait for pack to finish

    // RowMajor order
    TTI_SETDMAREG(0, 0x00, 0, LO_16(p_gpr_pack::DEST_OFFSET_LO + 0));
    TTI_SETDMAREG(0, DEST_REGISTER_HALF_SIZE + 0x00, 0, LO_16(p_gpr_pack::DEST_OFFSET_HI + 0));

    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    select_packer_dest_registers<Dst>();
}

/**
 * @brief Initialize packer destination state, at kernel start or as a per-block re-init.
 *
 * Resets the dest-offset id, programs the packer dest-offset registers, initializes the packer address
 * counter, and resets the tile dest pointer. Everything it issues is a Tensix instruction ordered behind
 * the packer by the in-stream wait in @ref _llk_init_packer_dest_offset_registers_.
 *
 * @note Does not drain this RISC (no tensix_sync). A RISC MMIO packer-config write that must follow a
 *       pack still in flight needs its own drain; @ref _llk_pack_hw_configure_ provides one.
 * @note Pair with @ref _llk_math_pack_sync_init_ on the math thread, which re-seeds the MATH_PACK handshake.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @ref _llk_init_packer_dest_offset_registers_ performs the dest-offset register setup.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_dest_init_()
{
    reset_dest_offset_id();
    _llk_init_packer_dest_offset_registers_<Dst>();
    packer_addr_counter_init();
    pack_sync_tile_dst_ptr = 0;
}

/**
 * @brief Select which destination-register tile the packer reads from.
 *
 * Sets the packer CH0 W counter to tile_index, which addresses the tile within the destination
 * register that subsequent PACR instructions pack out.
 *
 * @tparam mutex_ADC: When true, serialize the SETADC issue against mutex::THREAD2_ADC. Needed only when
 *         another thread borrows the pack thread's ADCs; forwarded from @ref _llk_pack_.
 * @param tile_index: Index of the source tile in the destination register.
 */
template <bool mutex_ADC = false>
inline void set_dst_write_addr(const std::uint32_t tile_index)
{
    T6MutexLockGuard<mutex_ADC> guard(mutex::THREAD2_ADC);
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, tile_index);
}

// The predicted next destination and its tile 0, issued ahead of the release's drain wait so they run inside the packer drain.
// The section's PACRs have all issued and each latched its address when it started, as for back-to-back per-tile packs.
inline void llk_pack_pre_dst_write()
{
    const std::uint32_t next = ckernel::packer::pack_pre_next;
    if (next != 0 && (next & ckernel::packer::LLK_PACK_PRE_WRITTEN) == 0)
    {
        ckernel::packer::program_packer_destination_t<false, true>(next);
        set_dst_write_addr(0);
        ckernel::packer::pack_pre_next = next | ckernel::packer::LLK_PACK_PRE_WRITTEN;
    }
}

/**
 * @brief Configure the packer relu mode and threshold.
 *
 * Writes the relu mode and threshold carried by the config to the STACC_RELU config register.
 *
 * @param relu_config: Relu configuration supplying the mode and threshold to apply.
 */
TT_ALWAYS_INLINE void _llk_pack_relu_config_(const ckernel::ReluConfig& relu_config)
{
    const std::uint32_t mode = static_cast<std::uint32_t>(relu_config.get_mode());
    const std::uint32_t val  = (relu_config.get_threshold() << STACC_RELU_ReluThreshold_SHAMT) | (mode << STACC_RELU_ApplyRelu_SHAMT);

    // STACC_RELU shares this cfg word with ALU_ACC_CTRL_Zero_Flag_disabled_src/dst (bits 0-1, owned by the
    // MATH/UNPACK threads). A whole-word WRCFG_32b would clobber those bits, so use a masked RMW under
    // mutex::REG_RMW -- matching how configure_pack programs relu.
    static_assert(STACC_RELU_ApplyRelu_ADDR32 == STACC_RELU_ReluThreshold_ADDR32, "STACC_RELU ApplyRelu and ReluThreshold must share ADDR32 for combined RMW");
    constexpr std::uint32_t hw_relu_mask = STACC_RELU_ApplyRelu_MASK | STACC_RELU_ReluThreshold_MASK;

    // Only the packer needs draining: RMWCIB takes the data as an immediate (no GPR), so there is no
    // SETDMAREG->WRCFG producer to fence -- the THCON wait the old whole-word path used is no longer needed.
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    t6_mutex_acquire(mutex::REG_RMW);
    cfg_reg_rmw_tensix<STACC_RELU_ApplyRelu_ADDR32, 0, hw_relu_mask>(val);
    t6_mutex_release(mutex::REG_RMW);
}

/**
 * @brief Enable or disable packer L1 accumulation.
 *
 * @param enable: Non-zero to accumulate packed output into existing L1 data, zero to overwrite.
 */
template <bool size = false>
inline void _llk_pack_reconfig_l1_acc_(const std::uint32_t enable)
{
    reconfigure_packer_l1_acc<size>(enable);
}

/**
 * @brief Configure the packer face, row, and edge masks for a reduce output.
 *
 * Programs PCK_EDGE_OFFSET_SEC0/SEC1 masks and TILE_ROW_SET_MAPPING_1 so that only the reduced
 * datums survive: for row reduce a single column per row, for col reduce only the first row, and for
 * scalar reduce a single datum. Default tiled packing selects the row mask per face through
 * TILE_FACE_SET_MAPPING_0; Blackhole has one packer, so the packer selectors cannot select faces.
 *
 * @tparam dim: Reduction dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam pack_mode: Packing layout, values = <Default/Untilize>
 * @param tensor_shape: Output face dimensions and face grid.
 * @note Untilize retains its existing row-mask configuration; face selection below is for Default only.
 * @note Pairs with @ref _llk_math_reduce_ on the math thread, whose reduced output these masks gate.
 * @note Call @ref _llk_pack_reduce_mask_clear_ to restore the default pass-through masks.
 */
template <ReduceDim dim, PackMode pack_mode = PackMode::Default>
inline void _llk_pack_reduce_mask_config_(const TensorShape& tensor_shape = DEFAULT_TENSOR_SHAPE)
{
    ckernel::packer::pck_edge_offset_u pack_edge_offset = {.val = 0};

    // We initialize PCK_EDGE_OFFSET_SEC0 mask to clear out all the datums in the row
    pack_edge_offset.f.mask             = 0x0;
    std::uint32_t row_set_mapping_1     = 0;
    std::uint32_t edge_offset_sec1_mask = 0;

    // The direct selector is used when face lookup is disabled (Untilize).
    pack_edge_offset.f.tile_row_set_select_pack0 = 1;

    if constexpr (dim == ReduceDim::REDUCE_ROW)
    {
        // PCK_EDGE_OFFSET_SEC1 mask will clear out all the datums in the row except the first one
        edge_offset_sec1_mask = 0x0001;
        if constexpr (pack_mode == PackMode::Untilize)
        {
            row_set_mapping_1 = 0x11111111; // each packer packs 1x32 row
        }
        else
        {
            // TILE_ROW_SET_MAPPING_1 configuration sets all rows to use PCK_EDGE_OFFSET_SEC1 mask
            row_set_mapping_1 = 0x55555555; // each packer packs 1x16 row
        }
    }
    else if constexpr (dim == ReduceDim::REDUCE_COL)
    {
        // PCK_EDGE_OFFSET_SEC1 mask will pass through all the datums in the row as they are
        edge_offset_sec1_mask = 0xffff;

        if constexpr (pack_mode == PackMode::Untilize)
        {
            row_set_mapping_1 = 0x00000005; // each packer packs 1x32 row
        }
        else
        {
            // TILE_ROW_SET_MAPPING_1 configuration sets only first row to use PCK_EDGE_OFFSET_SEC1 mask
            row_set_mapping_1 = 0x00000001; // each packer packs 1x16 row
        }
    }
    else if constexpr (dim == ReduceDim::REDUCE_SCALAR)
    {
        // PCK_EDGE_OFFSET_SEC1 mask will clear out all the datums in the row except the first one
        edge_offset_sec1_mask = 0x0001;
        // TILE_ROW_SET_MAPPING_1 configuration sets only first row to use PCK_EDGE_OFFSET_SEC1 mask
        row_set_mapping_1 = 0x00000001;
    }

    // Initialize TMP registers with values we need to write in CFG registers
    TTI_SETDMAREG(0, LOWER_HALFWORD(pack_edge_offset.val), 0, LO_16(p_gpr_pack::TMP0));
    TTI_SETDMAREG(0, UPPER_HALFWORD(pack_edge_offset.val), 0, HI_16(p_gpr_pack::TMP0));
    TTI_SETDMAREG(0, LOWER_HALFWORD(edge_offset_sec1_mask), 0, LO_16(p_gpr_pack::TMP_LO));
    TTI_SETDMAREG(0, LOWER_HALFWORD(row_set_mapping_1), 0, LO_16(p_gpr_pack::TMP1));
    TTI_SETDMAREG(0, UPPER_HALFWORD(row_set_mapping_1), 0, HI_16(p_gpr_pack::TMP1));

    // Wait for packer to finish to avoid breaking its current configuration
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);

    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(tensor_shape.face_r_dim);

    // Configure packer
    TTI_WRCFG(p_gpr_pack::TMP0, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC0_mask_ADDR32);
    TTI_WRCFG(p_gpr_pack::TMP_LO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC1_mask_ADDR32);
    TTI_WRCFG(p_gpr_pack::TMP1, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_1_row_set_mapping_0_ADDR32);

    if constexpr (pack_mode == PackMode::Default)
    {
        // The constants repeat 2-bit row-table selectors across all 16 face-table entries:
        // 0x55555555 = [1], 0x11111111 = [1,0], 0x05050505 = [1,1,0,0], 0x01010101 = [1,0,0,0].
        // Row-table 1 applies the reduction mask; row-table 0 masks the entire face.
        const std::uint32_t face_set_mapping = [&tensor_shape]
        {
            static_assert(dim == ReduceDim::REDUCE_ROW || dim == ReduceDim::REDUCE_COL || dim == ReduceDim::REDUCE_SCALAR, "Invalid reduction dimension");
            if (tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 1)
            {
                return 0x55555555;
            }
            else if (tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 2)
            {
                return dim == ReduceDim::REDUCE_COL ? 0x55555555 : 0x11111111;
            }
            else if (tensor_shape.num_faces_r_dim == 2 && tensor_shape.num_faces_c_dim == 1)
            {
                return dim == ReduceDim::REDUCE_ROW ? 0x55555555 : 0x11111111;
            }
            else
            {
                LLK_ASSERT(tensor_shape.num_faces_r_dim == 2 && tensor_shape.num_faces_c_dim == 2, "Invalid tensor shape face grid");
                if constexpr (dim == ReduceDim::REDUCE_ROW)
                {
                    return 0x11111111;
                }
                else if constexpr (dim == ReduceDim::REDUCE_COL)
                {
                    return 0x05050505;
                }
                else
                {
                    return 0x01010101;
                }
            }
        }();
        TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_0_row_set_mapping_0_ADDR32);
        cfg_reg_rmw_tensix<TILE_FACE_SET_MAPPING_0_face_set_mapping_0_ADDR32, 0, 0xffffffff>(face_set_mapping);
        // Select face table 0 for packer 0 and enable the face -> row -> column-mask lookup.
        cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_select_ADDR32, 0, 0x1ff>(0x100);
    }
    else
    {
        cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_enable_RMW>(0);
    }

    TTI_NOP;
    TTI_NOP;
}

/**
 * @brief Restore the default packer edge masks and tile-row-set mapping after a reduce.
 *
 * Disables face selection, resets the edge-offset masks to pass-through, and points the active
 * tile-row-set mappings back to PCK_EDGE_OFFSET_SEC0, undoing @ref _llk_pack_reduce_mask_config_.
 *
 * @note Pairs with @ref _llk_pack_reduce_mask_config_.
 */
inline void _llk_pack_reduce_mask_clear_()
{
    // By default, all packers are set to use TILE_ROW_SET_MAPPING_0 and
    // mask is configured to pass through all the datums
    pck_edge_offset_u pack_edge_offset = {.val = 0};
    pack_edge_offset.f.mask            = 0xffff;

    // Initialize TMP registers with values we need to write in CFG registers
    TTI_SETDMAREG(0, LOWER_HALFWORD(pack_edge_offset.val), 0, LO_16(p_gpr_pack::TMP0));
    TTI_SETDMAREG(0, UPPER_HALFWORD(pack_edge_offset.val), 0, HI_16(p_gpr_pack::TMP0));

    // Wait for packer to finish to avoid breaking its current configuration
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);

    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(1);
    cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_enable_RMW>(0);

    // Clear out packer configuration for reduce
    TTI_WRCFG(p_gpr_pack::TMP0, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC0_mask_ADDR32);
    TTI_WRCFG(p_gpr_pack::TMP0, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC1_mask_ADDR32);

    // All mappings point to PCK_EDGE_OFFSET_SEC0_mask_ADDR32
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_0_row_set_mapping_0_ADDR32);
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_1_row_set_mapping_0_ADDR32);

    TTI_NOP;
    TTI_NOP;
}
