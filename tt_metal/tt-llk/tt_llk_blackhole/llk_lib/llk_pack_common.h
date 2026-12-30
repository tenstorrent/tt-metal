// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The cpack_common.h helpers live in namespace hal_lib (hal_lib/pack_common.h) under their ckernel::packer
// names; the ckernel::packer versions stay visible for the headers that still call them.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_mutex_guard.h" // not used here: kept for headers that include llk_pack_common.h and use the mutex guard
#include "ckernel_ops.h"
#include "cpack_common.h" // types, constants and pure helpers only; none of its instruction-issuing helpers is called
#include "hal/cfg.h"
#include "hal/counters/adc.h"
#include "hal/nop.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "hal_lib/addr_mod.h"
#include "hal_lib/pack_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::packer;

// The packer carries the destination Y offset (ADC.Y * Ystride) relative to the
// last-programmed L1 base. On BH silicon that carried offset is only reliably
// preserved inside a ~256 KiB window; beyond it the high address bits are
// dropped and rows overwrite each other (verified on silicon: BF16 full_ct_dim
// 133/256 corrupt without a rebase, FP32 corrupts from ~ct 137). The window is
// not in the public BH ISA docs; 256 KiB is the silicon-characterized bound
// used here.
constexpr std::uint32_t PACKER_CARRIED_OUTPUT_Y_OFFSET_WINDOW_16B = 256 * 1024 / 16;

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
    namespace adc = hal::counters::adc;

    hal_lib::AdcMutexGuard<mutex_ADC> guard;
    adc::set(adc::AddrCounter {.channel0 = {.w = tile_index}}.for_clients<adc::Client::Packers>());
}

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
    hal::sync::wait::
        semaphore<hal::sync::StallTarget::Tdma | hal::sync::StallTarget::Sync, hal::sync::SemaphoreCondition::WhileZero, hal::sync::Semaphore::S1>();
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
    if constexpr (WaitRes != p_stall::NONE)
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Sync, static_cast<hal::sync::StallCondition>(WaitRes)>();
    }
    hal::sync::semaphore::get<hal::sync::Semaphore::S1>(); // Indicate that packer is done and header is written into L1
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
template <DstSync Dst, bool is_fp32_dest_acc_en, bool clear_dest = true>
inline void _llk_pack_dest_section_done_()
{
    namespace tr   = hal::tensix_registers;
    namespace sync = hal::sync;

    constexpr tr::DestWidth width = is_fp32_dest_acc_en ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;

    if constexpr (clear_dest)
    {
        sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::PackerIdle>(); // wait for pack to finish

        if constexpr (Dst == DstSync::SyncFull)
        {
            // ADDR_MOD_1: the hardware applies ZEROACC's ADDR_MOD in every mode
            tr::Dst.mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .width = width, .address_modifier = hal::AddressModifier::AddrMod1}>();
        }
        else
        {
            static_assert(Dst == DstSync::SyncHalf);
            tr::Dst.mark_invalid(tr::DstMarkInvalid {
                .scope = tr::ZeroScope::Half, .index = dest_offset_id % 2, .width = width, .address_modifier = hal::AddressModifier::AddrMod1});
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
        hal_lib::flip_packer_dest_offset_id();
        hal_lib::select_packer_dest_registers<Dst>();
    }
}

/**
 * @brief Initialize the packer destination-offset GPRs and select the dest registers.
 *
 * Programs the low/high dest-offset GPRs for row-major order and selects the packer destination
 * registers for the chosen sync mode.
 *
 * @note Wormhole's tensor_shape argument splits face rows across four packers. Blackhole
 *       has one packer and addresses faces through its MOP's PACK_INTF_SEL and ADC counters instead;
 *       these two fixed offsets therefore have no tile-geometry dependence.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 */
template <DstSync Dst>
inline void _llk_init_packer_dest_offset_registers_()
{
    namespace sync = hal::sync;

    sync::wait::stall<sync::StallTarget::Tdma | sync::StallTarget::Thcon, sync::StallCondition::PackerIdle>(); // wait for pack to finish

    // RowMajor order
    hal::scalar::set_low<0 /*Value*/>(hal::gpr<p_gpr_pack::DEST_OFFSET_LO>());
    hal::scalar::set_low<DEST_REGISTER_HALF_SIZE>(hal::gpr<p_gpr_pack::DEST_OFFSET_HI>());

    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    hal_lib::select_packer_dest_registers<Dst>();
}

/**
 * @brief Initialize packer destination state, at kernel start or as a per-block re-init.
 *
 * Resets the dest-offset id, programs the packer dest-offset registers, initializes the packer address
 * counter, and resets the tile dest pointer. Everything it issues is a Tensix instruction ordered behind
 * the packer by the in-stream wait in @ref _llk_init_packer_dest_offset_registers_.
 *
 * @note Does not drain this RISC (no thread_idle). A RISC MMIO packer-config write that must follow a
 *       pack still in flight needs its own drain; @ref _llk_pack_hw_configure_ provides one.
 * @note Pair with @ref _llk_math_pack_sync_init_ on the math thread, which re-seeds the MATH_PACK handshake.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Unused; kept for API compatibility. True if the destination register accumulates in FP32.
 * @ref _llk_init_packer_dest_offset_registers_ performs the dest-offset register setup.
 */
template <DstSync Dst, bool /*is_fp32_dest_acc_en*/>
inline void _llk_pack_dest_init_()
{
    hal_lib::reset_dest_offset_id();
    _llk_init_packer_dest_offset_registers_<Dst>();
    hal_lib::packer_addr_counter_init();
    pack_sync_tile_dst_ptr = 0;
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
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    const std::uint32_t mode = static_cast<std::uint32_t>(relu_config.get_mode());

    // STACC_RELU shares this cfg word with ALU_ACC_CTRL_Zero_Flag_disabled_src/dst (bits 0-1, owned by the
    // MATH/UNPACK threads). A whole-word WRCFG_32b would clobber those bits, so use a masked RMW under
    // mutex::REG_RMW -- matching how configure_pack programs relu.
    // Only the packer needs draining: RMWCIB takes the data as an immediate (no GPR), so there is no
    // SETDMAREG->WRCFG producer to fence -- the THCON wait the old whole-word path used is no longer needed.
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::PackerIdle>();
    sync::mutex::acquire<sync::Mutex::M0>(); // mutex::REG_RMW
    // ApplyRelu and ReluThreshold share one CFG word: one grouped RMW.
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::StaccRelu::ApplyRelu, cfg::Sec::S0>(mode), cfg::set<cfg::StaccRelu::ReluThreshold, cfg::Sec::S0>(relu_config.get_threshold()));
    sync::mutex::release<sync::Mutex::M0>(); // mutex::REG_RMW
}

/**
 * @brief Enable or disable packer L1 accumulation.
 *
 * @param enable: Non-zero to accumulate packed output into existing L1 data, zero to overwrite.
 */
inline void _llk_pack_reconfig_l1_acc_(const std::uint32_t enable)
{
    hal_lib::reconfigure_packer_l1_acc(enable);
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
 * @note Untilize supports REDUCE_ROW only, packed with two read interfaces per tile row
 *       (num_faces_c_dim == 2, not narrow_row; dense packs two such tiles per PACR). The row table is
 *       indexed from the start of the packer's current tile, and @ref _llk_pack_untilize_ closes every
 *       output row with Last, so each row restarts at the first entry: the table cannot keep row 0 apart
 *       from the other rows, and with one read interface per tile every second tile of a block lands on
 *       the masked entry.
 * @note Pairs with @ref _llk_math_reduce_ on the math thread, whose reduced output these masks gate.
 * @note Call @ref _llk_pack_reduce_mask_clear_ to restore the default pass-through masks.
 */
template <ReduceDim dim, PackMode pack_mode = PackMode::Default>
inline void _llk_pack_reduce_mask_config_(const TensorShape& tensor_shape = DEFAULT_TENSOR_SHAPE)
{
    static_assert(
        pack_mode == PackMode::Default || (pack_mode == PackMode::Untilize && dim == ReduceDim::REDUCE_ROW),
        "Reduce masks support PackMode::Default, and PackMode::Untilize for REDUCE_ROW only");
    if constexpr (pack_mode == PackMode::Untilize)
    {
        LLK_ASSERT(tensor_shape.num_faces_c_dim == 2, "Untilize reduce masks need two faces per row");
    }

    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    // PCK_EDGE_OFFSET_SEC0: mask clears out all the datums in the row; the direct selector (used when face
    // lookup is disabled, Untilize) selects TILE_ROW_SET_MAPPING_1 for packer 0 (tile_row_set_select_pack0 = 1).
    constexpr std::uint32_t pack_edge_offset = hal_lib::place<cfg::PckEdgeOffsetSec0::mask>(0x0) | hal_lib::place<cfg::PckEdgeTileRowSetSelect::select>(1);

    constexpr std::uint32_t edge_offset_sec1_mask = []
    {
        if constexpr (dim == ReduceDim::REDUCE_COL)
        {
            // PCK_EDGE_OFFSET_SEC1 mask will pass through all the datums in the row as they are
            return 0xffffu;
        }
        else if constexpr (dim == ReduceDim::REDUCE_ROW || dim == ReduceDim::REDUCE_SCALAR)
        {
            // PCK_EDGE_OFFSET_SEC1 mask will clear out all the datums in the row except the first one
            return 0x0001u;
        }
        else
        {
            return 0u;
        }
    }();

    constexpr std::uint32_t row_set_mapping_1 = []
    {
        if constexpr (dim == ReduceDim::REDUCE_ROW)
        {
            // Untilize: two read interfaces per row, [1, 0] keeps column 0 of the left face and masks the right face.
            // Default: all rows use PCK_EDGE_OFFSET_SEC1 mask (each packer packs 1x16 row).
            return pack_mode == PackMode::Untilize ? 0x11111111u : 0x55555555u;
        }
        else if constexpr (dim == ReduceDim::REDUCE_COL)
        {
            // TILE_ROW_SET_MAPPING_1 configuration sets only first row to use PCK_EDGE_OFFSET_SEC1 mask
            return 0x00000001u;
        }
        else if constexpr (dim == ReduceDim::REDUCE_SCALAR)
        {
            // TILE_ROW_SET_MAPPING_1 configuration sets only first row to use PCK_EDGE_OFFSET_SEC1 mask
            return 0x00000001u;
        }
        else
        {
            return 0u;
        }
    }();

    // Initialize TMP registers with values we need to write in CFG registers
    hal::scalar::set_low<LOWER_HALFWORD(pack_edge_offset)>(hal::gpr<p_gpr_pack::TMP0>());
    hal::scalar::set_high<UPPER_HALFWORD(pack_edge_offset)>(hal::gpr<p_gpr_pack::TMP0>());
    hal::scalar::set_low<LOWER_HALFWORD(edge_offset_sec1_mask)>(hal::gpr<p_gpr_pack::TMP_LO>());
    hal::scalar::set_low<LOWER_HALFWORD(row_set_mapping_1)>(hal::gpr<p_gpr_pack::TMP1>());
    hal::scalar::set_high<UPPER_HALFWORD(row_set_mapping_1)>(hal::gpr<p_gpr_pack::TMP1>());

    // Wait for packer to finish to avoid breaking its current configuration
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::PackerIdle>();

    cfg::write<cfg::Access::TensixCfgUnit, cfg::PackCounters::pack_reads_per_xy_plane, cfg::Sec::S0>(tensor_shape.face_r_dim);

    // Configure packer
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PckEdgeOffsetSec0::mask, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP0>());
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PckEdgeOffsetSec1::mask, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP_LO>());
    cfg::write<cfg::Access::TensixCfgUnit, cfg::TileRowSetMapping[1][0], cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP1>());

    if constexpr (pack_mode == PackMode::Default)
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::TileRowSetMapping[0][0], cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr::ZERO>());
        // Row-set table per face, repeating over the 16 entries: [1] (0x55555555), [1,0] (0x11111111),
        // [1,1,0,0] (0x05050505) or [1,0,0,0] (0x01010101).
        static_assert(dim == ReduceDim::REDUCE_ROW || dim == ReduceDim::REDUCE_COL || dim == ReduceDim::REDUCE_SCALAR, "Invalid reduction dimension");
        constexpr auto faces = std::make_index_sequence<16> {};
        if (tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 1)
        {
            hal_lib::select_row_set_tables<1 /*Period*/, 1 /*ReducedFaces*/>(faces);
        }
        else if (tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 2)
        {
            if constexpr (dim == ReduceDim::REDUCE_COL)
            {
                hal_lib::select_row_set_tables<1 /*Period*/, 1 /*ReducedFaces*/>(faces);
            }
            else
            {
                hal_lib::select_row_set_tables<2 /*Period*/, 1 /*ReducedFaces*/>(faces);
            }
        }
        else if (tensor_shape.num_faces_r_dim == 2 && tensor_shape.num_faces_c_dim == 1)
        {
            if constexpr (dim == ReduceDim::REDUCE_ROW)
            {
                hal_lib::select_row_set_tables<1 /*Period*/, 1 /*ReducedFaces*/>(faces);
            }
            else
            {
                hal_lib::select_row_set_tables<2 /*Period*/, 1 /*ReducedFaces*/>(faces);
            }
        }
        else
        {
            LLK_ASSERT(tensor_shape.num_faces_r_dim == 2 && tensor_shape.num_faces_c_dim == 2, "Invalid tensor shape face grid");
            if constexpr (dim == ReduceDim::REDUCE_ROW)
            {
                hal_lib::select_row_set_tables<2 /*Period*/, 1 /*ReducedFaces*/>(faces);
            }
            else if constexpr (dim == ReduceDim::REDUCE_COL)
            {
                hal_lib::select_row_set_tables<4 /*Period*/, 2 /*ReducedFaces*/>(faces);
            }
            else
            {
                hal_lib::select_row_set_tables<4 /*Period*/, 1 /*ReducedFaces*/>(faces);
            }
        }
        // Select face table 0 for packer 0 and enable the face -> row -> column-mask lookup.
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::PckEdgeTileFaceSetSelect::select, cfg::Sec::S0, 0>(), cfg::set<cfg::PckEdgeTileFaceSetSelect::enable, cfg::Sec::S0, 1>());
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::PckEdgeTileFaceSetSelect::enable, cfg::Sec::S0, 0>();
    }

    hal::nop::thread();
    hal::nop::thread();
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
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    // By default, all packers are set to use TILE_ROW_SET_MAPPING_0 and
    // mask is configured to pass through all the datums
    constexpr std::uint32_t pack_edge_offset = hal_lib::place<cfg::PckEdgeOffsetSec0::mask>(0xffff);

    // Initialize TMP registers with values we need to write in CFG registers
    hal::scalar::set_low<LOWER_HALFWORD(pack_edge_offset)>(hal::gpr<p_gpr_pack::TMP0>());
    hal::scalar::set_high<UPPER_HALFWORD(pack_edge_offset)>(hal::gpr<p_gpr_pack::TMP0>());

    // Wait for packer to finish to avoid breaking its current configuration
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::PackerIdle>();

    cfg::write<cfg::Access::TensixCfgUnit, cfg::PackCounters::pack_reads_per_xy_plane, cfg::Sec::S0, 1>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PckEdgeTileFaceSetSelect::enable, cfg::Sec::S0, 0>();

    // Clear out packer configuration for reduce
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PckEdgeOffsetSec0::mask, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP0>());
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PckEdgeOffsetSec1::mask, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP0>());

    // All mappings point to PCK_EDGE_OFFSET_SEC0_mask_ADDR32
    cfg::write<cfg::Access::TensixCfgUnit, cfg::TileRowSetMapping[0][0], cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr::ZERO>());
    cfg::write<cfg::Access::TensixCfgUnit, cfg::TileRowSetMapping[1][0], cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr::ZERO>());

    hal::nop::thread();
    hal::nop::thread();
}
