// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Unpack-thread HAL helpers shared by the unpack kernels: config contexts, auto TTSYNC, unpacker counters,
// unpack-to-Dst handshakes and the unpacker configuration writes.

#pragma once

#include <array>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h" // constants, types and pure helpers only (p_gpr_unpack, masked_data_format, canonical_*, ...)
#include "hal/cfg.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "hal_lib/semaphores.h"
#include "llk_assert.h"
#include "llk_memory_checks.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib
{

namespace adc = hal::counters::adc;

// TRISC <-> unpacker sync on the hardware kernel.
inline constexpr hal::sync::Semaphore UNPACK_SYNC_SEM = hal::sync::Semaphore::S5;
// Atomic register read-modify-write from different threads.
inline constexpr hal::sync::Mutex REG_RMW_MUTEX = hal::sync::Mutex::M0;

// Place value in field F of section S, for composing a complete CFG word (the cfg-register bitfield unions' role).
template <const hal::cfg::Field &F, hal::cfg::Sec S = hal::cfg::Sec::S0>
constexpr std::uint32_t field_bits(const std::uint32_t value)
{
    return (value << F.shamt(S)) & F.mask(S);
}

// Set unpacker offsets to 0, except for unpacker 0, channel 1, X, which is the tile X dimension
inline void unpacker_addr_counter_init()
{
    // Channel 0 X and Y, channel 1 Y
    adc::set<adc::AddrCounter {.channel0 = {.x = 0, .y = 0}, .channel1 = {.y = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
    // Z and W of both channels
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
}

// Wait for threshold of busy contexts to fall below total available contexts
inline void wait_for_next_context(const std::uint32_t num_contexts)
{
    while (hal::sync::semaphore::read<UNPACK_SYNC_SEM>() >= num_contexts)
    {
    }
}

/**
 * @brief @ref switch_config_context storing 1 - context, then branching between the two immediate SETC16 encodings.
 *
 * For the tilize tile loop, where storing 1 - context is smaller than the constant stores of
 * @ref switch_config_context.
 */
inline void switch_config_context_branched(std::uint32_t &unp_cfg_context)
{
    namespace cfg   = hal::cfg;
    unp_cfg_context = 1 - unp_cfg_context;
    if (unp_cfg_context == 0)
    {
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 0>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 0>());
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 1>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 1>());
    }
}

// Switch config context, branching between the two immediate SETC16 encodings. Each branch stores a constant
// context instead of 1 - context, so a tile loop keeps the next context in a register and drops
// the per-tile recompute of 1 - context (one RISC instruction plus a jump per tile in the unpack AB loops).
inline void switch_config_context(std::uint32_t &unp_cfg_context)
{
    namespace cfg = hal::cfg;
    LLK_ASSERT(unp_cfg_context <= 1, "unpack config context must be 0 or 1");
    if (unp_cfg_context != 0)
    {
        unp_cfg_context = 0;
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 0>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 0>());
    }
    else
    {
        unp_cfg_context = 1;
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 1>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 1>());
    }
}

// switch_config_context from the caller's copy of the context, so the global is not reloaded after the volatile stores.
inline void switch_config_context_from(const std::uint32_t context_used)
{
    namespace cfg   = hal::cfg;
    unp_cfg_context = 1 - context_used;
    if (context_used == 0)
    {
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 1>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 1>());
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 0>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 0>());
    }
}

inline void reset_config_context()
{
    namespace cfg = hal::cfg;
    // Switch config context
    unp_cfg_context = 0;
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_0, cfg::Sec::S0, 0>(), cfg::set<cfg::UnpackMiscCfg::CfgContextOffset_1, cfg::Sec::S0, 0>());
}

// Auto TTSync setting used by the unpack thread: track backend config (split per unpacker) against Tensix instructions.
inline void enable_unpack_auto_ttsync()
{
    namespace cfg = hal::cfg;
    // SETC16.md: after reset, Auto TTSync only tracks the right Config bank once a SETC16 of CFG_STATE_ID has executed.
    // The software tracker ckernel::cfg_state_id is 0 here (no state flip in this kernel), so write 0.
    LLK_ASSERT(ckernel::cfg_state_id == 0, "Auto TTSync setup assumes config state 0");
    cfg::write<cfg::Access::TensixCfgUnit, cfg::CfgStateId::StateID, cfg::Sec::S0, 0>();
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::TensixTriscSync::TrackGlobalCfg, cfg::Sec::S0, 1>(),
        cfg::set<cfg::TensixTriscSync::EnSubdividedCfgForUnpacr, cfg::Sec::S0, 1>(),
        cfg::set<cfg::TensixTriscSync::TrackGPR, cfg::Sec::S0, 0>(),
        cfg::set<cfg::TensixTriscSync::TrackTDMARegs, cfg::Sec::S0, 0>(),
        cfg::set<cfg::TensixTriscSync::TrackTensixInstructions, cfg::Sec::S0, 1>());
    // AutoTTSync.md: a change to the TENSIX_TRISC_SYNC fields must take effect before relying on it.
    hal::sync::wait::thread_idle();
}

// Turn Auto TTSync off again for the unpack thread. The setting is sticky per thread, so code relying on the
// two-context handshake (or on Auto TTSync being off for performance) must restore it.
inline void disable_unpack_auto_ttsync()
{
    namespace cfg = hal::cfg;
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::TensixTriscSync::TrackGlobalCfg, cfg::Sec::S0, 0>(),
        cfg::set<cfg::TensixTriscSync::EnSubdividedCfgForUnpacr, cfg::Sec::S0, 0>(),
        cfg::set<cfg::TensixTriscSync::TrackGPR, cfg::Sec::S0, 0>(),
        cfg::set<cfg::TensixTriscSync::TrackTDMARegs, cfg::Sec::S0, 0>(),
        cfg::set<cfg::TensixTriscSync::TrackTensixInstructions, cfg::Sec::S0, 0>());
    hal::sync::wait::thread_idle();
}

// Sync on unpacker idle via waiting busy contexts counter 0
inline void wait_for_idle()
{
    while (hal::sync::semaphore::read<UNPACK_SYNC_SEM>() > 0)
    {
    }
}

template <bool is_fp32_dest_acc_en, bool row_pool = false, bool fpu_srnd_en = false, bool pack_srnd_en = false>
inline void configure_unpack_AB(
    const std::uint32_t unpA_src_format,
    const std::uint32_t unpB_src_format,
    const std::uint32_t unpA_dst_format,
    const std::uint32_t unpB_dst_format,
    const std::uint32_t unpA_face_r_dim = FACE_R_DIM,
    const std::uint32_t unpB_face_r_dim = FACE_R_DIM,
    const bool transpose_xy_srca_en     = false,
    const std::uint32_t unpA_num_faces  = 4,
    const std::uint32_t unpB_num_faces  = 4)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");

    LLK_ASSERT(
        is_unpacker_format_conversion_supported_fp32_acc(
            static_cast<DataFormat>(unpA_src_format), static_cast<DataFormat>(unpA_dst_format), is_fp32_dest_acc_en),
        "Unsupported unpacker to register conversion.");
    LLK_ASSERT(
        is_unpacker_format_conversion_supported_fp32_acc(
            static_cast<DataFormat>(unpB_src_format), static_cast<DataFormat>(unpB_dst_format), is_fp32_dest_acc_en),
        "Unsupported unpacker to register conversion.");

    // Check that unpacker is done (all contexts freed up) before starting hw configuration
    hal_lib::wait_for_idle();

    // Reset address counters
    hal_lib::unpacker_addr_counter_init();

    const std::uint32_t unpA_src_format_masked = masked_data_format(unpA_src_format);
    const std::uint32_t unpB_src_format_masked = masked_data_format(unpB_src_format);
    const std::uint32_t unpA_dst_format_masked = masked_data_format(unpA_dst_format);
    const std::uint32_t unpB_dst_format_masked = masked_data_format(unpB_dst_format);

    std::uint32_t unpA_ch1_x_stride = datum_size_in_bytes(unpA_dst_format_masked);
    std::uint32_t unpB_ch1_x_stride = datum_size_in_bytes(unpB_dst_format_masked);
    std::uint32_t unpA_ch1_z_stride = FACE_C_DIM * FACE_R_DIM * unpA_ch1_x_stride;
    std::uint32_t unpB_ch1_z_stride = FACE_C_DIM * FACE_R_DIM * unpB_ch1_x_stride;
    std::uint32_t exp_width         = (static_cast<std::uint32_t>(unpA_dst_format_masked) >> 2) & 0x1; // 0=5-bit, 1=8-bit

    // Strides for incrementing ch1 address to srcA and srcB
    // Z and W(not used) stride for dest address (ch1): whole-word MMIO stores
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    constexpr auto Unp1Ch1 = cfg::Unpacker[1].AddrCtrl[cfg::UnpackerReg::Reg1];
    cfg::write<cfg::Access::MMIO, Unp0Ch1.Zstride, cfg::Sec::S0, 1>(
        std::array<std::uint32_t, 1> {field_bits<Unp0Ch1.Wstride>(0) | field_bits<Unp0Ch1.Zstride>(unpA_ch1_z_stride)});
    cfg::write<cfg::Access::MMIO, Unp1Ch1.Zstride, cfg::Sec::S0, 1>(
        std::array<std::uint32_t, 1> {field_bits<Unp1Ch1.Wstride>(0) | field_bits<Unp1Ch1.Zstride>(unpB_ch1_z_stride)});

    // Establish the canonical Y-stride baseline for srcA (ch1) here, so per-op inits and
    // uninits that touch the Y stride (e.g. tilizeA_B) set and re-assert this baseline
    // rather than snapshotting the previous register value into a GPR.
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Ystride, cfg::Sec::S0>(canonical_unpA_y_stride(unpA_dst_format_masked));

    // Math ALU_FORMAT_REG
    sync::mutex::acquire<REG_RMW_MUTEX>();

    // FP32 accumulation and SFPU to read dest as FP32
    // NOTE: This assumes these config fields are adjacent and in same register!!
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AluRoundingMode::Fpu_srnd_en, cfg::Sec::S0, fpu_srnd_en>(),
        cfg::set<cfg::AluRoundingMode::Gasket_srnd_en, cfg::Sec::S0, pack_srnd_en>(),
        cfg::set<cfg::AluRoundingMode::Packer_srnd_en, cfg::Sec::S0, pack_srnd_en>(),
        cfg::set<cfg::AluFormatSpecReg0::SrcAUnsigned, cfg::Sec::S0>(unpA_src_format == to_underlying(DataFormat::UInt8) ? 1 : 0),
        cfg::set<cfg::AluFormatSpecReg0::SrcBUnsigned, cfg::Sec::S0>(unpB_src_format == to_underlying(DataFormat::UInt8) ? 1 : 0));

    // Set FP8 E4M3 mode, bit is accessible by unpacker/packer
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].Unp_LF8_4b_exp, cfg::Sec::S0>(
        ((unpA_src_format & 0x1F) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3)) ? 1 : 0);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].Unp_LF8_4b_exp, cfg::Sec::S1>(
        ((unpB_src_format & 0x1F) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3)) ? 1 : 0);

    sync::mutex::release<REG_RMW_MUTEX>();

    // Set tile descriptor (TILE_DESC_SIZE words per unpacker)
    static_assert(TILE_DESC_SIZE == 2, "tile descriptor is composed of 2 words");
    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;
    // Input tile is uncompressed; x_dim is not used for unpA as the value is overridden by per context x_dim set below. Used for unpB
    cfg::write<cfg::Access::MMIO, TileDsc.Raw, cfg::Sec::S0, TILE_DESC_SIZE>(std::array<std::uint32_t, TILE_DESC_SIZE> {
        field_bits<TileDsc.InDataFormat, cfg::Sec::S0>(unpA_src_format_masked) | field_bits<TileDsc.Uncompressed, cfg::Sec::S0>(1) |
            field_bits<TileDsc.XDim, cfg::Sec::S0>(0),
        field_bits<TileDsc.YDim, cfg::Sec::S0>(1) | field_bits<TileDsc.ZDim, cfg::Sec::S0>(unpA_num_faces)});
    cfg::write<cfg::Access::MMIO, TileDsc.Raw, cfg::Sec::S1, TILE_DESC_SIZE>(std::array<std::uint32_t, TILE_DESC_SIZE> {
        field_bits<TileDsc.InDataFormat, cfg::Sec::S1>(row_pool ? to_underlying(DataFormat::Float32) : unpB_src_format_masked) |
            field_bits<TileDsc.Uncompressed, cfg::Sec::S1>(1) | field_bits<TileDsc.XDim, cfg::Sec::S1>(unpB_face_r_dim * FACE_C_DIM),
        field_bits<TileDsc.YDim, cfg::Sec::S1>(1) | field_bits<TileDsc.ZDim, cfg::Sec::S1>(unpB_num_faces)});

    // Set unpacker config (CONFIG_SIZE words per unpacker)
    static_assert(CONFIG_SIZE == 2, "unpacker config is composed of 2 words");
    constexpr auto R2 = cfg::Thcon[cfg::Reg2];
    // word 1: uncompress_cntx0_3 = uncompress_cntx4_7 = 0xf, i.e. zero-compression disabled in all 8 contexts
    const std::uint32_t uncompress_all =
        field_bits<R2.Disable_zero_compress_cntx0, cfg::Sec::S0>(1) | field_bits<R2.Disable_zero_compress_cntx1, cfg::Sec::S0>(1) |
        field_bits<R2.Disable_zero_compress_cntx2, cfg::Sec::S0>(1) | field_bits<R2.Disable_zero_compress_cntx3, cfg::Sec::S0>(1) |
        field_bits<R2.Disable_zero_compress_cntx4, cfg::Sec::S0>(1) | field_bits<R2.Disable_zero_compress_cntx5, cfg::Sec::S0>(1) |
        field_bits<R2.Disable_zero_compress_cntx6, cfg::Sec::S0>(1) | field_bits<R2.Disable_zero_compress_cntx7, cfg::Sec::S0>(1);
    cfg::write<cfg::Access::MMIO, R2.Out_data_format, cfg::Sec::S0, CONFIG_SIZE>(std::array<std::uint32_t, CONFIG_SIZE> {
        field_bits<R2.Out_data_format, cfg::Sec::S0>(unpA_dst_format_masked) | field_bits<R2.Throttle_mode, cfg::Sec::S0>(2) |
            field_bits<R2.Haloize_mode, cfg::Sec::S0>(transpose_xy_srca_en ? 1 : 0),
        uncompress_all});

    cfg::write<cfg::Access::MMIO, R2.Out_data_format, cfg::Sec::S1, CONFIG_SIZE>(std::array<std::uint32_t, CONFIG_SIZE> {
        field_bits<R2.Out_data_format, cfg::Sec::S1>(row_pool ? (to_underlying(DataFormat::Float16) | (exp_width << 2)) : unpB_dst_format_masked) |
            field_bits<R2.Throttle_mode, cfg::Sec::S1>(2) | field_bits<R2.Haloize_mode, cfg::Sec::S1>(0),
        uncompress_all});

    // Program base address for all 2 sections (each section address is loaded to corresponding context)
    // Load dummy data to unused location if face height is 0
    constexpr auto R5                      = cfg::Thcon[cfg::Reg5];
    const std::uint32_t Dest_cntx0_address = unpA_face_r_dim == 0 ? 22 * 16 : 4 * 16;
    const std::uint32_t Dest_cntx1_address = unpA_face_r_dim == 0 ? 22 * 16 : 4 * 16;
    cfg::write<cfg::Access::MMIO, R5.Dest_cntx0_address, cfg::Sec::S0, 1>(
        std::array<std::uint32_t, 1> {field_bits<R5.Dest_cntx0_address>(Dest_cntx0_address) | field_bits<R5.Dest_cntx1_address>(Dest_cntx1_address)});

    // Program unpacker0 per context x_dim (face size in l1)
    // Overrides value set by tile descriptor when thread override bit is set in unpack instruction
    const std::uint32_t face_dim = unpA_face_r_dim * FACE_C_DIM;
    cfg::write<cfg::Access::MMIO, R5.Tile_x_dim_cntx0, cfg::Sec::S0, 1>(
        std::array<std::uint32_t, 1> {field_bits<R5.Tile_x_dim_cntx0>(face_dim) | field_bits<R5.Tile_x_dim_cntx1>(face_dim)});

    // RISC MMIO GPR stores; waiting for the last one lands all of them before later Tensix use.
    namespace scalar                       = hal::scalar;
    constexpr std::uint32_t face_dim_16x16 = FACE_R_DIM * FACE_C_DIM;
    scalar::set<scalar::Access::MMIO>(hal::gpr<p_gpr_unpack::FACE_DIM_8x16>(), (face_dim_16x16 / 2) | ((face_dim_16x16 / 2) << 16));
    scalar::set<scalar::Access::MMIO>(hal::gpr<p_gpr_unpack::FACE_DIM_4x16>(), (face_dim_16x16 / 4) | ((face_dim_16x16 / 4) << 16));
    scalar::set<scalar::Access::MMIO>(hal::gpr<p_gpr_unpack::FACE_DIM_2x16>(), (face_dim_16x16 / 8) | ((face_dim_16x16 / 8) << 16));
    scalar::set<scalar::Access::MMIO, scalar::Completion::Wait>(hal::gpr<p_gpr_unpack::FACE_DIM_1x16>(), (face_dim_16x16 / 16) | ((face_dim_16x16 / 16) << 16));

    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 0>(), cfg::set<cfg::SrcASet::SetOvrdWithAddr, cfg::Sec::S0, 1>());

    // Enable address counter for unpacker ch1/dst address
    // final address is calculated as: Dest_cntx0/1_address + address_counter_ch1
    // used for face by face unpacking of entire tile into srcA
    cfg::write<cfg::Access::MMIO, cfg::Unpacker[0].AddDestAddrCntr, cfg::Sec::S0, 1>(
        std::array<std::uint32_t, 1> {field_bits<cfg::Unpacker[0].AddDestAddrCntr>(1)});

    // Clear context ID
    hal_lib::reset_config_context();
    // Auto TTSync is enabled by _llk_unpack_AB_init_, the only user of the single-context path, not here: other
    // unpack ops configured through this function keep the two-context handshake, which hangs under
    // Auto TTSync (test_sdpa_custom_mm_mask_extent_restore).
}

template <std::uint32_t UNP_SEL, std::uint32_t face_r_dim>
inline void set_unpacker_x_end()
{
    // X start on channel 0, X end on channel 1
    constexpr adc::AddrCounter x_end {.channel0 = {.x = 0}, .channel1 = {.x = face_r_dim * FACE_C_DIM - 1}};
    if constexpr (UNP_SEL == p_setadc::UNP_A)
    {
        adc::set<x_end.for_clients<adc::Client::Unpacker0>()>();
    }
    else if constexpr (UNP_SEL == p_setadc::UNP_B)
    {
        adc::set<x_end.for_clients<adc::Client::Unpacker1>()>();
    }
    else
    {
        adc::set<x_end.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();
    }
}

// Wait for the math thread's post for this tile and consume it: the unpack stall holds the MOP's UNPACRs, the sync stall the SEMGET.
inline void wait_for_dest_available()
{
    // TTI_SEMWAIT(STALL_SYNC | STALL_UNPACK, MATH_DONE, STALL_ON_ZERO)
    hal::sync::wait::semaphore<
        hal::sync::StallTarget::Sync | hal::sync::StallTarget::Unpack,
        hal::sync::SemaphoreCondition::WhileZero,
        MATH_DONE_SEM>();
    hal::sync::semaphore::get<MATH_DONE_SEM>();
}

// Pairs with math_unpack_to_dest_math_ready_risc_ack, where the math thread takes MATH_DONE back itself.
inline void wait_for_dest_available_unpack_to_dest_max()
{
    // t6_semaphore_wait_on_max<p_stall::STALL_UNPACK>(semaphore::UNPACK_TO_DEST)
    hal::sync::wait::semaphore<hal::sync::StallTarget::Unpack, hal::sync::SemaphoreCondition::WhileMaximum, UNPACK_TO_DEST_SEM>();
}

// Restore srcA channel-1 Z-stride to the canonical baseline derived from unpack_dst_format.
// This pairs with set_dst_write_addr to bracket the unpack-to-dest section: rather than
// snapshotting the prior register value into a GPR, we recompute the canonical baseline so the
// restore is deterministic and order-independent.
// Callers release UNPACK_SYNC after this returns, so configure_unpack_AB doesn't race these config writes.
inline void unpack_to_dest_tile_done(std::uint32_t &context_id, const std::uint32_t unpack_dst_format)
{
    namespace cfg          = hal::cfg;
    namespace sync         = hal::sync;
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    constexpr auto R2      = cfg::Thcon[cfg::Reg2];
    constexpr auto R5      = cfg::Thcon[cfg::Reg5];

    // t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST)
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::Unpacker0Idle>();
    sync::semaphore::post<UNPACK_TO_DEST_SEM>();
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TMP_LO>(), LOWER_HALFWORD(canonical_unpA_z_stride(unpack_dst_format) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT));
    // Restore canonical Z-stride
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Zstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TMP_LO>());
    // Restore config context
    if (context_id == 0)
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx0, cfg::Sec::S0, 0>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx0_address, cfg::Sec::S0, 4 * 16>();
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx1, cfg::Sec::S0, 0>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx1_address, cfg::Sec::S0, 4 * 16>();
    }
    // Re-enable address bit swizzle
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 0>(), cfg::set<cfg::SrcASet::SetOvrdWithAddr, cfg::Sec::S0, 1>());
    // No TEN-3868 dummy unpack to SrcA here, unlike Wormhole: Blackhole's LLK sets SrcA's dvalid without an unpack
    // only in an UNPACR_NOP that also zeroes SrcA (UNP_ZEROSRC with SET_DVALID), and that clear moves both of SrcA's
    // bank pointers
}

inline void set_dst_write_addr(const std::uint32_t &context_id, const std::uint32_t &unpack_dst_format)
{
    namespace cfg          = hal::cfg;
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    constexpr auto R2      = cfg::Thcon[cfg::Reg2];
    constexpr auto R5      = cfg::Thcon[cfg::Reg5];

    std::uint32_t dst_byte_addr = 16 * (4 + hal::sync::mailbox::read<hal::sync::Riscv::Math>()); // Apply fixed offset of 4*16 to dest address
    // Disable address bit swizzle
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 0>(), cfg::set<cfg::SrcASet::SetOvrdWithAddr, cfg::Sec::S0, 0>());
    // Set unpacker Z-stride to the canonical baseline for unpack_dst_format. Paired with
    // unpack_to_dest_tile_done's canonical restore; no GPR snapshot of the prior value.
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TMP_LO>(), LOWER_HALFWORD(canonical_unpA_z_stride(unpack_dst_format) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT));
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Zstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_unpack::TMP_LO>());
    if (context_id == 0)
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx0, cfg::Sec::S0, 1>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx0_address, cfg::Sec::S0>(dst_byte_addr);
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx1, cfg::Sec::S0, 1>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx1_address, cfg::Sec::S0>(dst_byte_addr);
    }
}

// unpack_to_dest_tile_done and set_dst_write_addr without the srcA Z stride writes: the stride stays at canonical_unpA_z_stride of the operand's
// dst format, which its configure or srcA reconfig programmed.
inline void unpack_to_dest_tile_done_keep_z(std::uint32_t &context_id)
{
    namespace cfg     = hal::cfg;
    namespace sync    = hal::sync;
    constexpr auto R2 = cfg::Thcon[cfg::Reg2];
    constexpr auto R5 = cfg::Thcon[cfg::Reg5];

    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::Unpacker0Idle>();
    sync::semaphore::post<UNPACK_TO_DEST_SEM>();
    // Restore config context
    if (context_id == 0)
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx0, cfg::Sec::S0, 0>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx0_address, cfg::Sec::S0, 4 * 16>();
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx1, cfg::Sec::S0, 0>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx1_address, cfg::Sec::S0, 4 * 16>();
    }
    // Re-enable address bit swizzle
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 0>(), cfg::set<cfg::SrcASet::SetOvrdWithAddr, cfg::Sec::S0, 1>());
}

inline void set_dst_write_addr_keep_z(const std::uint32_t &context_id)
{
    namespace cfg     = hal::cfg;
    constexpr auto R2 = cfg::Thcon[cfg::Reg2];
    constexpr auto R5 = cfg::Thcon[cfg::Reg5];

    std::uint32_t dst_byte_addr = 16 * (4 + hal::sync::mailbox::read<hal::sync::Riscv::Math>()); // Apply fixed offset of 4*16 to dest address
    // Disable address bit swizzle
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 0>(), cfg::set<cfg::SrcASet::SetOvrdWithAddr, cfg::Sec::S0, 0>());
    if (context_id == 0)
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx0, cfg::Sec::S0, 1>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx0_address, cfg::Sec::S0>(dst_byte_addr);
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, R2.Unpack_if_sel_cntx1, cfg::Sec::S0, 1>();
        cfg::write<cfg::Access::TensixCfgUnit, R5.Dest_cntx1_address, cfg::Sec::S0>(dst_byte_addr);
    }
}

template <std::uint32_t UNP_SEL = p_setadc::UNP_AB>
inline void config_unpacker_x_end(const std::uint32_t face_r_dim)
{
    static_assert(UNP_SEL == p_setadc::UNP_A || UNP_SEL == p_setadc::UNP_B || UNP_SEL == p_setadc::UNP_AB, "UNP_SEL must be UNP_A, UNP_B, or UNP_AB");
    LLK_ASSERT(
        face_r_dim == 1 || face_r_dim == 2 || face_r_dim == 4 || face_r_dim == 8 || face_r_dim == FACE_R_DIM, "face_r_dim must be 1, 2, 4, 8, or FACE_R_DIM");

    switch (face_r_dim)
    {
        case 1:
            set_unpacker_x_end<UNP_SEL, 1>();
            break;
        case 2:
            set_unpacker_x_end<UNP_SEL, 2>();
            break;
        case 4:
            set_unpacker_x_end<UNP_SEL, 4>();
            break;
        case 8:
            set_unpacker_x_end<UNP_SEL, 8>();
            break;
        default:
            set_unpacker_x_end<UNP_SEL, FACE_R_DIM>();
            break;
    }
}

} // namespace hal_lib
