// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Pack-thread HAL helpers shared by the pack kernels: packer strides, L1 accumulation, exponent threshold,
// packer configuration, Dst offsets and the reduce row-set tables.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cpack_common.h" // types, constants and pure helpers only; none of its instruction-issuing helpers is called
#include "hal/cfg.h"
#include "hal/counters/adc.h"
#include "hal/nop.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "hal_lib/addr_mod.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::packer;

namespace hal_lib
{

namespace cfg  = hal::cfg;
namespace sync = hal::sync;
namespace adc  = hal::counters::adc;

// Place a value into field F of its CFG word, like the (v << SHAMT) & MASK of the raw defines.
template <const cfg::Field& F, cfg::Sec S = cfg::Sec::S0>
constexpr std::uint32_t place(const std::uint32_t value)
{
    return (value << F.shamt(S)) & F.mask(S);
}

// SETADC* sites of a thread that borrows the pack ADCs are serialized with mutex::THREAD2_ADC (M3).
template <bool enable = true>
class [[nodiscard]] AdcMutexGuard final
{
public:
    AdcMutexGuard() noexcept
    {
        if constexpr (enable)
        {
            sync::mutex::acquire<sync::Mutex::M3>();
        }
    }

    ~AdcMutexGuard()
    {
        if constexpr (enable)
        {
            sync::mutex::release<sync::Mutex::M3>();
        }
    }

    AdcMutexGuard(const AdcMutexGuard&)            = delete;
    AdcMutexGuard& operator=(const AdcMutexGuard&) = delete;
    AdcMutexGuard(AdcMutexGuard&&)                 = delete;
    AdcMutexGuard& operator=(AdcMutexGuard&&)      = delete;
};

// Set unpacker offsets to 0, except for unpacker 0, channel 1, X, which is the tile X dimension
inline void packer_addr_counter_init()
{
    adc::set<adc::AddrCounter {.channel0 = {.x = 0, .y = 0, .z = 0, .w = 0}, .channel1 = {.y = 0, .z = 0, .w = 0}}.for_clients<adc::Client::Packers>()>();
}

// reconfigured: the reconfigure's state, stored by the caller of the noinline reconfigure (store_state false there),
// so that call writes no memory and the caller keeps its registers across it. zero_ch1: hw_configure and the fast
// untilize close; elsewhere a channel-1 stride left by the strided fast untilize (Y) or the W forms (W) is idle, as
// they reset their channel-1 counter at the end of every block and no other pack program moves it. ch1_u2d: with an unpack
// to DEST the inits keep them, and the reconfigures only with fp32 DEST.
template <PackMode pack_mode = PackMode::Default, bool reconfigured = false, bool store_state = true, bool zero_ch1 = false, bool ch1_u2d = true>
inline void set_packer_strides(const std::uint32_t pack_src_format, const std::uint32_t tile_c_dim)
{
    constexpr auto Ch0 = cfg::Packer[0].AddrCtrl[cfg::PackerReg::Reg0];
    constexpr auto Ch1 = cfg::Packer[0].AddrCtrl[cfg::PackerReg::Reg1];

    llk_pack_live_forget();
    // datum_size_in_bytes() as a nibble lookup: with the ternary chain GCC specializes the SETDMAREGs below per datum
    // size and moves the Float32 case out of line, a cold-fetch detour in every hw-configure.
    const std::uint32_t x_stride = (0x1124u >> ((pack_src_format & 0x3u) << 2)) & 0xfu;
    // The state stores first: behind the config writes they wait for them.
    if constexpr (store_state)
    {
        llk_pack_state_store<zero_ch1 || (ch1_u2d && pack_strides_u2d<pack_mode>)>(reconfigured ? LLK_PACK_RECONFIG_STATE() : 0);
        pack_strides_width = pack_mode == PackMode::Default ? x_stride : 0;
    }
    std::uint32_t y_stride = FACE_C_DIM * x_stride;
    std::uint32_t w_stride = TILE_NUM_FACES * FACE_C_DIM * FACE_R_DIM * x_stride;

    // Untilize mode has 2 packer interfaces active, so z counter needs to jump by 2
    // faces, since z counter is only 1 bit (can't be programmed to inc by 2)
    const std::uint32_t z_stride = ((pack_mode != PackMode::Default) && (tile_c_dim == TILE_C_DIM)) ? 2 * FACE_R_DIM * y_stride : FACE_R_DIM * y_stride;

    // x-stride not used! The low half of the Y-stride word is a compile-time zero (compile-time form of the SETDMAREG).
    hal::scalar::set_low<0 /*Value*/>(hal::gpr<p_gpr_pack::TMP0>());
    hal::scalar::set_high(hal::gpr<p_gpr_pack::TMP0>(), place<Ch0.Ystride>(y_stride) >> 16);
    hal::scalar::set(hal::gpr<p_gpr_pack::TMP1>(), place<Ch0.Zstride>(z_stride) | place<Ch0.Wstride>(w_stride));
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, Ch0.Xstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP0>());
    cfg::write<cfg::Access::TensixCfgUnit, Ch0.Zstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP1>());
    // A performance need, not an ordering one: the channel-1 strides are idle (no program moves the channel-1 counters), so skipping
    // the writes is correct. With an unpack to DEST they stay as, like the NOPs below, they delay the pack start, which keeps it off
    // the unpackers' L1 grants in a u2d loop's init and an fp32 reconfigure.
    if constexpr (zero_ch1 || (ch1_u2d && pack_strides_u2d<pack_mode>))
    {
        cfg::write<cfg::Access::TensixCfgUnit, Ch1.Xstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr::ZERO>());
        cfg::write<cfg::Access::TensixCfgUnit, Ch1.Zstride, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr::ZERO>());
    }
    hal::nop::thread();
    hal::nop::thread();
}

// Compile-time form of reconfigure_packer_l1_acc(pack_l1_acc); the only caller passes 0.
template <std::uint32_t pack_l1_acc>
inline void reconfigure_packer_l1_acc()
{
    pack_l1_acc_on = pack_l1_acc != 0;
    constexpr auto R1 = cfg::Thcon[cfg::Reg1];

    // Stall to avoid clobbering current packer configuration, then enable/disable L1 accumulation
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::PackerIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, R1.Pack_L1_Acc, cfg::Sec::S0, pack_l1_acc>();
    // Accumulating writes are bank atomics; with the fast tile end drain the lockstep packer ports can settle into a slow rate.
#if !defined(TT_METAL_TTSIM) // ttsim does not model PACK_GLOBAL_CFG_CTL and aborts on any access to it
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PackGlobalCfgCtl::pack_disable_fast_tile_end_drain, cfg::Sec::S0, pack_l1_acc ? 1 : 0>();
#endif
}

// reconfigure_packer_l1_acc with a runtime value (_llk_pack_reconfig_l1_acc_).
template <bool size = false>
inline void reconfigure_packer_l1_acc(const std::uint32_t pack_l1_acc)
{
    if constexpr (!size)
    {
        if (pack_l1_acc != 0)
        {
            pack_l1_acc_seen = true;
        }
        pack_l1_acc_on = pack_l1_acc != 0;
    }
    constexpr auto R1 = cfg::Thcon[cfg::Reg1];

    // Stall to avoid clobbering current packer configuration, then enable/disable L1 accumulation
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::PackerIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, R1.Pack_L1_Acc, cfg::Sec::S0>(pack_l1_acc);
    // Accumulating writes are bank atomics; with the fast tile end drain the lockstep packer ports can settle into a slow rate.
#if !defined(TT_METAL_TTSIM) // ttsim does not model PACK_GLOBAL_CFG_CTL and aborts on any access to it
    cfg::write<cfg::Access::TensixCfgUnit, cfg::PackGlobalCfgCtl::pack_disable_fast_tile_end_drain, cfg::Sec::S0>(pack_l1_acc ? 1 : 0);
#endif
}

/**
 * @brief Configure packer exponent thresholding for the current destination and output formats.
 *
 * We use packer exponent thresholding to zero out datums that are too small to be repesentable
 * This is specifically done in FP32 (Dest) -> BFPxA (L1) case.
 *
 * This implies that exponent thresholding should be reconfigured whenever packer formats change.
 *
 * @tparam is_fp32_dest_acc_en True when Dest register is FP32.
 * @param pack_dst_format Pack output data format.
 */
template <bool is_fp32_dest_acc_en>
inline void reconfigure_exp_threshold(const std::uint32_t pack_dst_format)
{
    constexpr auto R1 = cfg::Thcon[cfg::Reg1];

    if constexpr (is_fp32_dest_acc_en)
    {
        // Workaround for HW bug: tenstorrent/budabackend#1394
        // After early format conversion the exponent is EXP_B; packing to BFP-A uses EXP_A.
        // Zero out values too small to represent in EXP_A.
        //
        // For a given EXP_B number to be representable in EXP_A, it must satisfy:
        // EXP_BIAS_B = 127, EXP_BIAS_A = 15, and EXP_MIN_A = 1 - EXP_BIAS_A = -14
        //   EXP_B - EXP_BIAS_B >= EXP_MIN_A
        //   EXP_B - 127 >= -14
        //   EXP_B >= 113
        // The packer compares against threshold 113 and forces datums with EXP_B < 113 to zero.
        //
        // IS_BFP_A_FORMAT (Bfp8, Bfp4, Bfp2) as a bit test: with a branch, GCC moves one of the two RMW encodings out of line.
        const std::uint32_t enable    = (0x080Cu >> (pack_dst_format & 0xFu)) & 1u;
        const std::uint32_t threshold = enable * 113u;

        // Exp_threshold_en and Exp_threshold share one CFG word: one grouped RMW.
        cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<R1.Exp_threshold_en, cfg::Sec::S0>(enable), cfg::set<R1.Exp_threshold, cfg::Sec::S0>(threshold));
    }
    else
    {
        // Without an FP32 Dest the enable and the threshold are compile-time zero: immediate form.
        cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<R1.Exp_threshold_en, cfg::Sec::S0, 0>(), cfg::set<R1.Exp_threshold, cfg::Sec::S0, 0>());
    }
}

template <bool is_fp32_dest_acc_en>
inline void set_packer_config(
    const std::uint32_t pack_src_format, const std::uint32_t pack_dst_format, const std::uint32_t num_faces = 4, const bool partial_face = false)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    constexpr auto R1 = cfg::Thcon[cfg::Reg1];

    const std::uint32_t pack_output_src_format = masked_data_format(pack_src_format);
    const std::uint32_t pack_output_dst_format = masked_data_format(pack_dst_format);
    // Gasket converts Float16_b -> Float16 before the packer, so hardware in_data_format must be Float16 for Fp8 output.
    const std::uint32_t pack_hw_src_format =
        ((pack_dst_format & 0x1F) == to_underlying(DataFormat::Fp8_e4m3)) ? to_underlying(DataFormat::Float16) : pack_output_src_format;

    // Packer config words 0 and 2 (word 1 is L1_Dest_addr, set up on every pack)
    const std::uint32_t exp_section_size =
        ((pack_output_dst_format == to_underlying(DataFormat::Lf8)) || (pack_output_dst_format == to_underlying(DataFormat::Int8)))
            ? 0
            : (partial_face ? 1 : num_faces); // set to num_faces as exp section size is not used for non-bfp formats except for lf8/int8

    const std::uint32_t config_word0 = place<R1.Exp_section_size>(exp_section_size);
    const std::uint32_t config_word2 =
        place<R1.Disable_zero_compress>(1 /*uncompress*/) | place<R1.Out_data_format>(pack_output_dst_format) | place<R1.In_data_format>(pack_hw_src_format);

    reconfigure_exp_threshold<is_fp32_dest_acc_en>(pack_output_dst_format);

    cfg::write<cfg::Access::MMIO, R1.Row_start_section_size, cfg::Sec::S0, 1 /*Count*/>(std::array<std::uint32_t, 1> {config_word0});
    cfg::write<cfg::Access::MMIO, R1.Disable_zero_compress, cfg::Sec::S0, 1 /*Count*/>(std::array<std::uint32_t, 1> {config_word2});

    // Reset L1 accumulation flag
    reconfigure_packer_l1_acc<0>();

    const bool is_32b_format = pack_src_format == to_underlying(DataFormat::Int32) || pack_src_format == to_underlying(DataFormat::UInt32) ||
                               pack_src_format == to_underlying(DataFormat::Float32);
    const bool is_int8_format = pack_src_format == to_underlying(DataFormat::Int8) || pack_src_format == to_underlying(DataFormat::UInt8);

    const bool read_32b_data = is_32b_format || is_fp32_dest_acc_en;
    const bool read_int8     = !(is_fp32_dest_acc_en || is_32b_format) && is_int8_format;
    const bool read_unsigned = pack_dst_format == to_underlying(DataFormat::UInt8);

    // Round to 10 bit mantissa from fp32 dest
    const bool round_10b_mant = (is_fp32_dest_acc_en && (pack_src_format == to_underlying(DataFormat::Float16))) ||
                                (!IS_A_FORMAT(pack_src_format) && (pack_dst_format & 0x1F) == to_underlying(DataFormat::Fp8_e4m3));

    const std::uint32_t dest_rd_ctrl_word = place<cfg::PckDestRdCtrl::Read_32b_data>(read_32b_data) | place<cfg::PckDestRdCtrl::Read_unsigned>(read_unsigned) |
                                            place<cfg::PckDestRdCtrl::Read_int8>(read_int8) | place<cfg::PckDestRdCtrl::Round_10b_mant>(round_10b_mant);
    cfg::write<cfg::Access::MMIO, cfg::PckDestRdCtrl::Read_32b_data, cfg::Sec::S0, 1 /*Count*/>(std::array<std::uint32_t, 1> {dest_rd_ctrl_word});

    // Save to GPR for quick data format reconfig
    namespace scalar = hal::scalar;
    scalar::set<scalar::Access::MMIO, scalar::Completion::Wait>(
        hal::gpr<p_gpr_pack::EXP0_SEC_SIZE_BFP>(), (partial_face ? 1 : num_faces) << THCON_SEC0_REG8_Exp_section_size_SHAMT);
}

// size: LLK_SIZE_MODE, the channel-0 strides as main writes them and channel 1 left as it is (main zeroes it), the one copy every pack
// program's strides then share.
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default, bool size = false>
inline void configure_pack(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    [[maybe_unused]] const std::uint32_t face_r_dim = FACE_R_DIM,
    const std::uint32_t tile_c_dim                  = TILE_C_DIM,
    const std::uint32_t num_faces                   = 4,
    const bool partial_face                         = false,
    const std::uint32_t relu_config                 = 0)
{
    llk_pack_live_forget();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(
        is_packer_to_L1_conversion_supported(static_cast<DataFormat>(pack_src_format & 0xF), static_cast<DataFormat>(pack_dst_format & 0xF)),
        "Unsupported packer to L1 conversion.");

    constexpr auto R1 = cfg::Thcon[cfg::Reg1];

    // Drain the packer before any of the configuration below is rewritten, whatever the formats. The raw
    // cfg[] stores in this function and in set_packer_config are RISC MMIO, which no STALLWAIT can hold
    // back: the STALLWAIT only keeps new packer instructions out, and thread_idle() blocks this RISC until
    // the packer has gone idle, which is what orders those stores behind a pack still in flight. Without
    // it the pack samples the new format/width mid-tile.
    sync::wait::stall<sync::StallTarget::Pack, sync::StallCondition::PackerIdle>();
    sync::wait::thread_idle();

    const std::uint32_t pack_output_src_format = masked_data_format(pack_src_format);

    set_packer_strides<pack_mode, false, true, !size>(pack_src_format, tile_c_dim);

    // NOTE: the packer X (datum) counter (SETADCXX PAC) is intentionally NOT programmed here. In a kernel whose default inits keep the live
    // program, llk_pack_hw_configure_live sets it after hw-configure and a live init keeps it as it stands; otherwise a full _llk_pack_init_,
    // run after hw-configure, sets its own value per the "inits own SETADCXX" contract.

    sync::mutex::acquire<sync::Mutex::M0>(); // mutex::REG_RMW

    // Set Fp8 E4M3 mode for packer
    const bool is_fp8_e4m3 = (pack_dst_format & 0x1F) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3);
    cfg::write<cfg::Access::TensixCfgUnit, R1.Pac_LF8_4b_exp, cfg::Sec::S0>(is_fp8_e4m3 ? 1 : 0);

    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg2::Dstacc, cfg::Sec::S0>(
        is_fp8_e4m3 ? to_underlying(DataFormat::Float16) : pack_output_src_format);

    // Establish the no-override baseline for the Dstacc ALU format-select fields (ADDR32=0), consumed
    // by the packer: clear Dstacc_val/override so the base REG2_Dstacc format programmed above is
    // used. The SrcA/SrcB override fields in the same word are owned by the math thread
    // (_llk_math_hw_configure_); the two writers touch disjoint bits and rely on per-byte RMWCIB
    // atomicity, so this write does not depend on the surrounding REG_RMW mutex for cross-thread safety.
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AluFormatSpecReg::Dstacc_val, cfg::Sec::S0, 0>(), cfg::set<cfg::AluFormatSpecReg::Dstacc_override, cfg::Sec::S0, 0>());

    // Config RELU
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::StaccRelu::ApplyRelu, cfg::Sec::S0>(relu_config & 0xf),
        cfg::set<cfg::StaccRelu::ReluThreshold, cfg::Sec::S0>((relu_config >> 16) & 0xffff));

    sync::mutex::release<sync::Mutex::M0>(); // mutex::REG_RMW

    set_packer_config<is_fp32_dest_acc_en>(pack_src_format, pack_dst_format, num_faces, partial_face);

    // Number of reads per face used for resetting tile position generator for edge masks.
    // pack_counters word: only pack_reads_per_xy_plane = 1 (disable auto last generation)
    static_assert(NUM_PACKERS == 1, "single packer: one PACK_COUNTERS word");
    cfg::write<cfg::Access::MMIO, cfg::PackCounters::pack_per_xy_plane, cfg::Sec::S0, 1 /*Count*/>(
        std::array<std::uint32_t, 1> {place<cfg::PackCounters::pack_reads_per_xy_plane>(1)});

    cfg::write<cfg::Access::MMIO, cfg::PckEdgeOffsetSec0::mask, cfg::Sec::S0, 1 /*Count*/>(
        std::array<std::uint32_t, 1> {place<cfg::PckEdgeOffsetSec0::mask>(0xffff)});
    cfg::write<cfg::Access::MMIO, cfg::TileRowSetMapping[0][0], cfg::Sec::S0, 1 /*Count*/>(
        std::array<std::uint32_t, 1> {0}); // All packers use row set mapping 0, edge offset 0 mask
    cfg::write<cfg::Access::MMIO, cfg::PckEdgeTileFaceSetSelect::select, cfg::Sec::S0, 1 /*Count*/>(std::array<std::uint32_t, 1> {0});

    namespace scalar = hal::scalar;
    scalar::set<scalar::Access::MMIO>(hal::gpr<p_gpr_pack::TILE_HEADER>(), tile_size);
    scalar::set<scalar::Access::MMIO>(hal::gpr<p_gpr_pack::TILE_HEADER + 1>(), 0);
    scalar::set<scalar::Access::MMIO>(hal::gpr<p_gpr_pack::TILE_HEADER + 2>(), 0);
    scalar::set<scalar::Access::MMIO, scalar::Completion::Wait>(hal::gpr<p_gpr_pack::TILE_HEADER + 3>(), 0);
}

/**
 * Validates that the packer pack_reads_per_xy_plane counter matches the expected value (assert-only readback).
 * Intended to be called from reconfig paths to assert the invariant: between non-reduce operations the counter is 1;
 * the reduce layer owns transitions to FACE_R_DIM via `_llk_pack_reduce_mask_config_` and back to 1 via
 * `_llk_pack_reduce_mask_clear_`.
 *
 * @param expected   Expected value of pack_reads_per_xy_plane
 * @param nop_count  Number of nop operations to ensure configuration writes complete (default 10)
 * @return true if the packer counter matches expected, false otherwise.
 */
inline __attribute__((noinline)) bool is_pack_reads_per_xy_plane(const std::uint32_t expected, const std::uint32_t nop_count = 10)
{
    // Ensure configuration writes complete before reading back
    hal::sync::wait::thread_idle();
    for (std::uint32_t i = 0; i < nop_count; i++)
    {
        asm volatile("nop");
    }

    static_assert(NUM_PACKERS == 1, "NUM_PACKERS must be 1");
    return cfg::read<cfg::Access::MMIO, cfg::PackCounters::pack_reads_per_xy_plane, cfg::Sec::S0>() == expected;
}

template <bool is_fp32_dest_acc_en, std::uint32_t skip = 0, bool size = false>
__attribute__((always_inline)) inline void reconfig_packer_data_format_impl(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const bool partial_face)
{
    llk_pack_live_forget();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT_BLOCK(llk_assert_pack_block_faces4 = num_faces == 4);
    LLK_ASSERT_BLOCK(llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format));
    constexpr auto R1 = cfg::Thcon[cfg::Reg1];

    const std::uint32_t pack_output_src_format = masked_data_format(pack_src_format);
    const std::uint32_t pack_output_dst_format = masked_data_format(pack_dst_format);
    // Gasket converts Float16_b -> Float16 before the packer, so hardware in_data_format must be Float16 for Fp8 output.
    const std::uint32_t pack_hw_src_format =
        ((pack_dst_format & 0x1F) == to_underlying(DataFormat::Fp8_e4m3)) ? to_underlying(DataFormat::Float16) : pack_output_src_format;

    LLK_ASSERT(
        is_packer_to_L1_conversion_supported(static_cast<DataFormat>(pack_output_src_format), static_cast<DataFormat>(pack_output_dst_format)),
        "Unsupported packer to L1 conversion.");

    // Configure packers: only word[2][15:0] (uncompress, out/in data format) changes
    const std::uint32_t config_word2 =
        place<R1.Disable_zero_compress>(1 /*uncompress*/) | place<R1.Out_data_format>(pack_output_dst_format) | place<R1.In_data_format>(pack_hw_src_format);
    hal::scalar::set_low(hal::gpr<p_gpr_pack::TMP_LO>(), LOWER_HALFWORD(config_word2));
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::PackerIdle | sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, R1.Disable_zero_compress, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        hal::gpr<p_gpr_pack::TMP_LO>());

    LLK_ASSERT(
        is_pack_reads_per_xy_plane(1),
        "reconfig_packer_data_format: pack_reads_per_xy_plane counter must be 1 before packer reconfig "
        "(invariant violated; reduce mask should have been cleared via _llk_pack_reduce_mask_clear_). Please uncomment "
        "DEVICE_PRINT #2111 for debugging.");

    const bool is_32b_format = pack_src_format == to_underlying(DataFormat::Int32) || pack_src_format == to_underlying(DataFormat::UInt32) ||
                               pack_src_format == to_underlying(DataFormat::Float32);
    const bool is_int8_format = pack_src_format == to_underlying(DataFormat::Int8) || pack_src_format == to_underlying(DataFormat::UInt8);

    const bool read_32b_data = is_32b_format || is_fp32_dest_acc_en;
    const bool read_int8     = !(is_fp32_dest_acc_en || is_32b_format) && is_int8_format;
    const bool read_unsigned = pack_dst_format == to_underlying(DataFormat::UInt8);
    // Round to 10 bit mantissa from fp32 dest
    const bool round_10b_mant = (is_fp32_dest_acc_en && (pack_src_format == to_underlying(DataFormat::Float16))) ||
                                (!IS_A_FORMAT(pack_src_format) && (pack_dst_format & 0x1F) == to_underlying(DataFormat::Fp8_e4m3));

    // Read_int8 is what makes an Int8/UInt8 pack read 16-bit Dest datums as 8-bit integers, so a
    // reconfig onto or away from Int8/UInt8 must write it like the full configure does: the RMW
    // covers every dest_rd_ctrl field (one grouped RMWCIB).
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::PckDestRdCtrl::Read_32b_data, cfg::Sec::S0>(read_32b_data),
        cfg::set<cfg::PckDestRdCtrl::Read_unsigned, cfg::Sec::S0>(read_unsigned),
        cfg::set<cfg::PckDestRdCtrl::Read_int8, cfg::Sec::S0>(read_int8),
        cfg::set<cfg::PckDestRdCtrl::Round_10b_mant, cfg::Sec::S0>(round_10b_mant));

    if (IS_BFP_FORMAT(pack_output_dst_format))
    {
        cfg::write<cfg::Access::TensixCfgUnit, R1.Exp_section_size, cfg::Sec::S0>(partial_face ? 1 : num_faces);
    }
    else if ((pack_output_dst_format == to_underlying(DataFormat::Lf8)) || (pack_output_dst_format == to_underlying(DataFormat::Int8)))
    {
        cfg::write<cfg::Access::TensixCfgUnit, R1.Row_start_section_size, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr::ZERO>());
    }

    const bool is_fp8_e4m3 = (pack_dst_format & 0x1F) == static_cast<DataFormatType>(DataFormat::Fp8_e4m3);
    if constexpr (!(skip & LLK_PACK_RECONFIG_SKIP_PAC_LF8))
    {
        cfg::write<cfg::Access::TensixCfgUnit, R1.Pac_LF8_4b_exp, cfg::Sec::S0>(is_fp8_e4m3 ? 1 : 0);
    }

    hal::scalar::set_low(hal::gpr<p_gpr_pack::TILE_HEADER>(), LOWER_HALFWORD(tile_size));

    if constexpr (!(skip & LLK_PACK_RECONFIG_SKIP_EXP_THRESHOLD))
    {
        reconfigure_exp_threshold<is_fp32_dest_acc_en>(pack_output_dst_format);
    }

    if constexpr (!(skip & LLK_PACK_RECONFIG_SKIP_DSTACC))
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg2::Dstacc, cfg::Sec::S0>(
            is_fp8_e4m3 ? to_underlying(DataFormat::Float16) : pack_output_src_format);
    }

    // Set packer strides
    if constexpr (!(skip & LLK_PACK_RECONFIG_SKIP_STRIDES) && size)
    {
        set_packer_strides<PackMode::Default, false, true, false, is_fp32_dest_acc_en>(pack_output_src_format, tile_c_dim);
    }
    else if constexpr (!(skip & LLK_PACK_RECONFIG_SKIP_STRIDES))
    {
        set_packer_strides<PackMode::Default, true, false, false, is_fp32_dest_acc_en>(pack_output_src_format, tile_c_dim);
    }

    // Program the packer X (datum) counter. _llk_pack_init_ owns this counter ("inits own SETADCXX"),
    // but reconfig also programs it here: a reconfig is not always followed by an init, and on Blackhole
    // the value is a mode-independent constant (single row, FACE_C_DIM - 1), so it is safe to set here.
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = FACE_C_DIM - 1}}.for_clients<adc::Client::Packers>()>();
}

template <bool is_fp32_dest_acc_en, std::uint32_t skip = 0, bool size = false>
__attribute__((noinline)) inline void reconfig_packer_data_format(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const bool partial_face)
{
    reconfig_packer_data_format_impl<is_fp32_dest_acc_en, skip, size>(pack_src_format, pack_dst_format, tile_size, tile_c_dim, num_faces, partial_face);
}

// A copy IPA-CP cannot specialize: in an fp32 accumulator kernel a constant-format clone keeps a page size live across
// the per-tile loop.
template <bool is_fp32_dest_acc_en, std::uint32_t skip = 0, bool size = false>
__attribute__((noinline, noclone)) inline void reconfig_packer_data_format_nc(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const bool partial_face)
{
    reconfig_packer_data_format_impl<is_fp32_dest_acc_en, skip, size>(pack_src_format, pack_dst_format, tile_size, tile_c_dim, num_faces, partial_face);
}

// The packer reconfigure with its pack state store, which set_packer_strides makes in every other call.
template <bool is_fp32_dest_acc_en, std::uint32_t skip = 0, bool inl = false, bool size = false>
inline void reconfig_packer_data_format_and_state(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const bool partial_face)
{
    if constexpr (inl)
    {
        reconfig_packer_data_format_impl<is_fp32_dest_acc_en, skip, size>(pack_src_format, pack_dst_format, tile_size, tile_c_dim, num_faces, partial_face);
    }
    else if constexpr (!size && pack_reconfig_nc<static_cast<int>(skip * 0)>)
    {
        reconfig_packer_data_format_nc<is_fp32_dest_acc_en, skip, size>(pack_src_format, pack_dst_format, tile_size, tile_c_dim, num_faces, partial_face);
    }
    else
    {
        reconfig_packer_data_format<is_fp32_dest_acc_en, skip, size>(pack_src_format, pack_dst_format, tile_size, tile_c_dim, num_faces, partial_face);
    }
    if constexpr (!size)
    {
        if constexpr (!(skip & LLK_PACK_RECONFIG_SKIP_STRIDES))
        {
            pack_strides_width = datum_size_in_bytes(pack_src_format);
        }
        llk_pack_state_store<!(skip & LLK_PACK_RECONFIG_SKIP_STRIDES) && is_fp32_dest_acc_en && pack_strides_u2d<llk_pack_default_mode<skip>>>(
            LLK_PACK_RECONFIG_STATE());
    }
}

inline std::uint8_t get_packer_dest_offset_index()
{
    return (dest_offset_id ? p_gpr_pack::DEST_OFFSET_HI : p_gpr_pack::DEST_OFFSET_LO);
}

inline std::uint32_t get_packer_dest_offset()
{
    return (dest_offset_id ? DEST_REGISTER_HALF_SIZE : 0x0);
}

inline void flip_packer_dest_offset_id()
{
    dest_offset_id = 1 - dest_offset_id;
}

inline void reset_dest_offset_id()
{
    dest_offset_id = 0;
}

// Flip packer dest register offset to 0 or DEST_REGISTER_HALF_SIZE
// flip-flopping between two halves
template <DstSync Dst>
inline void select_packer_dest_registers()
{
    if constexpr (Dst == DstSync::SyncFull)
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgPack::Offset, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr_pack::DEST_OFFSET_LO>());
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgPack::Offset, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr(get_packer_dest_offset_index()));
    }
    hal::nop::scalar();
    hal::nop::scalar();
}

// Program packer destination addresses from GPRs
// w_invalidate: false for llk_pack_block's own packs, which mark the state instead.
template <bool w_invalidate = true>
inline void program_packer_destination(const std::uint32_t addr)
{
    LLK_ASSERT(is_valid_L1_address(addr), "L1 address must be in valid L1 memory region");
    if constexpr (w_invalidate)
    {
        LLK_PACK_W_INVALIDATE();
    }
    // No packer-drain STALLWAIT is needed before reprogramming the destination: the pack thread issues its
    // instruction stream in order, so each tile's PACR has already started -- and latched L1_Dest_addr,
    // sampled at PACR start -- before the next call's WRCFG reprograms it, and the Last=1 PACR that ends each
    // pack MOP drains the packer and forces the next pack to re-sample L1_Dest_addr. The STALLWAIT below is
    // only the GPR-producer fence: it ensures the SETDMAREG write to OUTPUT_ADDR retires before WRCFG reads it.
    // The address halves are computed once: bit 31 is set in the high half for the WRCFG, then cleared again.
    constexpr auto output_addr  = hal::gpr<p_gpr_pack::OUTPUT_ADDR>();
    const std::uint32_t addr_hi = UPPER_HALFWORD(addr);
    hal::scalar::set_low(output_addr, LOWER_HALFWORD(addr));
    hal::scalar::set_high(output_addr, addr_hi | (1u << 15));

    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
        output_addr);

    hal::scalar::set_high(output_addr, addr_hi);
    hal::nop::scalar(); // One NOP should be enough for WRCFG due to SETDMAREG above.
}

} // namespace hal_lib

namespace hal_lib
{
// TILE_FACE_SET_MAPPING_0 entries select a row-set table per face: table 1 applies the reduction mask, table 0
// masks the entire face.
inline constexpr std::uint32_t ReductionMaskTable = 1;
inline constexpr std::uint32_t MaskedFaceTable    = 0;

// Row-set table of a face when the first ReducedFaces of every Period faces keep the reduction.
template <std::uint32_t Period, std::uint32_t ReducedFaces>
constexpr std::uint32_t row_set_table(const std::size_t face)
{
    if (face % Period < ReducedFaces)
    {
        return ReductionMaskTable;
    }
    return MaskedFaceTable;
}

// Write all sixteen TILE_FACE_SET_MAPPING_0 entries (one CFG word) in one grouped write.
template <std::uint32_t Period, std::uint32_t ReducedFaces, std::size_t... Face>
inline void select_row_set_tables(std::index_sequence<Face...>)
{
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::TileFaceSetMapping[0][Face], cfg::Sec::S0, row_set_table<Period, ReducedFaces>(Face)>()...);
}
} // namespace hal_lib
