// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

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
#include "hal_lib/unpack_common.h"
#include "llk_assert.h"
#include "llk_memory_checks.h"
#include "tensor_shape.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// If `x` is the result of loading from memory, placing `consume_discard(x)` somewhere
// will ensure that code after `consume_discard(x)` doesn't start until the load is complete.
#define consume_discard(x) __asm volatile("andi x0, %0, 0" : : "r"((x)) : "memory")

// Reconfig behaviour for dim and stride
enum class p_dim_stride_target
{
    IGNORE,        // Do not modify dim/stride
    FACE_ROW_MAJOR // Set dim/stride for unpacking face in row major format
};

/**
 * @brief Store a value to memory then read it back, fencing subsequent code on the store.
 *
 * The dependent load cannot retire until the store completes, so any instruction consuming the
 * returned value observes the store as finished. Used to serialize against pending memory writes.
 *
 * @param addr: Memory location to store to and load back from.
 * @param to_store: Value written to addr.
 * @return The value read back from addr after the store.
 */
inline __attribute__((always_inline)) std::uint32_t store_then_load(volatile std::uint32_t *addr, std::uint32_t to_store)
{
    // RISC-only memory fence, no Tensix instruction or CFG access: kept as in production.
    std::uint32_t result;
    __asm volatile("sw %2, %1; lw %0, %1" : "=r"(result) : "m"(*addr), "r"(to_store));
    return result;
}

/**
 * @brief Configure the unpacker hardware for both operands A and B.
 *
 * Programs the per-operand source/destination data formats, face dimensions and face counts via
 * configure_unpack_AB, and stores the per-operand tile sizes into the unpack GPRs.
 *
 * @tparam is_fp32_dest_acc_en: Whether the dest register accumulates in FP32.
 * @param unpA_src_format: Source data format of operand A in L1.
 * @param unpB_src_format: Source data format of operand B in L1.
 * @param unpA_dst_format: Destination data format operand A is converted to.
 * @param unpB_dst_format: Destination data format operand B is converted to.
 * @param unpA_tensor_shape: Tile shape of operand A. Only face_r_dim and total_num_faces() are programmed;
 *                           total_num_faces() must be 1, 2 or 4.
 * @param unpB_tensor_shape: Tile shape of operand B, same rules as unpA_tensor_shape.
 * @param unpA_tile_size: Tile size of operand A stored to the tile-size GPR.
 * @param unpB_tile_size: Tile size of operand B stored to the tile-size GPR.
 */
template <bool is_fp32_dest_acc_en>
inline void _llk_unpack_hw_configure_(
    const std::uint32_t unpA_src_format,
    const std::uint32_t unpB_src_format,
    const std::uint32_t unpA_dst_format,
    const std::uint32_t unpB_dst_format,
    const ckernel::TensorShape unpA_tensor_shape,
    const ckernel::TensorShape unpB_tensor_shape,
    const std::uint32_t unpA_tile_size = 0,
    const std::uint32_t unpB_tile_size = 0)
{
    // No shape validate here or in the tile-shape reconfigs: they only program face_r_dim and a 1/2/4 face count;
    // the A/AB/AB_reduce/AB_matmul inits validate the full tile shape.
    const std::uint32_t unpA_num_faces = unpA_tensor_shape.total_num_faces();
    const std::uint32_t unpB_num_faces = unpB_tensor_shape.total_num_faces();
    LLK_ASSERT(unpA_num_faces == 1 || unpA_num_faces == 2 || unpA_num_faces == 4, "unpA_num_faces must be 1, 2, or 4");
    LLK_ASSERT(unpB_num_faces == 1 || unpB_num_faces == 2 || unpB_num_faces == 4, "unpB_num_faces must be 1, 2, or 4");

    hal_lib::configure_unpack_AB<is_fp32_dest_acc_en, false, false, false>(
        unpA_src_format,
        unpB_src_format,
        unpA_dst_format,
        unpB_dst_format,
        unpA_tensor_shape.face_r_dim,
        unpB_tensor_shape.face_r_dim,
        0 /*transpose_xy_srca_en*/,
        unpA_num_faces,
        unpB_num_faces);

    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_A>(), LOWER_HALFWORD(unpA_tile_size));
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_B>(), LOWER_HALFWORD(unpB_tile_size));
    ckernel::unpacker::matmul_scratch_mode = ckernel::unpacker::MatmulScratchMode::None;
}

/**
 * @brief Legacy face_r_dim/num_faces overload of @ref _llk_unpack_hw_configure_, kept for experimental/2_0 callers.
 * @note Maps the arguments with @ref ckernel::tensor_shape_from_num_faces: num_faces=2 becomes 16x32, never 32x16.
 */
template <bool is_fp32_dest_acc_en>
inline void _llk_unpack_hw_configure_(
    const std::uint32_t unpA_src_format,
    const std::uint32_t unpB_src_format,
    const std::uint32_t unpA_dst_format,
    const std::uint32_t unpB_dst_format,
    const std::uint32_t unpA_face_r_dim,
    const std::uint32_t unpB_face_r_dim,
    const std::uint32_t unpA_num_faces,
    const std::uint32_t unpB_num_faces,
    const std::uint32_t unpA_tile_size = 0,
    const std::uint32_t unpB_tile_size = 0)
{
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        unpA_src_format,
        unpB_src_format,
        unpA_dst_format,
        unpB_dst_format,
        ckernel::tensor_shape_from_num_faces(unpA_face_r_dim, unpA_num_faces),
        ckernel::tensor_shape_from_num_faces(unpB_face_r_dim, unpB_num_faces),
        unpA_tile_size,
        unpB_tile_size);
}

/**
 * @brief Configure stochastic rounding for the unpacker, FPU and packer.
 *
 * Sets the ALU rounding-mode register bits enabling stochastic rounding on the units selected by
 * the template mode.
 *
 * @tparam stoch_rnd_mode: Which units use stochastic rounding, values = <None/Fpu/Pack/All>
 */
template <StochRndType stoch_rnd_mode>
inline void _llk_unpack_configure_stoch_rnd_()
{
    namespace cfg               = hal::cfg;
    constexpr bool fpu_srnd_en  = (stoch_rnd_mode == StochRndType::All) || (stoch_rnd_mode == StochRndType::Fpu);
    constexpr bool pack_srnd_en = (stoch_rnd_mode == StochRndType::All) || (stoch_rnd_mode == StochRndType::Pack);
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AluRoundingMode::Fpu_srnd_en, cfg::Sec::S0, fpu_srnd_en>(),
        cfg::set<cfg::AluRoundingMode::Gasket_srnd_en, cfg::Sec::S0, pack_srnd_en>(),
        cfg::set<cfg::AluRoundingMode::Packer_srnd_en, cfg::Sec::S0, pack_srnd_en>());
}

/**
 * @brief Reprogram only the SrcA unpacker tile size and face geometry, leaving the data format untouched.
 *
 * Updates the SrcA tile-size GPR and programs the per-context X-dim (face width) and Z-dim (num_faces).
 * This is the shape half of @ref _llk_unpack_reconfig_data_format_srca_impl_, split out so a caller that
 * changes only the tile shape (not the format) can reprogram it without the THCON format writes or the
 * int8/unsigned RMW. The ch1 Z/Y strides are format-derived and are NOT touched here (they are owned by the
 * format reconfig); a shape-only change does not alter them.
 *
 * @tparam issue_stall: Issue the STALL_CFG/UNPACK0 drain before the config writes. Leave true for standalone
 *                      callers; @ref _llk_unpack_reconfig_data_format_srca_impl_ passes false because it has
 *                      already stalled for its format writes.
 * @param tile_size: New tile size (bytes) of operand A, stored to the tile-size GPR (tracks the shape).
 * @param tensor_shape: New tile shape. Only face_r_dim (X-dim) and total_num_faces() (Z-dim, 1, 2 or 4) are
 *                      programmed.
 * @note A face_r_dim change also needs the op init re-run: the unpacker ADC X-end is programmed by the op
 *       init (config_unpacker_x_end / SETADCXX), not here. A num_faces-only change is fully handled here.
 */
template <bool issue_stall = true>
inline void _llk_unpack_reconfig_tile_shape_srca_(const std::uint32_t tile_size, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    const std::uint32_t unpack_face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t unpack_num_faces  = tensor_shape.total_num_faces();
    LLK_ASSERT(unpack_num_faces == 1 || unpack_num_faces == 2 || unpack_num_faces == 4, "unpack_num_faces must be 1, 2, or 4");

    if constexpr (issue_stall)
    {
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::Unpacker0Idle>();
    }

    // Tile size (bytes) tracks the tile shape; refresh the GPR the unpack MOP uses to step the SrcA L1 base.
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_A>(), LOWER_HALFWORD(tile_size));

    // Program unpacker0 per context x_dim (face size in l1)
    // Overrides value set by tile descriptor when thread override bit is set in unpack instruction
    constexpr auto R5            = cfg::Thcon[cfg::Reg5];
    const std::uint32_t face_dim = unpack_face_r_dim * FACE_C_DIM;
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<R5.Tile_x_dim_cntx0, cfg::Sec::S0>(face_dim), cfg::set<R5.Tile_x_dim_cntx1, cfg::Sec::S0>(face_dim));

    // Set Z-dim to number of faces
    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.ZDim, cfg::Sec::S0>(unpack_num_faces);

    // Keep matmul's CFGSHIFTMASK SrcA stride in sync when reconfig runs after _llk_unpack_AB_matmul_init_.
    if (__builtin_expect(ckernel::unpacker::matmul_scratch_mode == ckernel::unpacker::MatmulScratchMode::ReuseA, 0))
    {
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
    }
}

/**
 * @brief Reprogram only the SrcB unpacker tile size and face geometry, leaving the data format untouched.
 *
 * Updates the SrcB tile-size GPR and programs the tile-descriptor X-dim (face width) and Z-dim (num_faces).
 * Shape half of @ref _llk_unpack_reconfig_data_format_srcb_impl_, split out so a caller that changes only the
 * tile shape can reprogram it without the THCON format writes or the int8/unsigned RMW. The ch1 Z-stride is
 * format-derived and is NOT touched here (owned by the format reconfig).
 *
 * @tparam issue_stall: Issue the STALL_CFG/UNPACK1 drain before the config writes. Leave true for standalone
 *                      callers; @ref _llk_unpack_reconfig_data_format_srcb_impl_ passes false because it has
 *                      already stalled for its format writes.
 * @param tile_size: New tile size (bytes) of operand B, stored to the tile-size GPR (tracks the shape).
 * @param tensor_shape: New tile shape. Only face_r_dim (X-dim) and total_num_faces() (Z-dim, 1, 2 or 4) are
 *                      programmed.
 * @note See @ref _llk_unpack_reconfig_tile_shape_srca_: a face_r_dim change also needs the op init re-run.
 */
template <bool issue_stall = true>
inline void _llk_unpack_reconfig_tile_shape_srcb_(const std::uint32_t tile_size, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    const std::uint32_t unpack_face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t unpack_num_faces  = tensor_shape.total_num_faces();
    LLK_ASSERT(unpack_num_faces == 1 || unpack_num_faces == 2 || unpack_num_faces == 4, "unpack_num_faces must be 1, 2, or 4");

    if constexpr (issue_stall)
    {
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::Unpacker1Idle>();
    }

    // Tile size (bytes) tracks the tile shape; refresh the GPR the unpack MOP uses to step the SrcB L1 base.
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_B>(), LOWER_HALFWORD(tile_size));

    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;

    // Set X-dim to face_r_dim * FACE_C_DIM
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.XDim, cfg::Sec::S1>(unpack_face_r_dim * FACE_C_DIM);

    // Set Z-dim to number of faces
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.ZDim, cfg::Sec::S1>(unpack_num_faces);

    // Keep matmul's SyncFull !reuse_a CFGSHIFTMASK stride (KT_DIM * TILE_SIZE_B) in sync across post-init reconfig.
    if (__builtin_expect(ckernel::unpacker::matmul_scratch_mode == ckernel::unpacker::MatmulScratchMode::ReuseB, 0))
    {
        hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr_unpack::TMP_LO>());
    }
}

/**
 * @brief Reconfigure the operand A (SrcA) data format at runtime.
 *
 * Updates the SrcA tile-descriptor source format, FP8 exponent mode, destination format and
 * tile-size GPR; optionally reprograms dim/stride registers for face-row-major unpacking.
 *
 * @tparam is_fp32_dest_acc_en: Whether the dest register accumulates in FP32.
 * @tparam dim_stride_target: Whether to reprogram dim/stride, values = <IGNORE/FACE_ROW_MAJOR>
 * @tparam skip_int8: Skip re-deriving the SrcA signedness bit from the new format. Leave false (the default)
 *                    unless the caller guarantees the reconfig never crosses an Int8/UInt8/Int32 boundary and
 *                    wants to avoid the extra RMW; skipping it can leave a stale SrcAUnsigned bit (tt-metal#34499).
 * @param unpack_src_format: New source data format of operand A in L1.
 * @param unpack_dst_format: New destination data format operand A is converted to.
 * @param tile_size: New tile size of operand A stored to the tile-size GPR.
 * @param tensor_shape: New tile shape, used only when reprogramming dim/stride (FACE_ROW_MAJOR).
 * @note The SrcA-unsigned ALU bit (ALU_FORMAT_SPEC_REG0_SrcAUnsigned), and the math-side INT8 math-enable in
 *       @ref _llk_math_reconfig_data_format_srca_, are re-derived from the new format by default, so a reconfig
 *       that transitions to OR from an 8-bit-integer / Int8 / Int32 format (e.g. UInt8 -> float) is handled
 *       automatically. Set skip_int8 = true only when the caller guarantees no such boundary is crossed;
 *       skipping leaves the previous unsigned/INT8 state, which the next op would then misinterpret.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void _llk_unpack_reconfig_data_format_srca_impl_(
    const std::uint32_t unpack_src_format,
    const std::uint32_t unpack_dst_format,
    const std::uint32_t tile_size,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    // Only the face count is checked; the shape is programmed only under FACE_ROW_MAJOR.
    const std::uint32_t unpack_num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(unpack_num_faces == 1 || unpack_num_faces == 2 || unpack_num_faces == 4, "unpack_num_faces must be 1, 2, or 4");

    LLK_ASSERT(
        is_unpacker_format_conversion_supported_fp32_acc(
            static_cast<DataFormat>(unpack_src_format), static_cast<DataFormat>(unpack_dst_format), is_fp32_dest_acc_en),
        "Unsupported unpacker to register conversion.");

    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::Unpacker0Idle>();
    if constexpr (!skip_int8)
    {
        // Always re-derive SrcAUnsigned from the new format so a reconfig cannot leave a stale signedness bit
        // (tt-metal#34499). For non-int8 formats this simply writes 0, which is exactly what a reconfig away
        // from UInt8 needs. FP32 dest is required only when the new register (dst) format drives int8/int32 math,
        // so key the assertion on unpack_dst_format (matching math-side reconfig), not the L1 source: a supported
        // dequant like Int8->Float16_b needs no FP32 dest.
        LLK_ASSERT(
            is_fp32_dest_acc_en || !is_int8_or_int32_format(unpack_dst_format),
            "Reconfiguring unpack to/from Int8/UInt8/Int32 formats requires FP32 Dest mode enabled");
        cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg0::SrcAUnsigned, cfg::Sec::S0>(
            (unpack_src_format == to_underlying(DataFormat::UInt8)) ? 1 : 0);
    }

    // The 4-bit format fields take the format's low 4 bits: production RMWs the unmasked format under the same
    // byte mask (the RMWCIB mask drops the upper bits); the HAL asserts the value fits the field, so mask it here.
    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.InDataFormat, cfg::Sec::S0>(masked_data_format(unpack_src_format));

    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].Unp_LF8_4b_exp, cfg::Sec::S0>(
        ((unpack_src_format & 0x1F) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3)) ? 1 : 0);

    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Out_data_format, cfg::Sec::S0>(masked_data_format(unpack_dst_format));
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_A>(), LOWER_HALFWORD(tile_size)); // update gpr which holds tile size A

    // The ch1 (register-side) Z/Y strides are format-derived (datum size), so re-commit them on EVERY format
    // change, independent of dim_stride_target. They drive partial-face unpack addressing (e.g. partial-face
    // matmul, which reads them without setting them), so leaving them stale across a datum-size change (e.g.
    // fp16 -> fp32) mislands faces (tt-llk#1161 follow-up). Per-op brackets (unpack-to-dest, bcastA_B) restore
    // to this same canonical baseline, so re-committing it here is what keeps those restores correct.
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Zstride, cfg::Sec::S0>(canonical_unpA_z_stride(unpack_dst_format));
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Ystride, cfg::Sec::S0>(canonical_unpA_y_stride(unpack_dst_format));

    if constexpr (dim_stride_target == p_dim_stride_target::FACE_ROW_MAJOR)
    {
        // Reprogram tile size + face geometry. issue_stall=false: the STALL_CFG/UNPACK0 above already drained.
        // (tile_size is re-written here; it is the same value stored just above -- a harmless duplicate,
        // and _llk_unpack_reconfig_tile_shape_srca_ also refreshes Scratch::val when matmul owns it.)
        _llk_unpack_reconfig_tile_shape_srca_<false /*issue_stall*/>(tile_size, tensor_shape);
    }
    else if (__builtin_expect(ckernel::unpacker::matmul_scratch_mode == ckernel::unpacker::MatmulScratchMode::ReuseA, 0))
    {
        // Keep matmul's CFGSHIFTMASK SrcA stride in sync when reconfig runs after _llk_unpack_AB_matmul_init_.
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr_unpack::TILE_SIZE_A>());
    }
}

/**
 * @brief Reconfigure the operand B (SrcB) data format at runtime.
 *
 * Updates the SrcB tile-descriptor source format, FP8 exponent mode, destination format and
 * tile-size GPR; optionally reprograms dim/stride registers for face-row-major unpacking.
 *
 * @tparam is_fp32_dest_acc_en: Whether the dest register accumulates in FP32.
 * @tparam dim_stride_target: Whether to reprogram dim/stride, values = <IGNORE/FACE_ROW_MAJOR>
 * @tparam skip_int8: Skip re-deriving the SrcB signedness bit from the new format. Leave false (the default)
 *                    unless the caller guarantees the reconfig never crosses an Int8/UInt8/Int32 boundary and
 *                    wants to avoid the extra RMW; skipping it can leave a stale SrcBUnsigned bit (tt-metal#34499).
 * @param unpack_src_format: New source data format of operand B in L1.
 * @param unpack_dst_format: New destination data format operand B is converted to.
 * @param tile_size: New tile size of operand B stored to the tile-size GPR.
 * @param tensor_shape: New tile shape, used only when reprogramming dim/stride (FACE_ROW_MAJOR).
 * @note The SrcB-unsigned ALU bit (ALU_FORMAT_SPEC_REG0_SrcBUnsigned), and the math-side INT8 math-enable in
 *       @ref _llk_math_reconfig_data_format_srcb_, are re-derived from the new format by default, so a reconfig
 *       that transitions to OR from an 8-bit-integer / Int8 / Int32 format (e.g. UInt8 -> float) is handled
 *       automatically. Set skip_int8 = true only when the caller guarantees no such boundary is crossed;
 *       skipping leaves the previous unsigned/INT8 state, which the next op would then misinterpret.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void _llk_unpack_reconfig_data_format_srcb_impl_(
    const std::uint32_t unpack_src_format,
    const std::uint32_t unpack_dst_format,
    const std::uint32_t tile_size,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    // Only the face count is checked; the shape is programmed only under FACE_ROW_MAJOR.
    const std::uint32_t unpack_num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(unpack_num_faces == 1 || unpack_num_faces == 2 || unpack_num_faces == 4, "unpack_num_faces must be 1, 2, or 4");

    LLK_ASSERT(
        is_unpacker_format_conversion_supported_fp32_acc(
            static_cast<DataFormat>(unpack_src_format), static_cast<DataFormat>(unpack_dst_format), is_fp32_dest_acc_en),
        "Unsupported unpacker to register conversion.");

    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::Unpacker1Idle>();
    if constexpr (!skip_int8)
    {
        // Always re-derive SrcBUnsigned from the new format so a reconfig cannot leave a stale signedness bit
        // (tt-metal#34499). For non-int8 formats this simply writes 0, which is exactly what a reconfig away
        // from UInt8 needs. FP32 dest is required only when the new register (dst) format drives int8/int32 math,
        // so key the assertion on unpack_dst_format (matching math-side reconfig), not the L1 source: a supported
        // dequant like Int8->Float16_b needs no FP32 dest.
        LLK_ASSERT(
            is_fp32_dest_acc_en || !is_int8_or_int32_format(unpack_dst_format),
            "Reconfiguring unpack to/from Int8/UInt8/Int32 formats requires FP32 Dest mode enabled");
        cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg0::SrcBUnsigned, cfg::Sec::S0>(
            (unpack_src_format == to_underlying(DataFormat::UInt8)) ? 1 : 0);
    }

    // 4-bit format fields: see the srcA impl for the masking.
    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.InDataFormat, cfg::Sec::S1>(masked_data_format(unpack_src_format));

    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].Unp_LF8_4b_exp, cfg::Sec::S1>(
        ((unpack_src_format & 0x1F) == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3)) ? 1 : 0);

    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Out_data_format, cfg::Sec::S1>(masked_data_format(unpack_dst_format));
    hal::scalar::set_low(hal::gpr<p_gpr_unpack::TILE_SIZE_B>(), LOWER_HALFWORD(tile_size)); // update gpr which holds tile size B

    // Re-commit the format-derived srcB ch1 Z-stride on every format change (see the srcA impl for why).
    constexpr auto Unp1Ch1 = cfg::Unpacker[1].AddrCtrl[cfg::UnpackerReg::Reg1];
    cfg::write<cfg::Access::TensixCfgUnit, Unp1Ch1.Zstride, cfg::Sec::S0>(datum_size_in_bytes(unpack_dst_format) * FACE_C_DIM * FACE_R_DIM);

    if constexpr (dim_stride_target == p_dim_stride_target::FACE_ROW_MAJOR)
    {
        // Reprogram tile size + face geometry. issue_stall=false: the STALL_CFG/UNPACK1 above already drained.
        // (_llk_unpack_reconfig_tile_shape_srcb_ also refreshes Scratch::val when matmul owns it.)
        _llk_unpack_reconfig_tile_shape_srcb_<false /*issue_stall*/>(tile_size, tensor_shape);
    }
    else if (__builtin_expect(ckernel::unpacker::matmul_scratch_mode == ckernel::unpacker::MatmulScratchMode::ReuseB, 0))
    {
        // Keep matmul's SyncFull !reuse_a CFGSHIFTMASK stride (KT_DIM * TILE_SIZE_B) in sync across post-init reconfig.
        hal::scalar::multiply_low_u16(hal::gpr<p_gpr_unpack::TMP_LO>(), hal::gpr<p_gpr_unpack::KT_DIM>(), hal::gpr<p_gpr_unpack::TILE_SIZE_B>());
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::ScalarIdle>();
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Scratch::val, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(
            hal::gpr<p_gpr_unpack::TMP_LO>());
    }
}

/**
 * @brief Legacy face_r_dim/num_faces overload of @ref _llk_unpack_reconfig_data_format_srca_impl_, kept for
 *        experimental/2_0 callers and TTNN/model kernels that still pass face_r_dim/num_faces.
 * @note Maps the arguments with @ref ckernel::tensor_shape_from_num_faces: num_faces=2 becomes 16x32, never 32x16.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void _llk_unpack_reconfig_data_format_srca_impl_(
    const std::uint32_t unpack_src_format,
    const std::uint32_t unpack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t unpack_face_r_dim,
    const std::uint32_t unpack_num_faces)
{
    _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
        unpack_src_format, unpack_dst_format, tile_size, ckernel::tensor_shape_from_num_faces(unpack_face_r_dim, unpack_num_faces));
}

/**
 * @brief Legacy face_r_dim/num_faces overload of @ref _llk_unpack_reconfig_data_format_srcb_impl_, kept for
 *        experimental/2_0 callers and TTNN/model kernels that still pass face_r_dim/num_faces.
 * @note Maps the arguments with @ref ckernel::tensor_shape_from_num_faces: num_faces=2 becomes 16x32, never 32x16.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void _llk_unpack_reconfig_data_format_srcb_impl_(
    const std::uint32_t unpack_src_format,
    const std::uint32_t unpack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t unpack_face_r_dim,
    const std::uint32_t unpack_num_faces)
{
    _llk_unpack_reconfig_data_format_srcb_impl_<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
        unpack_src_format, unpack_dst_format, tile_size, ckernel::tensor_shape_from_num_faces(unpack_face_r_dim, unpack_num_faces));
}

/**
 * @brief Mark SrcA and SrcB as data-valid without unpacking real data.
 *
 * Issues zero-source UNPACR NOPs that set the data-valid flag on both source registers, e.g. to
 * unblock the math thread when an operand is not actually fed from L1.
 *
 * @ref _llk_math_transpose_dest_ on the math thread relies on this to mark SrcB valid for its MOVD2B/MOVB2D sequence.
 */
inline void _llk_unpack_set_srcb_dummy_valid_()
{
    namespace sync = hal::sync;
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::Unpacker0Idle | sync::StallCondition::Unpacker1Idle>();
    // Stall_Clr_Cntrl=1: each publication waits on Unpackers[i].SrcBank -- the bank it
    // actually clears -- rather than MatrixUnit.Src?Bank, a different bank once
    // double-buffering reaches steady state. Carried by the instruction itself, so it
    // cannot go stale the way a separate preceding stall can once SET_DVALID flips the
    // bank pointer. Wormhole uses a preceding stall only because it has no such operand.
    hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
    hal::unpack::Unpacker0.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
}

/**
 * @brief Validates L1 addresses and configures unpack base addresses in the configuration registers
 *
 * This helper function validates that both address_a and address_b are within the valid L1 memory region,
 * then configures the appropriate THCON base address registers based on the unpack configuration context.
 *
 * @param address_a: Address for unpacker A (THCON_SEC0).
 * @param address_b: Address for unpacker B (THCON_SEC1).
 * @param bank: State-CFG bank to write; take it once, before waiting for the context, as production does with get_cfg_pointer().
 * @param context: Unpack config context (0 or 1) whose base registers are written; defaults to unp_cfg_context.
 */
inline void _llk_unpack_configure_addresses_(
    const std::uint32_t address_a,
    const std::uint32_t address_b,
    const hal::cfg::StateBank bank = hal::cfg::state_bank(),
    const std::uint32_t context    = unp_cfg_context)
{
    namespace hcfg = hal::cfg;
    LLK_ASSERT(is_valid_L1_address(address_a), "L1 address_a must be in valid L1 memory region");
    LLK_ASSERT(is_valid_L1_address(address_b), "L1 address_b must be in valid L1 memory region");
    LLK_ASSERT(context <= 1, "unpack config context must be 0 or 1");

    // Branch on the context with two constant-offset stores per side, as production does, so the unpack AB loop
    // splits into one straight-line copy per context.
    if (context == 0)
    {
        bank.write<hcfg::Unpacker[0].Cntx[0].Base, hcfg::Sec::S0>(address_a);
        bank.write<hcfg::Unpacker[1].Cntx[0].Base, hcfg::Sec::S0>(address_b);
    }
    else
    {
        bank.write<hcfg::Unpacker[0].Cntx[1].Base, hcfg::Sec::S0>(address_a);
        bank.write<hcfg::Unpacker[1].Cntx[1].Base, hcfg::Sec::S0>(address_b);
    }
}

/**
 * @brief Validates L1 address and configures unpack base address for a single unpacker
 *
 * This helper function validates that the address is within the valid L1 memory region,
 * then configures the appropriate THCON_SEC0 base address register based on the unpack configuration context.
 *
 * @param address: Address for unpacker A (THCON_SEC0).
 * @param bank: State-CFG bank to write; take it once, before waiting for the context, as production does with get_cfg_pointer().
 */
inline void _llk_unpack_configure_single_address_(const std::uint32_t address, const hal::cfg::StateBank bank = hal::cfg::state_bank())
{
    namespace hcfg = hal::cfg;
    LLK_ASSERT(is_valid_L1_address(address), "L1 base_address must be in valid L1 memory region");

    bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);
}

/**
 * @brief Production signature of _llk_unpack_configure_addresses_, for the callers outside the LLK (compute API and
 *        ttnn kernels) shared with Wormhole, which pass get_cfg_pointer(). That pointer is the current state bank,
 *        which the HAL version writes through on its own, so cfg is not read.
 */
inline void _llk_unpack_configure_addresses_(
    const std::uint32_t address_a, const std::uint32_t address_b, [[maybe_unused]] volatile std::uint32_t tt_reg_ptr *cfg)
{
    _llk_unpack_configure_addresses_(address_a, address_b, hal::cfg::state_bank());
}

/// @brief Production signature of _llk_unpack_configure_single_address_; cfg is the current state bank and is not read.
inline void _llk_unpack_configure_single_address_(const std::uint32_t address, [[maybe_unused]] volatile std::uint32_t tt_reg_ptr *cfg)
{
    _llk_unpack_configure_single_address_(address, hal::cfg::state_bank());
}
