// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>

#include "ckernel_trisc_common.h"
#include "tensor_shape.h"

namespace ckernel::math
{

/**
 * @brief Return the FPU phase count of a fidelity.
 * @param fidelity: Approximation, values = <LoFi/HiFi2/HiFi3/HiFi4>.
 */
constexpr std::uint32_t math_fidelity_phase_count(const MathFidelity fidelity)
{
    return fidelity == MathFidelity::LoFi ? 1 : to_underlying(fidelity);
}

/**
 * @brief Fidelity phases an op issues for its source formats.
 *
 * phase_count is the number of FPU passes. phase_increment is the fidelity counter step between them:
 * 0 for LoFi, 1 for consecutive phases, 2 when a narrow SrcA skips phase 1.
 */
struct MathFidelitySchedule
{
    std::uint8_t phase_count;
    std::uint8_t phase_increment;
};

/**
 * @brief Whether a source register format carries low mantissa bits (Float16, Tf32, Float32), the bits fidelity phases 1 to 3 consume.
 * @param format: Effective source register format.
 */
constexpr bool has_low_mantissa(const DataFormat format)
{
    return format == DataFormat::Float16 || format == DataFormat::Tf32 || format == DataFormat::Float32;
}

/**
 * @brief Resolve the issued phase count and counter increment for the source formats.
 *
 * Phase 1 needs low SrcA mantissa bits, phase 2 low SrcB bits, phase 3 both. Phases the formats cannot use are dropped.
 *
 * @tparam fidelity: Requested approximation, values = <LoFi/HiFi2/HiFi3/HiFi4>.
 * @param src_a_format: Effective SrcA register format.
 * @param src_b_format: Effective SrcB register format.
 * @note Only Float16, Tf32 and Float32 carry low mantissa bits. Pass register formats, not L1 MX formats; unpacked MX normally uses Float16_b.
 */
template <MathFidelity fidelity>
constexpr MathFidelitySchedule math_fidelity_schedule(const DataFormat src_a_format, const DataFormat src_b_format)
{
    static_assert(
        fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2 || fidelity == MathFidelity::HiFi3 || fidelity == MathFidelity::HiFi4,
        "Invalid math fidelity");
    constexpr std::uint32_t requested_phases = math_fidelity_phase_count(fidelity);

    const bool wide_a = has_low_mantissa(src_a_format);
    const bool wide_b = has_low_mantissa(src_b_format);

    std::uint8_t phases = 1;
    if (wide_a && requested_phases > 1)
    {
        phases++;
    }
    if (wide_b && requested_phases > 2)
    {
        phases++;
    }
    if (wide_a && wide_b && requested_phases > 3)
    {
        phases++;
    }
    // A narrow SrcA has no phase 1, so its second phase is phase 2.
    const std::uint8_t increment = phases == 1 ? 0 : (wide_a ? 1 : 2);
    return {phases, increment};
}

/**
 * @brief Return the source register format of an operand that is copied from dest instead of unpacked from L1.
 * @tparam EN_32BIT_DEST: dest is in 32-bit mode.
 * @param dest_format: dest format in 16-bit mode.
 */
template <bool EN_32BIT_DEST>
constexpr DataFormat dest_src_format(const DataFormat dest_format)
{
    return EN_32BIT_DEST && dest_format == DataFormat::Float16_b ? DataFormat::Tf32 : dest_format;
}

// Rows one FPU instruction covers: 8 on the base Quasar part, 4 on the narrow one.
constexpr std::uint32_t ELTWISE_MATH_ROWS = MATH_ROWS;
static_assert(ELTWISE_MATH_ROWS == 4 || ELTWISE_MATH_ROWS == 8, "the math LLKs support a 4-row or 8-row FPU");

template <std::uint32_t NUM_ROWS>
constexpr auto fpu_row_offsets()
{
    static_assert(NUM_ROWS > 0 && NUM_ROWS % ELTWISE_MATH_ROWS == 0);

    std::array<std::uint32_t, NUM_ROWS / ELTWISE_MATH_ROWS> rows {};

    for (std::uint32_t i = 0; i < rows.size(); ++i)
    {
        rows[i] = i * ELTWISE_MATH_ROWS;
    }

    return rows;
}

constexpr std::uint32_t FPU_MOV_ROWS = (ELTWISE_MATH_ROWS == 8) ? p_mov_src_to_dest::MOV_8_ROWS : p_mov_src_to_dest::MOV_4_ROWS;
static_assert(FPU_MOV_ROWS == (ELTWISE_MATH_ROWS == 8 ? p_movd2a::MOV_8_ROWS : p_movd2a::MOV_4_ROWS));
static_assert(FPU_MOV_ROWS == (ELTWISE_MATH_ROWS == 8 ? p_movd2b::MOV_8_ROWS : p_movd2b::MOV_4_ROWS));
static_assert(FPU_MOV_ROWS == (ELTWISE_MATH_ROWS == 8 ? p_movb2a::MOV_8_ROWS : p_movb2a::MOV_4_ROWS));

constexpr bool FPU_SPLITS_DEST_ROW_GROUP = ELTWISE_MATH_ROWS < MAX_FPU_ROWS; // a dest row group takes several FPU issues

constexpr std::uint32_t MOVE_MATH_ROWS[3] = {8, 4, 1};
constexpr unsigned int SFP_ROWS           = 2;

// SFPU register-file base addresses: dest region vs SrcS (used by SFPU load/store)
constexpr unsigned int SFPU_DEST_BASE_ADDR = 0x0;
constexpr unsigned int SFPU_SRCS_BASE_ADDR = 0x400;

// Struct for the ALU addresses
constexpr std::uint32_t NUM_WORDS_ALU_FORMAT = 3;

struct alu_config_t
{
    // word 0
    std::uint32_t ALU_FORMAT_SPEC_REG_SrcA_val        : 8;
    std::uint32_t ALU_FORMAT_SPEC_REG_SrcA_override   : 1;
    std::uint32_t ALU_FORMAT_SPEC_REG_SrcB_val        : 8;
    std::uint32_t ALU_FORMAT_SPEC_REG_SrcB_override   : 1;
    std::uint32_t ALU_FORMAT_SPEC_REG_Dstacc_val      : 8;
    std::uint32_t ALU_FORMAT_SPEC_REG_Dstacc_override : 1;
    std::uint32_t EMPTY0                              : 5;
    // word 1
    std::uint32_t ALU_ROUNDING_MODE_Fpu_srnd_en : 1;
    std::uint32_t UNUSED0                       : 2;
    std::uint32_t ALU_ROUNDING_MODE_Padding     : 10;
    std::uint32_t ALU_ROUNDING_MODE_GS_LF       : 1;
    std::uint32_t ALU_ROUNDING_MODE_Bfp8_HF     : 1;
    std::uint32_t ALU_FORMAT_SPEC_REG0_SrcA     : 8;
    std::uint32_t ALU_FORMAT_SPEC_REG1_SrcB     : 8;
    std::uint32_t EMPTY1                        : 1;
    // word 2
    std::uint32_t ALU_FORMAT_SPEC_REG2_Dstacc    : 8;
    std::uint32_t ALU_ACC_CTRL_Fp32_enabled      : 1;
    std::uint32_t ALU_ACC_CTRL_SFPU_Fp32_enabled : 1;
    std::uint32_t ALU_ACC_CTRL_INT8_math_enabled : 1;
    std::uint32_t UNUSED1                        : 21;
};

static_assert(sizeof(alu_config_t) == NUM_WORDS_ALU_FORMAT * sizeof(std::uint32_t));

union alu_config_u
{
    std::uint32_t val[NUM_WORDS_ALU_FORMAT];
    alu_config_t f;
};

// Which ALU format config type is programmed. With the SrcA/SrcB formats, the whole input to
// _build_alu_words_.
enum class AluCfgType : std::uint8_t
{
    // Nothing known about the ALU registers: never requested, so no request matches it; cached words unusable.
    // Must stay 0, it is the zero-init value.
    UNCONFIGURED            = 0,
    DEFAULT                 = 1,
    MOV_OPS_EXPLICIT_FORMAT = 2
};

/**
 * @brief One ALU format configuration, the whole input to @ref _build_alu_words_.
 *
 * The same type describes what a caller requests and what is currently programmed.
 *
 * @note EN_32BIT_DEST is deliberately absent: callers pass it explicitly as a compile-time parameter.
 */
struct AluCfgState
{
    AluCfgType type;
    DataFormat srca_format;
    DataFormat srcb_format;
};

inline constexpr bool operator==(const AluCfgState& lhs, const AluCfgState& rhs)
{
    return (lhs.type == rhs.type) && (lhs.srca_format == rhs.srca_format) && (lhs.srcb_format == rhs.srcb_format);
}

/**
 * @brief ALU_FORMAT_SPEC words 0..2 as this TRISC last programmed them.
 *
 * `programmed` is the configuration that was asked for, `words` the values stored for it. Hardware is
 * never read back, so both hold only what this TRISC wrote: ALU_FORMAT_SPEC is shared, and a second
 * thread programming it would leave this copy stale.
 *
 * @note `programmed.type == UNCONFIGURED` invalidates both.
 */
struct AluCfgTracker
{
    AluCfgState programmed;
    alu_config_u words;
};

// /**
// * @brief Helper function to calculate log2,
// * only works for 32 bit unsigned inputs
// * @param val: Input value to log2 operation
// */
// inline uint32_t trisc_log2(const uint32_t val) {
//     return 31 - __builtin_clz(val);
// }

/**
 * @brief Increments given counters
 * @tparam: SRCA_INCR: SrcA increment values = 0 - 15
 * @tparam: SRCB_INCR: SrcA increment values = 0 - 15
 * @tparam: SRCD_INCR: SrcA increment values = 0 - 15
 * @tparam: CR_INCR: SrcA increment values = 0 - 63
 */
template <std::uint32_t SRCA_INCR, std::uint32_t SRCB_INCR, std::uint32_t DEST_INCR, std::uint32_t CR_INCR>
inline void _incr_counters_()
{
    static_assert(SRCA_INCR < 32, "Value exceeds RWC_A width of 5 bits");
    static_assert(SRCB_INCR < 32, "Value exceeds RWC_B width of 5 bits");
    static_assert(DEST_INCR < 256, "Value exceeds RWC_D width of 8 bits");
    static_assert(CR_INCR < 64, "Value exceeds RWC_CR width of 6 bits");
    TTI_INCRWC(CR_INCR, SRCA_INCR, SRCB_INCR, DEST_INCR);
}

// TODO (RT): Is there now an alternative to this?
inline void _sfpu_load_config32_(const std::uint32_t dest, const std::uint32_t upper16, const std::uint32_t lower16)
{
    // registers 11 through 14 are programmable "constants" which are shared across all 4 rows
    // They are updated only through the CONFIG path, which uses LREG[0] first and then copies it to the desired register location
    TTI_SFPLOADI(p_sfpu::LREG0, 10, lower16); // insmod == A will write the lower bits, and not affect the upper bits;
    TTI_SFPLOADI(p_sfpu::LREG0, 8, upper16);  // insmod == 8 will write the upper bits, and not affect the lower bits;
    TTI_SFPCONFIG(0, dest, 0);
}

/**
 * @brief Initializes the programmable registers for the SFPU
 */
inline void _init_sfpu_config_reg_()
{
    TTI_SFPCONFIG(0, 0xF, 1);
    // Quasar simulator doesn't apply the SFPU const-lreg reset default at boot.
    // Reload programmable constant LREG11 = -1.0 (its RTL reset default) each launch: config_dest=0xB,
    // instr_mod1[0]=1 loads the default. sfpi materializes -1.0 and subtract-based float compares via LREG11.
    TTI_SFPCONFIG(0, 0xB, 1);
}

/**
 * @brief Reset given counters to 0
 * @tparam: SETRWC: which counter to reset, values = p_setrwc::[SET_A, SET_B, SET_D, SET_F]
 */
template <std::uint32_t SETRWC>
inline void _reset_counters_()
{
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, SETRWC);
}

/**
 * @brief Inc dest counter using carriage return (why use the CR?)
 * @tparam NUM_ROWS: number of 16 datum rows to increment dest by, value must be <=255
 */
template <std::uint32_t NUM_ROWS>
inline void _inc_dst_addr_()
{
    TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, NUM_ROWS, p_setrwc::SET_D);
}

/**
 * @brief Sets destination register base address depending on tile idx
 * @param tile_idx: Tile index in the dest reg
 * 16bit dest reg data format -> tile_idx = 0 - 7
 * 32bit dest reg data format -> tile_idx = 0 - 3
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE>
inline void _set_dst_write_addr_(const std::uint32_t tile_index)
{
    constexpr std::uint32_t tile_shape_idx = ckernel::trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t dst_index          = (tile_index << tile_shape_idx) + ckernel::trisc::_get_dest_buffer_base_();
    ckernel::trisc::_set_dest_section_base_<TRISC_ID>(dst_index);
}

/**
 * @brief Computes the tile-shape index (a log2-style shift exponent derived from
 *        the number of rows per tile) and records it in TRISC local memory
 *        (ckernel::trisc::dest_tile_shape_idx) for the per-tile Dest addressing.
 *        It is also written to the TILE_SHAPE_IDX GPR; the LLK does not read the
 *        GPR back (a RISC-V read of it stalls the math thread).
 *
 *        This is the "compute once" half of the pair that splits
 *        @ref _set_dst_write_addr_by_rows_ so the shift amount is calculated a
 *        single time (when the tile shape is known) and reused across many
 *        per-tile dest-base calculations.
 *
 * @param num_rows_per_tile Number of data rows per tile.
 */
inline void _set_tile_shape_idx_gpr_(const std::uint32_t num_rows_per_tile)
{
    const std::uint32_t tile_shape_idx =
        (num_rows_per_tile == 64)
            ? 6
            : ((num_rows_per_tile == 32) ? 5 : ((num_rows_per_tile == 16) ? 4 : ((num_rows_per_tile == 8) ? 3 : ((num_rows_per_tile == 4) ? 2 : 1))));
    ckernel::trisc::dest_tile_shape_idx          = static_cast<std::uint16_t>(tile_shape_idx);
    ckernel::regfile[p_gpr_math::TILE_SHAPE_IDX] = tile_shape_idx;
}

/**
 * @brief Sets the destination register base address depending on the tile index,
 *        using the tile-shape index previously recorded by
 *        @ref _set_tile_shape_idx_gpr_ as the left-shift amount that converts
 *        tile_index into a dest offset.
 *
 *        This is the "use many" half of the pair that splits
 *        @ref _set_dst_write_addr_by_rows_; call @ref _set_tile_shape_idx_gpr_
 *        once before invoking this for each tile in the reduce.
 *
 * @param tile_index Tile index in the dest reg.
 *        16-bit dest reg data format -> tile_index = 0 - 7
 *        32-bit dest reg data format -> tile_index = 0 - 3
 */
inline void _set_dst_write_addr_by_rows_(const std::uint32_t tile_index)
{
    const std::uint32_t tile_shape_idx = ckernel::trisc::dest_tile_shape_idx;
    const std::uint32_t dst_index      = (tile_index << tile_shape_idx) + ckernel::trisc::_get_dest_buffer_base_();
    ckernel::trisc::_set_dest_section_base_<TRISC_ID>(dst_index);
}

/**
 * @brief Check whether a face holds the FPU row group that starts at a given dest row.
 *
 * @param row: First dest row of the FPU row group, relative to the face.
 * @param face_dest_rows: Dest rows one face occupies, including the sparse 8-row minimum of short faces.
 * @return True when the row group lies inside the face; every face spans at least MAX_FPU_ROWS dest rows.
 */
constexpr bool face_row_group_present(const std::uint32_t row, const std::uint32_t face_dest_rows)
{
    return row < MAX_FPU_ROWS || row < face_dest_rows;
}

/**
 * @brief Copy one face of the reused dest register into SrcA ahead of an FPU pass over the face.
 *
 * @param addrmod: Address-mod slot the MOVD2A issues.
 * @param face_dest_rows: Dest rows one face occupies, including the sparse 8-row minimum of short faces.
 * @note MOVD2A dst is the dest row relative to dest_section_base + dest_counter and src the SrcA row; the dest
 *       counter handles face progression, so each MOV copies one FPU row group of the face into the matching
 *       SrcA rows.
 */
inline void move_d2a_fixed_face(const std::uint8_t addrmod, const std::uint32_t face_dest_rows)
{
    static_assert(ELTWISE_MATH_ROWS == 8 || ELTWISE_MATH_ROWS == 4, "move_d2a_fixed_face supports MATH_ROWS of 8 (Quasar) or 4 (4row_arch)");
    // MATH drains the preceding math instructions so their source-bank release has landed before
    // SRCA_VLD tests the bank that MOVD2A will write.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCA_VLD);
#pragma GCC unroll 4
    for (const auto row : fpu_row_offsets<MAX_FACE_R_DIM>())
    {
        if (face_row_group_present(row, face_dest_rows))
        {
            TTI_MOVD2A(p_mov::DEST_NORM, row, addrmod, FPU_MOV_ROWS, row);
        }
    }
}

/**
 * @brief Copy one face of the reused dest register into SrcB ahead of an FPU pass over the face.
 *
 * @param addrmod: Address-mod slot the MOVD2B issues.
 * @param face_dest_rows: Dest rows one face occupies, including the sparse 8-row minimum of short faces.
 * @note MOVD2B dst is the dest row relative to dest_section_base + dest_counter and src the SrcB row; the dest
 *       counter handles face progression, so each MOV copies one FPU row group of the face into the matching
 *       SrcB rows.
 */
inline void move_d2b_fixed_face(const std::uint8_t addrmod, const std::uint32_t face_dest_rows)
{
    static_assert(ELTWISE_MATH_ROWS == 8 || ELTWISE_MATH_ROWS == 4, "move_d2b_fixed_face supports MATH_ROWS of 8 (Quasar) or 4 (4row_arch)");
    // MATH drains the preceding math instructions so their source-bank release has landed before
    // SRCB_VLD tests the bank that MOVD2B will write.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
#pragma GCC unroll 4
    for (const auto row : fpu_row_offsets<MAX_FACE_R_DIM>())
    {
        if (face_row_group_present(row, face_dest_rows))
        {
            TTI_MOVD2B(p_mov::DEST_NORM, row, addrmod, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
        }
    }
}

/**
 * @brief Copy one face of the reused dest register into the source register the binary op reads next.
 *
 * @tparam binary_reuse_dest: Which source register dest reuses, values = <DEST_TO_SRCA/DEST_TO_SRCB>.
 * @param face_dest_rows: Dest rows one face occupies, including the sparse 8-row minimum of short faces.
 * @note Call @ref _llk_math_eltwise_binary_init_ with the same reuse type and tile shape before this function;
 *       it programs the ADDR_MOD_3 slot the moves issue.
 */
template <EltwiseBinaryReuseDestType binary_reuse_dest>
inline void eltwise_binary_reuse_dest_as_src(const std::uint32_t face_dest_rows)
{
    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA)
    {
        move_d2a_fixed_face(ADDR_MOD_3, face_dest_rows);
    }
    else if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        move_d2b_fixed_face(ADDR_MOD_3, face_dest_rows);
    }
}

/**
 * @brief Copy a whole four-face tile of 16-row faces of the reused dest register into the source register the binary op reads next, after one drain.
 *
 * @tparam binary_reuse_dest: Which source register dest reuses, values = <DEST_TO_SRCA/DEST_TO_SRCB>.
 * @tparam ADDRMOD: Address-mod slot the moves issue; it must step no counter, so the dest counter stays at the tile start.
 * @note Call @ref _llk_math_eltwise_binary_init_ with the same reuse type and a four-face tile shape before this function.
 */
template <EltwiseBinaryReuseDestType binary_reuse_dest, std::uint8_t ADDRMOD>
inline void eltwise_binary_reuse_dest_tile_as_src()
{
    static_assert(ELTWISE_MATH_ROWS == 8 || ELTWISE_MATH_ROWS == 4, "eltwise_binary_reuse_dest_tile_as_src supports MATH_ROWS of 8 (Quasar) or 4 (4row_arch)");
    constexpr std::uint32_t TILE_ROWS = ckernel::trisc::NUM_FACES * MAX_FACE_R_DIM;
    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA)
    {
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCA_VLD);
#pragma GCC unroll 16
        for (const auto row : fpu_row_offsets<TILE_ROWS>())
        {
            TTI_MOVD2A(p_mov::DEST_NORM, row, ADDRMOD, FPU_MOV_ROWS, row);
        }
    }
    else if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
#pragma GCC unroll 16
        for (const auto row : fpu_row_offsets<TILE_ROWS>())
        {
            TTI_MOVD2B(p_mov::DEST_NORM, row, ADDRMOD, FPU_MOV_ROWS, p_movd2b::TRANSPOSE_OFF, row);
        }
    }
}

} // namespace ckernel::math

namespace ckernel
{

/**
 * @brief Dvalids the unpack side of a reuse-Dest binary op gives per tile, which the math side consumes through its Dest to source moves.
 *
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @return 1 for a four-face tile, the number of faces otherwise.
 */
inline std::uint32_t eltwise_binary_reuse_dest_dvalids_per_tile(const TensorShape& tensor_shape)
{
    return tensor_shape.total_num_faces() == trisc::NUM_FACES ? 1u : tensor_shape.total_num_faces();
}

} // namespace ckernel
