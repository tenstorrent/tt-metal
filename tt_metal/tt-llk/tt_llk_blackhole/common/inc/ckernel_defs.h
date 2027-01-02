// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "llk_defs.h"
#include "tensix.h"
#include "tensix_types.h"

namespace ckernel
{

/**
 * @brief Whether the Src zero-substitution flag (ALU_ACC_CTRL_Zero_Flag_disabled_src) must be
 *        disabled (written 1) for the given SrcA/SrcB destination formats.
 *
 * While the flag is clear (its reset state), MOVA2D / MOVB2D flush any SrcA/SrcB datum whose low
 * 8 bits are zero to 0 (FlushDenormals; see MOVA2D.md `if (FlushDenormals && !(SrcAVal & 0xff))`).
 * For the floating-point Src layout the low 8 bits are the exponent, and a zero exponent denotes a
 * subnormal, which the HW does not support and therefore rounds to zero.
 *
 * UInt16 is the HW "Integer 16" format and the only 16-bit integer unpacker destination format. It
 * shares the Src bit layout, so its low byte is the integer's low magnitude bits, NOT an exponent.
 * A legitimate value such as 256 (0x0100) has a zero low byte and would be silently flushed to 0,
 * destroying the high magnitude bits. Disabling the flag suppresses the flush so 16-bit integer
 * data survives the move into Dst.
 *
 * @param srca_dst_format Destination data format of SrcA.
 * @param srcb_dst_format Destination data format of SrcB.
 * @return true when either operand is UInt16, in which case the flag must be disabled.
 *
 * @note ISA (paths are in the tt-isa-documentation repo): Blackhole/TensixTile/TensixCoprocessor/MOVA2D.md (FlushDenormals branch) and
 *       SrcASrcB.md (the "Integer 16" note).
 */
inline bool requires_disabled_src_zero_flag(const std::uint32_t srca_dst_format, const std::uint32_t srcb_dst_format)
{
    return (srca_dst_format == static_cast<std::uint32_t>(DataFormat::UInt16)) || (srcb_dst_format == static_cast<std::uint32_t>(DataFormat::UInt16));
}

// Source register selector, written into instruction fields (e.g. UNPACR Unpack_block_selection).
// Plain integer constants rather than an enum class so they can be used directly as encoding values.
struct p_srcs
{
    constexpr static std::uint32_t SrcA = 0;
    constexpr static std::uint32_t SrcB = 1;
    constexpr static std::uint32_t SrcC = 2;
};

enum class Unpackers
{
    Unp0   = 0,
    Unp1   = 1,
    UnpAll = 2
};

enum class DstStart
{
    StartZero = 0,
    StartHalf = 1
};

enum class DstClear
{
    ClearRow    = 0,
    Clear16Rows = 1,
    ClearHalf   = 2,
    ClearFull   = 3
};

enum class ThreadId
{
    BriscThreadId  = 0,
    UnpackThreadId = 1,
    MathThreadId   = 2,
    PackThreadId   = 3
};

enum class DataLayout
{
    TILE      = 0,
    ROW_MAJOR = 1
};

enum class DstTileShape
{
    Tile32x32 = 0,
    Tile32x16 = 1,
    Tile16x16 = 2
};

enum class UnpackDestination
{
    SrcRegs = 0,
    DestReg = 1
};

enum class register_space_e
{
    TDMA_REGS     = 0x0,
    LOCAL_REGS    = 0x1,
    ADDR_COUNTERS = 0x2
};

enum class SortDir : bool
{
    ArgMax = false,
    ArgMin = true,
};

constexpr std::uint32_t FACE_HEIGHT = 16;
constexpr std::uint32_t FACE_WIDTH  = 16;
constexpr std::uint32_t TILE_HEIGHT = 32;
constexpr std::uint32_t TILE_WIDTH  = 32;

constexpr std::uint32_t FACE_R_DIM = FACE_HEIGHT;
constexpr std::uint32_t FACE_C_DIM = FACE_WIDTH;

constexpr std::uint32_t TILE_R_DIM = TILE_HEIGHT;
constexpr std::uint32_t TILE_C_DIM = TILE_WIDTH;

constexpr std::uint32_t TILE_NUM_FACES = ((TILE_R_DIM * TILE_C_DIM) / (FACE_R_DIM * FACE_C_DIM));

constexpr std::uint32_t DEST_NUM_TILES_FP16      = (DEST_REGISTER_FULL_SIZE * DEST_FACE_WIDTH) / (TILE_HEIGHT * TILE_HEIGHT);
constexpr std::uint32_t DEST_NUM_TILES_FP16_HALF = DEST_NUM_TILES_FP16 / 2;
static_assert((DEST_NUM_TILES_FP16 & (DEST_NUM_TILES_FP16 - 1)) == 0);

// Number of bits used to represent data format in unpacker/packer config.
// The reason we keep only the bottom 4 bits is because the HW only has 4 bits to represent the dataformat.
// Essentially, only using the bottom 4 bits when programming the HW dataformats is not a bug, because
// the higher bits should be used to program other registers.
// Also, uint32 does not require special handling because both int32 and uint32 are stored the same way in DEST
// (just the highest bit is interpreted as a sign bit vs. a magnitude bit by the user). So when the packer
// needs to read DEST in order to pack the data out it reads the same data either way and just moves 32bits in both cases.
// Uint8 requires special handling because when int8 is put into DEST, the sign bit actually gets put
// to the MSB of the 32bit container, rather than to bit 8. So for int8 the packer will read the 7 LSBs + 1 MSB,
// but for uint8 the packer will read the 8 LSBs.
constexpr std::uint32_t DATA_FORMAT_BIT_COUNT = 4;
// Mask to extract data format bits
constexpr std::uint32_t DATA_FORMAT_CONFIG_MASK = (1 << DATA_FORMAT_BIT_COUNT) - 1;

// For instructions that address lower/upper 16 bits of a register
#define LO_16(REG) (2 * (REG))
#define HI_16(REG) (2 * (REG) + 1)

// Helper function to convert to underlying type
// e.g. to_underlying(MathFidelity::HiFi4) -> 4 (underlying type of MathFidelity is std::uint8_t)
template <typename T>
constexpr auto to_underlying(T t) noexcept
{
    return static_cast<std::underlying_type_t<T>>(t);
}

template <ThreadId thread_id>
constexpr bool IS_TRISC_THREAD = thread_id == ThreadId::MathThreadId || thread_id == ThreadId::PackThreadId || thread_id == ThreadId::UnpackThreadId;

inline constexpr std::uint32_t masked_data_format(std::uint32_t data_format)
{
    return data_format & DATA_FORMAT_CONFIG_MASK;
}

// Low bits that tell the formats a CB can hold apart. One bit wider than the hardware field, see DATA_FORMAT_CONFIG_MASK.
constexpr std::uint32_t DATA_FORMAT_ENCODING_MASK = 0x1F;

// Set of data formats, one bit per DATA_FORMAT_ENCODING_MASK encoding. Skips the Invalid entries of unconfigured CBs.
// Lets a caller that knows which formats a kernel uses fold the branches for the others.
constexpr std::uint32_t ANY_DATA_FORMAT = 0xFFFFFFFF;

template <typename T, std::size_t N>
constexpr std::uint32_t data_format_set(const T (&formats)[N])
{
    std::uint32_t set = 0;
    for (const T format : formats)
    {
        if (static_cast<std::uint32_t>(format) != to_underlying(DataFormat::Invalid))
        {
            set |= 1u << (static_cast<std::uint32_t>(format) & DATA_FORMAT_ENCODING_MASK);
        }
    }
    return set;
}

// True when the set may hold a format that satisfies the predicate.
template <typename Predicate>
constexpr bool may_contain_format(const std::uint32_t set, const Predicate predicate)
{
    for (std::uint32_t format = 0; format <= DATA_FORMAT_ENCODING_MASK; format++)
    {
        if (((set >> format) & 1) && predicate(format))
        {
            return true;
        }
    }
    return false;
}

constexpr bool may_contain_format(const std::uint32_t set, const DataFormat format)
{
    return (set >> (to_underlying(format) & DATA_FORMAT_ENCODING_MASK)) & 1;
}

constexpr std::uint32_t GET_L1_HEADERLESS_TILE_SIZE(std::uint32_t format)
{
    switch (masked_data_format(format))
    {
        case (to_underlying(DataFormat::Int32)):
        case (to_underlying(DataFormat::Float32)):
            return (4096 >> 4);
        case (to_underlying(DataFormat::Float16)):
        case (to_underlying(DataFormat::Float16_b)):
            return (2048 >> 4);
        case (to_underlying(DataFormat::Bfp8)):
        case (to_underlying(DataFormat::Bfp8_b)):
            return ((1024 >> 4) + (64 >> 4));
        case (to_underlying(DataFormat::Bfp4)):
        case (to_underlying(DataFormat::Bfp4_b)):
            return ((512 >> 4) + (64 >> 4));
        case (to_underlying(DataFormat::Bfp2)):
        case (to_underlying(DataFormat::Bfp2_b)):
            return ((256 >> 4) + (64 >> 4));
        case (to_underlying(DataFormat::Int8)):
        case (to_underlying(DataFormat::Lf8)):
        case (to_underlying(DataFormat::Fp8_e4m3)):
            return (1024 >> 4);
        default:
            return ((1024 >> 4) + (64 >> 4));
    }
}

constexpr bool IS_BFP_FORMAT(std::uint32_t format)
{
    switch (masked_data_format(format))
    {
        case (to_underlying(DataFormat::Bfp8)):
        case (to_underlying(DataFormat::Bfp8_b)):
        case (to_underlying(DataFormat::Bfp4)):
        case (to_underlying(DataFormat::Bfp4_b)):
        case (to_underlying(DataFormat::Bfp2)):
        case (to_underlying(DataFormat::Bfp2_b)):
            return true;
        default:
            return false;
    }
}

constexpr bool IS_BFP_A_FORMAT(std::uint32_t format)
{
    switch (masked_data_format(format))
    {
        case (to_underlying(DataFormat::Bfp8)):
        case (to_underlying(DataFormat::Bfp4)):
        case (to_underlying(DataFormat::Bfp2)):
            return true;
        default:
            return false;
    }
}

constexpr bool IS_A_FORMAT(std::uint32_t format)
{
    switch (masked_data_format(format))
    {
        case (to_underlying(DataFormat::Lf8)):
        case (to_underlying(DataFormat::Float16)):
        case (to_underlying(DataFormat::Bfp8)):
        case (to_underlying(DataFormat::Bfp4)):
        case (to_underlying(DataFormat::Bfp2)):
            return true;
        default:
            return false;
    }
}

// With an FP32 Dst, Blackhole MOVB2D reads SrcB as TF32, so it garbles these SrcB formats: a 5-bit exponent
// float, or an 8-bit integer. A ROW broadcast datacopy of them moves with ELWADD, so _llk_unpack_A_ publishes
// a zeroed SrcA bank per face for them, which the math thread consumes in either Dst mode.
constexpr bool row_bcast_datacopy_uses_srca(std::uint32_t srcb_format)
{
    return IS_A_FORMAT(srcb_format) || (masked_data_format(srcb_format) == to_underlying(DataFormat::Int8));
}

constexpr bool IS_8BIT_FORMAT(std::uint32_t format)
{
    // We can't use masked_data_format here since we require a whole byte for format recognition in this case
    // in order to get exactly Fp8_e4m3.
    switch (static_cast<DataFormat>(format))
    {
        case (DataFormat::Int8):
        case (DataFormat::UInt8):
        case (DataFormat::Fp8_e4m3):
        case (DataFormat::Lf8):
            return true;
        default:
            return false;
    }
}

constexpr std::uint32_t SCALE_DATUM_SIZE(std::uint32_t format, std::uint32_t datum_count)
{
    switch (static_cast<DataFormat>(masked_data_format(format)))
    {
        case DataFormat::Int32:
        case DataFormat::Float32:
            return datum_count << 2;

        case DataFormat::Float16:
        case DataFormat::Float16_b:
        case DataFormat::UInt16:
            return datum_count << 1;

        default:
            return datum_count;
    }
}

// Datum byte size from a data format's low 2 bits: Float32 -> 4, Float16 -> 2, else 1.
// Distinct from SCALE_DATUM_SIZE above: that switches on the full masked format and has no Tf32 case
// (returns 1 for Tf32), whereas this keys on (fmt & 0x3) and returns 4 for Tf32 -- the behavior
// register strides need. The two agree on every other format, so they are NOT interchangeable.
constexpr std::uint32_t datum_size_in_bytes(const std::uint32_t format)
{
    return (format & 0x3) == to_underlying(DataFormat::Float32) ? 4 : (format & 0x3) == to_underlying(DataFormat::Float16) ? 2 : 1;
}

// True if the format is Int8 or Int32 -- the formats that enable INT8 math (ALU_ACC_CTRL_INT8_math_enabled).
constexpr bool is_int8_or_int32_format(const std::uint32_t format)
{
    return (masked_data_format(format) == to_underlying(DataFormat::Int8)) || (format == to_underlying(DataFormat::Int32));
}

#define LOWER_HALFWORD(x) ((x) & 0xFFFF)
#define UPPER_HALFWORD(x) ((x) >> 16)

enum class ActivationType
{
    Celu        = 0,
    Elu         = 1,
    Gelu        = 2,
    Hardtanh    = 3,
    Hardsigmoid = 4,
};

enum class RoundingMode : std::uint8_t
{
    None  = 0,
    Trunc = 1,
    Floor = 2,
};

// Selects how a float32 SFPU result is narrowed when it is stored back into a
// bf16 DEST. Ignored when fp32 DEST accumulation is enabled, since no narrowing
// happens in that case.
enum class DstRoundingMode : std::uint8_t
{
    Default     = 0, // SFPSTORE truncates fp32->bf16 on all architectures; no software rounding
    NearestEven = 1, // IEEE 754 round-to-nearest-even, applied in software before the store
};

enum class BinaryOp : std::uint8_t
{
    ADD           = 0,
    // silu_glu has a Blackhole kernel only: the harness dispatches it on Blackhole.
    SILU_GLU = 64,
    SUB           = 1,
    MUL           = 2,
    DIV           = 3,
    RSUB          = 4,
    POW           = 5,
    XLOGY         = 6,
    RSHFT         = 7,
    LSHFT         = 8,
    LOGICAL_RSHFT = 9,
    ADD_TOP_ROW   = 10,
    LT            = 11,
    // geglu_tanh has a Blackhole kernel only: the harness dispatches it on Blackhole.
    GEGLU_TANH = 63,
    GT            = 12,
    LE            = 13,
    GE            = 14,
    EQ            = 15,
    NE            = 16,
    // Test-harness binary ops (functional coverage for metal llk_sfpu kernels that
    // have no dedicated production BinaryOp). Appended at the end so existing values
    // are unchanged.
    MAX             = 17,
    MIN             = 18,
    FMOD            = 19,
    REMAINDER       = 20,
    BITWISE_AND     = 21,
    BITWISE_OR      = 22,
    BITWISE_XOR     = 23,
    DIV_INT32       = 24,
    DIV_INT32_FLOOR = 25,
    GCD             = 26,
    LCM             = 27,
    RSUB_INT32      = 28,
    MASK            = 29,
    ATAN2           = 30,
    MUL_INT32       = 31,
    ISCLOSE         = 32,
    LOGSIGMOID      = 33,
    // Integer / format-typed binary SFPU kernels (functional coverage). Names match the
    // corresponding SfpuType enumerators so the coverage guard maps them 1:1.
    EQ_INT           = 34,
    NE_INT           = 35,
    MAX_INT32        = 36,
    MIN_INT32        = 37,
    MAX_UINT32       = 38,
    MIN_UINT32       = 39,
    REMAINDER_INT32  = 40,
    REMAINDER_UINT32 = 41,
    FMOD_INT32       = 42,
    // nextafter steps the bit pattern, so the step is one ULP of the destination format rather
    // than a fixed epsilon. bfloat16 carries its mantissa in the top 16 bits of the fp32 dest
    // register, so it needs its own variant.
    NEXTAFTER      = 43,
    NEXTAFTER_BF16 = 44,
    // LOGADDEXP, LOGADDEXP2, and COPY_DEST have no SfpuType counterpart, so their
    // inits pass a placeholder (`add1` in the test helpers, `unused` in Compute API).
    LOGADDEXP  = 45,
    LOGADDEXP2 = 46,
    // Quant family and Dest-to-Dest copy. Appended so the values above stay put.
    // The kernels are calculate_quant_int32 / requant / dequant and copy_dest_value.
    QUANT     = 47,
    REQUANT   = 48,
    DEQUANT   = 49,
    COPY_DEST = 50,
    // calculate_mask_posinf (mask_posinf_tile) and the equal_nan=True instantiation of
    // calculate_sfpu_isclose, which the MASK / ISCLOSE entries above do not reach. Not named
    // ISCLOSE_EQUAL_NAN: that is the binary_ng compute-kernel define (0/1, the
    // isclose_binary_tile template argument), and an enumerator of the same name would be
    // macro-expanded wherever both are visible.
    MASK_POSINF   = 51,
    ISCLOSE_EQNAN = 52,
    // The remaining quantization.h entry points: uint8 / int8 output (quant_init / requant_init
    // OUTPUT_FORMAT) and int8 input (requant_init / dequant_init INT8_INPUT). QUANT / REQUANT /
    // DEQUANT above are the default instantiations (OUTPUT_FORMAT = Int32, INT8_INPUT = false).
    QUANT_UINT8               = 53,
    QUANT_INT8                = 54,
    REQUANT_UINT8             = 55,
    REQUANT_INT8              = 56,
    REQUANT_INT8_IN           = 57,
    REQUANT_INT8_IN_UINT8_OUT = 58,
    REQUANT_INT8_IN_INT8_OUT  = 59,
    DEQUANT_INT8              = 60,
    // _float_to_int32_positive_ on raw fp32 words (in0 -> out), the conversion inside the pow kernels.
    FLOAT_TO_INT32_POSITIVE = 61,
    // Fused GLU / MoE-gate kernels with a Blackhole kernel only (clamped_silu_glu.h, situ_glu.h,
    // moe_gate_sqrt_softplus.h): the harness dispatches them on Blackhole.
    CLAMPED_SILU_GLU                = 65,
    SITU_GLU                        = 66,
    MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS = 67,
    // Fused BF16 backward kernels (<op>_bw_tile): x in Dest tile idst, grad in idst + 1, result in place.
    // Numbered from 100, clear of the out-of-order SILU_GLU (64) and GEGLU_TANH (63) above: an aliased
    // value would make the harness dispatch that op as a backward kernel.
    ABS_BW          = 100,
    ACOS_BW         = 101,
    ASIN_BW         = 102,
    ASINH_BW        = 103,
    ATANH_BW        = 104,
    COSH_BW         = 105,
    ELU_BW          = 106,
    ERF_BW          = 107,
    ERFINV_BW       = 108,
    EXP2_BW         = 109,
    EXPM1_BW        = 110,
    HARDSHRINK_BW   = 111,
    HARDSIGMOID_BW  = 112,
    HARDSWISH_BW    = 113,
    HARDTANH_BW     = 114,
    LEAKY_RELU_BW   = 115,
    LOG_BW          = 116,
    LOG10_BW        = 117,
    LOG1P_BW        = 118,
    LOG2_BW         = 119,
    LOG_SIGMOID_BW  = 120,
    LOGIT_BW        = 121,
    MULTIGAMMALN_BW = 122,
    RECIPROCAL_BW   = 123,
    RELU_BW         = 124,
    RELU6_BW        = 125,
    RSQRT_BW        = 126,
    SELU_BW         = 127,
    SIGMOID_BW      = 128,
    SILU_BW         = 129,
    SINH_BW         = 130,
    SOFTPLUS_BW     = 131,
    SOFTSHRINK_BW   = 132,
    SQRT_BW         = 133,
    SQUARE_BW       = 134,
    TANH_BW         = 135,
};

static_assert(
    static_cast<std::uint8_t>(BinaryOp::ABS_BW) > static_cast<std::uint8_t>(BinaryOp::SILU_GLU) &&
        static_cast<std::uint8_t>(BinaryOp::ABS_BW) > static_cast<std::uint8_t>(BinaryOp::GEGLU_TANH) &&
        static_cast<std::uint8_t>(BinaryOp::ABS_BW) > static_cast<std::uint8_t>(BinaryOp::FLOAT_TO_INT32_POSITIVE),
    "The <op>_bw BinaryOp block must not overlap the other explicitly numbered entries");
static_assert(
    static_cast<std::uint8_t>(BinaryOp::TANH_BW) - static_cast<std::uint8_t>(BinaryOp::ABS_BW) == 35, "The <op>_bw BinaryOp block is contiguous (36 entries)");

enum class PackMode : std::uint8_t
{
    Default  = 0,
    Untilize = 1,
    Tilize   = 2,
};

} // namespace ckernel
