// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "tensix.h"
#include "tensix_types.h"

// #include "ckernel_cmd.h"
// #include "ckernel_enum.h"
// #include "ckernel_ops.h"

namespace ckernel
{

// Helper function to convert to underlying type
// e.g. to_underlying(MathFidelity::HiFi4) -> 4 (underlying type of MathFidelity is std::uint8_t)
template <typename T>
constexpr auto to_underlying(T t) noexcept
{
    return static_cast<std::underlying_type_t<T>>(t);
}

// Source register selector, written into instruction fields (e.g. UNPACR Unpack_block_selection).
// Plain integer constants rather than an enum class so they can be used directly as encoding values.
struct p_srcs
{
    constexpr static std::uint32_t SrcA = 0;
    constexpr static std::uint32_t SrcB = 1;
    constexpr static std::uint32_t SrcC = 2;
};

enum class register_space_e
{
    TDMA_REGS     = 0x0,
    LOCAL_REGS    = 0x1,
    ADDR_COUNTERS = 0x2
};

// Mailbox slot index per Quasar Neo-cluster TRISC role: 0=unpack, 1=math, 2=pack, 3=isolate-sfpu.
// The ground truth for this numbering is the mailbox aperture itself -- TENSIX_MAILBOX0..3_BASE in
// quasar/tt_t6_trisc_map.h, which backs mailbox_base[4] in ckernel.h. Note hal_2xx_common.cpp's
// COMPILE_FOR_TRISC=<processor_id> is the cluster-GLOBAL id (NEO_n_COMPUTE_m = n*4 + m, see
// QuasarComputeProcessor in impl/kernels/kernel.hpp); it only agrees with this enum modulo 4.
enum class ThreadId
{
    UnpackThreadId      = 0,
    MathThreadId        = 1,
    PackThreadId        = 2,
    IsolateSfpuThreadId = 3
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
    ADD,
    SUB,
    MUL,
    DIV,
    GT,
    LT,
    LE,
    GE,
    MAX,
    MIN,
    QUANT,
    REQUANT,
    DEQUANT,
    ATAN2,
    COPY_DEST,
    LOGSIGMOID, // no longer dispatched: logsigmoid is a unary SfpuType; left so later values do not shift
    ISCLOSE,
    MASK,
    MASK_POSINF,
    INT_MASK,
    FMOD,
    REMAINDER,
    POW,
    BITWISE_AND,
    BITWISE_OR,
    BITWISE_XOR,
    FMOD_INT32,
    REMAINDER_INT32,
    RSUB_INT32,
    DIV_INT32,
    DIV_INT32_FLOOR,
    INT_SUM_ADD,
    CLAMPED_SILU_GLU,
    SITU_GLU,
    REMAINDER_UINT32,
    LGAMMA_STIRLING_FP32,
    ADD_TOP_ROW,
    RSHFT,
    LSHFT,
    LOGICAL_RSHFT,
    LOGADDEXP,
    LOGADDEXP2,
    GCD,
    LCM,
    RESHUFFLE_ROWS,
    RSUB,
    MUL_SM_SHIFT23,
    GEGLU_TANH,
    MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS,
    XLOGY,
    NEXTAFTER,
    NEXTAFTER_BF16,
    // The 8-bit quantization.h entry points (UInt8 / Int8 output, int8 input), named as on Blackhole.
    // QUANT / REQUANT / DEQUANT above are the Int32 ones.
    QUANT_UINT8,
    QUANT_INT8,
    REQUANT_UINT8,
    REQUANT_INT8,
    REQUANT_INT8_IN,
    REQUANT_INT8_IN_UINT8_OUT,
    REQUANT_INT8_IN_INT8_OUT,
    DEQUANT_INT8,
    // Fused BF16 backward kernels (<op>_bw_tile): x in Dest tile idst, grad in idst + 1, result in place.
    ABS_BW,
    ACOS_BW,
    ASIN_BW,
    ASINH_BW,
    ATANH_BW,
    COSH_BW,
    ELU_BW,
    ERF_BW,
    ERFINV_BW,
    EXP2_BW,
    EXPM1_BW,
    HARDSHRINK_BW,
    HARDSIGMOID_BW,
    HARDSWISH_BW,
    HARDTANH_BW,
    LEAKY_RELU_BW,
    LOG_BW,
    LOG10_BW,
    LOG1P_BW,
    LOG2_BW,
    LOG_SIGMOID_BW,
    LOGIT_BW,
    MULTIGAMMALN_BW,
    RECIPROCAL_BW,
    RELU_BW,
    RELU6_BW,
    RSQRT_BW,
    SELU_BW,
    SIGMOID_BW,
    SILU_BW,
    SINH_BW,
    SOFTPLUS_BW,
    SOFTSHRINK_BW,
    SQRT_BW,
    SQUARE_BW,
    TANH_BW,
    COPY_DEST_ROWS,
    COPY_DEST_ROW,
};

enum class DataLayout
{
    TILE      = 0,
    ROW_MAJOR = 1
};

enum class ActivationType
{
    Celu        = 0,
    Elu         = 1,
    Gelu        = 2,
    Hardtanh    = 3,
    Hardsigmoid = 4,
};

// Rounding applied to an SFPU float result (rdiv), as on Blackhole.
enum class RoundingMode : std::uint8_t
{
    None  = 0,
    Trunc = 1,
    Floor = 2,
};

// For instructions that address lower/upper 16 bits of a register
#define LO_16(REG) (2 * (REG))
#define HI_16(REG) (2 * (REG) + 1)

constexpr std::uint32_t FACE_HEIGHT = 16;
constexpr std::uint32_t FACE_WIDTH  = 16;
constexpr std::uint32_t TILE_HEIGHT = 32;
constexpr std::uint32_t TILE_WIDTH  = 32;

constexpr std::uint32_t FACE_R_DIM = FACE_HEIGHT;
constexpr std::uint32_t FACE_C_DIM = FACE_WIDTH;

constexpr std::uint32_t TILE_R_DIM = TILE_HEIGHT;
constexpr std::uint32_t TILE_C_DIM = TILE_WIDTH;

constexpr std::uint32_t TILE_NUM_FACES = ((TILE_R_DIM * TILE_C_DIM) / (FACE_R_DIM * FACE_C_DIM));

// Number of 32x32 tiles that fit in 16bit mode dest register for DstSync::Full and DstSync::Half
constexpr std::uint32_t DEST_NUM_TILES_FP16      = (DEST_REGISTER_FULL_SIZE * DEST_FACE_WIDTH) / (TILE_HEIGHT * TILE_HEIGHT);
constexpr std::uint32_t DEST_NUM_TILES_FP16_HALF = DEST_NUM_TILES_FP16 / 2;
static_assert((DEST_NUM_TILES_FP16 & (DEST_NUM_TILES_FP16 - 1)) == 0);

} // namespace ckernel
