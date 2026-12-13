// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The SFPU functions (the vec_ calls) as data: which function, in which form, on which region of each tile, driven
// from which thread. Arch-independent: the Compute API names a function, the arch's Resolver (resolver/vec.h) says
// which forms and regions it has and puts them in the MathPlan (vec, vec_form, vec_region), and the arch's llk-lib
// picks the SFPI code (llk_lib/vec/<function>.h).
//
// The list is open: a function is added with one entry here and the steps in llk_lib/vec.h ("Adding a function").
//
// vec_modifiers and vec_call live here, not in resolver/modifiers.h, so that the vec family is one file to extend
// (a deviation of place only: the spec puts every op's modifier struct in modifiers.h).

#include <cstdint>

#include "tensor/tensor.h"

namespace llk
{

enum class VecFunction : std::uint16_t
{
    None,
    Square,     // x * x
    Fill,       // every datum set to a scalar
    Hardtanh,   // min(max(x, lo), hi) (1.0's clamp_tile)
    AddScalar,  // x + s
    MulScalar,  // x * s
    Exp,        // e^(input_scale x) (vec_modifiers: form, clamp_input, input_scale)
    Rsqrt,      // 1 / sqrt(x)
    GeluTanh,   // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) (1.0's gelu_tanh_tile)
    Reciprocal, // 1 / x
    Silu,       // x / (1 + e^-x) (x * sigmoid(x))
    Sin,        // sin(x)
    Cos,        // cos(x)
    ReduceMax,  // each row's max into its column 0 (vec_reduce<{.kind = Max}>)
    ReduceSum,  // each row's sum into its column 0 (vec_reduce<{.kind = Sum}>)
    // vec_welford's two steps (compute_api/vec_welford.h): their own OpApi and walk, the driver's configure.
    Welford,         // fold each row of tiles into a running mean / M2 per column
    WelfordFinalize, // mean and M2 / n into row 0
    // vec_typecast's conversions (resolver/vec_typecast.h picks one from the format pair; no vec_ call names them):
    TypecastFp16b, // a float in a 32-bit Dest rounded to bf16, nearest even, the low half cleared
    TypecastUInt8, // a float in a 32-bit Dest to its integer part, wrapped to 8 bits, as a 32-bit integer
    // vec_ternary's functions of three Dest tensors (compute_api/vec_ternary.h): their own OpApi, the driver's configure.
    Addcmul, // a + v * b * c
    Lerp,    // a + w * (b - a)
};

// Which of a function's algorithms runs. Every function has Exact; the Resolver says which others it has.
enum class VecForm : std::uint8_t
{
    Exact,
    Fast,
    Polynomial
};

// Which datums of each tile the function rewrites; the others keep their values.
enum class VecRegion : std::uint8_t
{
    All,                 // every datum (1.0's VectorMode::RC)
    LeftFaces,           // faces 0 and 2: tile columns 0..15, every row (1.0's VectorMode::C); holds column 0
    LeftFacesEvenColumns // the even columns of faces 0 and 2: half the iterations of LeftFaces
};

inline constexpr std::uint32_t vec_fp32_one = 0x3F800000; // 1.0f

// The form of a vec_ call. One struct for every function; what a function does not have is refused by accepts.
struct vec_modifiers
{
    VecForm form     = VecForm::Exact;
    VecRegion region = VecRegion::All;
    Thread thread    = Thread::Math; // the thread that drives the SFPU: Math or Pack
    // true: the result is right for every input. false: the caller keeps the input in the form's range (exp's Fast
    // form has only false: 1.0's InputClamping::None, right for input_scale x in [-88, 0.72], negative below).
    bool clamp_input = true;
    // exp only: e^(input_scale x), FP32 bits known at compile time. Fast folds it into its constants as an FP32;
    // Exact and Polynomial multiply by its bf16 (the high half, as 1.0's callers pass `scale_fp32 >> 16`).
    std::uint32_t input_scale = vec_fp32_one;
    // Compile-time configured state (spec A1, scope form): the driving thread's SFPU still holds this call's
    // configuration (an llk::prepare_vec or an earlier call of the same plan, no other SFPU configure since).
    bool kept = false;
};

// What a vec_ call hands the Resolver as its Mods: the function it names, and its modifiers.
struct vec_call
{
    VecFunction function = VecFunction::None;
    vec_modifiers mods   = {};
};

} // namespace llk
