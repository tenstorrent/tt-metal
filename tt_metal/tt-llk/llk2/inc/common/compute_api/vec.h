// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The SFPU functions: vec_<function>(acc, scalars...) runs the function on every tile of the Dest tensor acc, in
// place, and returns acc owned by Sfpu on the thread that drove it. No L1 address is read.
//
//   y = vec_square(acc);                                              // x * x
//   y = vec_mul_scalar(acc, s);                                       // x * s
//   y = vec_hardtanh<vec_modifiers {.thread = Thread::Pack}>(acc, lo, hi);   // on the pack thread's SFPU
//   y = vec_add_scalar<vec_modifiers {.region = VecRegion::LeftFaces}>(acc, s);  // tile columns 0..15 only
//
// The calls and their scalars (each an FP32 bit pattern, as 1.0's *_tile calls take them):
//   vec_square(acc)                 1.0 square_tile
//   vec_fill(acc, v)                1.0 fill_tile (the float's bits), fill_tile_bitcast
//   vec_hardtanh(acc, lo, hi)       1.0 clamp_tile: min(max(x, lo), hi)
//   vec_add_scalar(acc, s)          1.0 add_unary_tile
//   vec_mul_scalar(acc, s)          1.0 mul_unary_tile
//   vec_exp(acc)                    1.0 exp_tile, exp_packthread_tile, SDPA's exp_tile_first_column (below)
//   vec_rsqrt(acc)                  1.0 rsqrt_tile (RsqrtMode::Default); .form = Fast is 1.0's APPROX (math_approx_mode)
//   vec_gelu_tanh(acc)              1.0 gelu_tanh_tile (fast = false): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
//   vec_recip(acc)                  1.0 recip_tile (All, LeftFaces = VectorMode::C), SDPA's recip_tile_first_column
//                                   (LeftFacesEvenColumns); .form = Fast is 1.0's approximate form (llk_lib/vec/recip.h)
//   vec_silu(acc)                   1.0 silu_tile: x * sigmoid(x) (llk_lib/vec/silu.h)
//   vec_sin(acc), vec_cos(acc)      1.0 sin_tile, cos_tile (inits sin_tile_init, cos_tile_init)
//   vec_reduce<{.kind}>(acc)        1.0 sfpu_reduce<MAX | SUM, format, REDUCE_ROW>(i) (one tile), below
// Their inits (square_tile_init, fill_tile_init, clamp_tile_init, binop_with_scalar_tile_init, exp_tile_init,
// exp_packthread_tile_init, rsqrt_tile_init, gelu_tanh_tile_init, recip_tile_init, silu_tile_init, sfpu_reduce_init,
// and the first-column reciprocal's llk_math_eltwise_unary_sfpu_init + sfpu_reciprocal_init) have no 2.0 call: every
// vec_ call configures the SFPU itself.
//
// Modifiers (vec_modifiers, resolver/vec_function.h), one struct for every call; what a function does not have is
// refused at compile time (resolver/vec.h, vec_traits):
//   .form    Exact (default); Fast / Polynomial for the functions that have them (exp: Fast, Polynomial; rsqrt: Fast;
//            recip: Fast)
//   .region  All (default); LeftFaces: faces 0 and 2, tile columns 0..15 (1.0's VectorMode::C), where a reduce leaves
//            column 0; LeftFacesEvenColumns: their even columns (the first-column forms: exp, recip)
//   .thread  Thread::Math (default) or Thread::Pack: the thread whose SFPU runs it. The call acquires acc for the
//            SFPU on that thread (math: STALLWAIT for the FPU; pack: math posts, pack waits), so moving a function
//            to pack needs no other change. Calls that may overlap in time should name the same thread.
//   .clamp_input, .input_scale   exp only (below); the other calls take the defaults
//
// vec_exp<M>(acc): e^(s x), s = M.input_scale (FP32 bits, default 1.0), against 1.0:
//   vec_exp(acc)                                                     exp_tile<false>(i), exp_tile_init<false>
//   vec_exp<{.input_scale = s}>(acc)                                 exp_tile<false, true>(i, RC, s >> 16)
//   vec_exp<{.form = Fast, .thread = Pack, .clamp_input = false, .input_scale = s}>(acc)
//                                       exp_packthread_tile<true, false, InputClamping::None, 32>(i, None) after
//                                       exp_packthread_tile_init<true, s, InputClamping::None> (SDPA's P = exp)
//   vec_exp<{.form = Polynomial, .region = LeftFacesEvenColumns, .input_scale = s}>(acc)
//                                       SDPA's exp_tile_first_column<false, s >> 16>(i) (its row statistics)
// Exact: All or LeftFaces, either Dest mode; Fast: All, 16-bit Dest, clamp_input = false only (right for s x in
// [-88, 0.72], negative below: pack with ReLU); Polynomial: LeftFacesEvenColumns. Exact and Polynomial multiply by
// bf16(s) (s's high half); Fast folds the FP32 s into its constants.
//
// vec_reduce<reduce_modifiers {.kind = Max | Sum}>(acc): each row of each tile of acc reduced into its column 0, on the
// math thread's SFPU at the Dest's full width (Float32 Dest: no Src rounding, unlike reduce). acc is [R, 1] tiles;
// only column 0 holds the result (the even columns of faces 0 and 2 hold other rows' results, the rest keeps its
// input), as 1.0's sfpu_reduce<MAX | SUM, Float32, REDUCE_ROW> (SDPA_EXACT_FP32_ROW_MAX, softmax's fp32 path).
//
// acc: a Dest tensor (a ring tensor, a tile of one, or a run-time number of its tile rows, or of the tile columns of
// one tile row), contiguous, in the kernel's Dest format (Float16_b, or Float32 with LLK2_DEST_FP32).

#include <cstdint>

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec.h"
#include "resolver/modifiers.h"
#include "resolver/vec.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

namespace detail
{

// The body every vec_ call shares: the function Call names, on the region of every tile of acc, in place.
template <vec_call Call, const auto& D, class RD, class... Scalars>
inline __attribute__((always_inline)) auto vec(const Tensor<D, RD>& acc, const Scalars... scalars)
{
    constexpr Accepts ok = accepted_parts<vec_op, D, D, Call>;
    static_assert(ok.storage, "the vec_ calls take a Dest tensor and rewrite it in place");
    static_assert(ok.tiles, "the vec_ calls take 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.shapes, "vec_reduce takes one tile column ([R, 1]). Not ported: 1.0's cross-tile row reduce (ct_dim > 1)");
    static_assert(ok.layout, "the vec_ calls take a contiguous Dest tensor. Not ported: a window of a wider Dest grid");
    static_assert(ok.formats, "the vec_ calls take Float16_b or Float32 in Dest. Not ported: FP16 and integer Dest tensors");
    static_assert(
        ok.modifiers,
        "the vec_ calls take a function in a form and on a region it has (resolver/vec.h vec_traits; exp: Exact on All "
        "or LeftFaces, Fast on All with a 16-bit Dest and clamp_input = false, Polynomial on LeftFacesEvenColumns; "
        "clamp_input and input_scale for exp only: vec_combination_ok), driven from the math or the pack thread");
    static_assert(ok.dest_mode, "the vec_ calls take the kernel's Dest format: Float32 with LLK2_DEST_FP32, else Float16_b");
    static_assert(ok.runtime, "the vec_ calls take a run-time size as tile rows, or as the tile columns of one tile row");
    constexpr const Resolved& r = resolved<vec_op, D, D, Call>;

    llk_lib::acquire<Call.mods.thread, Exu::Sfpu, D>();
    const auto counts = work_counts<r.work>(acc, acc);
    llk_lib::vec<Call.mods.thread, r.plan, Call.mods.kept>(counts, acc.address, scalars...);
    return as_owned<Call.mods.thread, Exu::Sfpu>(acc);
}

} // namespace detail

// Compile-time configured state (spec A1, scope form): configure the SFPU of M.thread for function F on a Dest
// tensor of spec D now (e.g. before a loop, before any wait); later calls of that plan run with .kept = true, with
// no other SFPU configure on the thread in between.
template <VecFunction F, vec_modifiers M, const auto& D>
inline __attribute__((always_inline)) void prepare_vec()
{
    static_assert(!M.kept, "prepare_vec: the modifiers of the configuring call");
    constexpr const Resolved& r = resolved<vec_op, D, D, vec_call {F, M}>;
    llk_lib::vec_prepare<M.thread, r.plan>();
}

// x * x.
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_square(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Square, M}>(acc);
}

// Every datum set to value (FP32 bits).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_fill(const Tensor<D, RD>& acc, const std::uint32_t value)
{
    return detail::vec<vec_call {VecFunction::Fill, M}>(acc, value);
}

// min(max(x, lo), hi) (FP32 bits).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_hardtanh(const Tensor<D, RD>& acc, const std::uint32_t lo, const std::uint32_t hi)
{
    return detail::vec<vec_call {VecFunction::Hardtanh, M}>(acc, lo, hi);
}

// x + s (FP32 bits).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_add_scalar(const Tensor<D, RD>& acc, const std::uint32_t s)
{
    return detail::vec<vec_call {VecFunction::AddScalar, M}>(acc, s);
}

// x * s (FP32 bits).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_mul_scalar(const Tensor<D, RD>& acc, const std::uint32_t s)
{
    return detail::vec<vec_call {VecFunction::MulScalar, M}>(acc, s);
}

// e^(input_scale x), in the form M names (see above).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_exp(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Exp, M}>(acc);
}

// 1 / sqrt(x). .form: Exact (1.0 rsqrt_tile without APPROX) or Fast (with APPROX).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_rsqrt(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Rsqrt, M}>(acc);
}

// GELU, tanh approximation (1.0's gelu_tanh_tile with fast = false, bit-exact in either Dest mode).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_gelu_tanh(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::GeluTanh, M}>(acc);
}

// 1 / x.
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_recip(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Reciprocal, M}>(acc);
}

// x * sigmoid(x) (1.0 silu_tile; its silu_tile_init has no 2.0 call). Exact only, either Dest mode, All or LeftFaces.
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_silu(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Silu, M}>(acc);
}

// sin(x), cos(x) (1.0's sin_tile, cos_tile; one form, whatever the kernel's approx mode).
template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_sin(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Sin, M}>(acc);
}

template <vec_modifiers M = vec_modifiers {}, const auto& D, class RD>
inline auto vec_cos(const Tensor<D, RD>& acc)
{
    return detail::vec<vec_call {VecFunction::Cos, M}>(acc);
}

// Each row's max or sum into its column 0 (above). Math thread only, as 1.0's sfpu_reduce.
template <reduce_modifiers M = reduce_modifiers {}, const auto& D, class RD>
inline auto vec_reduce(const Tensor<D, RD>& acc)
{
    constexpr VecFunction f = M.kind == ReduceKind::Max ? VecFunction::ReduceMax : VecFunction::ReduceSum;
    return detail::vec<vec_call {f, vec_modifiers {}}>(acc);
}

} // namespace llk
