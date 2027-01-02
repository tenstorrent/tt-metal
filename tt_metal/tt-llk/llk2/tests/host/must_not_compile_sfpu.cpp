// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Must-not-compile cases for the OP-SFPU-* functions of CONTRACT.md §6 (ops 24-52 except the topk family and
// typecast / rand / reduce / triangle_solve, which have their own files). Each -DCASE=<n> holds one call the Compute
// API must refuse; python_tests/test_llk2_host_sfpu.py builds it (-fsyntax-only) and checks that the build fails with
// the case's sentence. CASE=0 holds only accepted calls (the Qwen usages) and must compile in both Dest modes.

#include <cstdint>

#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

using namespace llk;
using F = DataFormat;

namespace
{

template <std::uint32_t H, std::uint32_t W, F Fmt>
auto l1(std::uint32_t a = 0x10000)
{
    return l1_tensor<H, W, Fmt>(a);
}

template <std::uint32_t H, std::uint32_t W, F Fmt>
auto dst(std::uint32_t r = 0)
{
    return dst_tensor<H, W, Fmt>(r);
}

constexpr F D = kernel_dest_format; // Float16_b (16-bit Dest) or Float32 (32-bit Dest)

inline constexpr std::uint32_t inv_w   = 0x3A800000u; // 1/4096: layernorm / reduce post-mul (mul_unary_tile)
inline constexpr std::uint32_t scale_8 = 0x3E000000u; // 0.125: sdpa exp scale

} // namespace

void kernel()
{
#if CASE == 0 // positive control: the Qwen usages, accepted in both Dest modes
    const auto a = dst<32, 32, D>(0);
    const auto b = dst<32, 32, D>(64);
    const auto c = dst<32, 32, D>(128);
    (void)vec_rsqrt<vec_modifiers {.region = Region::LeftFaces}>(a); // layernorm_sharded rsqrt_tile(VectorMode::C)
    (void)vec_exp(a);
    (void)vec_exp<vec_modifiers {.input_scale = scale_8}>(a);
    (void)vec_sigmoid(a);
    (void)vec_recip(a);
    (void)vec_silu<vec_modifiers {.thread = Thread::Pack}>(a); // qkv_causal_conv1d silu_tile_pack
    (void)vec_fill(a, 0xFF800000u);
    (void)vec_fill(a, ct<0u> {});
    (void)vec_softplus(a, 0x3F800000u, 0x3F800000u, 0x41A00000u);
    (void)vec_round<vec_modifiers {.round = RoundMode::Floor}>(a);
    (void)vec_round<vec_modifiers {.round = RoundMode::Nearest}>(a, 2u);
    (void)vec_square(a);
    (void)vec_negative(a);
    (void)vec_abs(a);
    (void)vec_mul(a, inv_w);
    (void)vec_mul(a, ct<inv_w> {});
    (void)vec_mul(a, b);
    (void)vec_add(a, 0x3F800000u);
    (void)vec_add(a, b);
    (void)vec_sub(a, b);
    (void)vec_sub(a, 0x3F800000u);
    (void)vec_max(a, b);
    (void)vec_max(a, 0x42C80000u); // topk_route_prep unary_max_tile(j, CLAMP_BITS)
    (void)vec_min(a, b);
    (void)vec_compare<vec_modifiers {.compare = CompareOp::Eq}>(a, b);
    (void)vec_compare<vec_modifiers {.compare = CompareOp::Lt}>(a, b);
    (void)vec_where(a, b, c);
    (void)vec_where(vec_fill(b, 0u), b, c);
#if LLK2_DEST_FP32 == 1
    const auto i = dst<32, 32, F::Int32>(0);
    const auto j = dst<32, 32, F::Int32>(64);
    (void)vec_min(i, j);                                               // reduce.cpp binary_min_int32_tile
    (void)vec_compare<vec_modifiers {.compare = CompareOp::Eq}>(i, j); // eq_int_tile<Int32>
    (void)vec_add(i, j);                                               // add_int_tile
    (void)vec_fill(i, 0xFFFFFFF9u);                                    // fill_tile_int<Int32>
    (void)vec_where(i, j, dst<32, 32, F::Int32>(128));                 // where_tile<Int32>
    (void)vec_where(dst<32, 32, F::UInt32>(0), dst<32, 32, F::UInt32>(64), dst<32, 32, F::UInt32>(128));
    (void)vec_max(i, std::uint32_t {7});
#endif
#elif CASE == 1  // OP-VEC-FORMATS (LLK2_DEST_FP32=1): integer vec_mul is not in this freeze (D-16)
    (void)vec_mul(dst<32, 32, F::Int32>(0), dst<32, 32, F::Int32>(64));
#elif CASE == 2  // OP-VEC-FORMATS (LLK2_DEST_FP32=1): exp has no integer body
    (void)vec_exp(dst<32, 32, F::Int32>(0));
#elif CASE == 3  // OP-VEC-FORMATS (LLK2_DEST_FP32=1): rsqrt has no integer body
    (void)vec_rsqrt(dst<32, 32, F::UInt32>(0));
#elif CASE == 4  // OP-SFPU-ADD modifiers: .compare on a non-compare function
    (void)vec_add<vec_modifiers {.compare = CompareOp::Eq}>(dst<32, 32, D>(0), dst<32, 32, D>(64));
#elif CASE == 5  // OP-SFPU-EXP modifiers: .round on a non-round function
    (void)vec_exp<vec_modifiers {.round = RoundMode::Floor}>(dst<32, 32, D>(0));
#elif CASE == 6  // OP-SFPU-RECIP modifiers: .input_scale on a function other than exp
    (void)vec_recip<vec_modifiers {.input_scale = scale_8}>(dst<32, 32, D>(0));
#elif CASE == 7  // OP-SFPU-COMPARE: no .compare
    (void)vec_compare(dst<32, 32, D>(0), dst<32, 32, D>(64));
#elif CASE == 8  // OP-SFPU-ROUND: no .round
    (void)vec_round(dst<32, 32, D>(0));
#elif CASE == 9  // OP-SFPU-ROUND: decimals with a mode other than Nearest
    (void)vec_round<vec_modifiers {.round = RoundMode::Floor}>(dst<32, 32, D>(0), 2u);
#elif CASE == 10 // OP-SFPU-COMPARE: other of a different shape
    (void)vec_compare<vec_modifiers {.compare = CompareOp::Lt}>(dst<32, 32, D>(0), dst<32, 64, D>(64));
#elif CASE == 11 // OP-SFPU-MAX: other in L1
    (void)vec_max(dst<32, 32, D>(0), l1<32, 32, F::Float16_b>());
#elif CASE == 12 // OP-SFPU-WHERE: on_false of another format
    (void)vec_where(dst<32, 32, F::Float16_b>(0), dst<32, 32, F::Float16_b>(64), dst<32, 32, F::UInt16>(128));
#elif CASE == 13 // OP-SFPU-MUL: a float scalar (scalars are bit patterns)
    (void)vec_mul(dst<32, 32, D>(0), 0.25f);
#elif CASE == 14 // OP-SFPU-FILL: a float value (the value is acc's bit pattern)
    (void)vec_fill(dst<32, 32, D>(0), -1.0f);
#elif CASE == 15 // OP-SFPU-SOFTPLUS: a missing threshold
    (void)vec_softplus(dst<32, 32, D>(0), 0x3F800000u, 0x3F800000u);
#elif CASE == 16 // OP-SFPU-SIGMOID modifiers: LeftFacesEvenColumns is exp's
    (void)vec_sigmoid<vec_modifiers {.region = Region::LeftFacesEvenColumns}>(dst<32, 32, D>(0));
#elif CASE == 17 // OP-SFPU-ABS storage: an L1 tensor
    (void)vec_abs(l1<32, 32, F::Float16_b>());
#elif CASE == 18 // OP-VEC-FORMATS: softplus has no integer body (UInt16, 16-bit Dest)
    (void)vec_softplus(dst<32, 32, F::UInt16>(0), 0x3F800000u, 0x3F800000u, 0x41A00000u);
#elif CASE == 19 // OP-SFPU-SQUARE: a scalar on a function without one
    (void)vec_square(dst<32, 32, D>(0), 2u);
#elif CASE == 20 // OP-SFPU-NEGATIVE modifiers: .compare on negative
    (void)vec_negative<vec_modifiers {.compare = CompareOp::Ne}>(dst<32, 32, D>(0));
#endif
}
