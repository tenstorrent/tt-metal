// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Must-not-compile cases for the special vec_ functions (CONTRACT.md OP-SFPU-TYPECAST, -RAND, -REDUCE,
// -TRIANGLE-SOLVE; contract text from contract_special.md). Each -DCASE=<n> holds one call the Compute API must
// refuse; python_tests/test_llk2_host_sfpu_special.py builds it (-fsyntax-only) and checks that the build fails with
// the case's sentence (its table maps CASE -> op id -> sentence). CASE=0 holds only accepted calls and must compile in
// both Dest modes (positive control; the triangle solve only in a 32-bit Dest).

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

constexpr F D = kernel_dest_format;

inline constexpr vec_modifiers col_sum {.reduce_kind = ReduceKind::Sum, .reduce_dim = ReduceDim::Col};
inline constexpr vec_modifiers row_min {.reduce_kind = ReduceKind::Min, .reduce_dim = ReduceDim::Row};

} // namespace

void kernel()
{
#if CASE == 0 // positive control: accepted calls
    // OP-SFPU-TYPECAST: Qwen's casts; the result's spec format is .to
    (void)vec_typecast<vec_modifiers {.to = F::UInt16}>(dst<32, 32, D>(0));
    (void)vec_typecast<vec_modifiers {.to = F::Float16_b}>(dst<32, 32, F::UInt16>(64));
    // OP-SFPU-RAND: Qwen sampling (seed, from 0, scale 0x437FFFFF), then floor
    const auto r = vec_rand(dst<32, 32, D>(0), std::uint32_t {7}, std::uint32_t {0}, std::uint32_t {0x437FFFFF});
    (void)vec_round<vec_modifiers {.round = RoundMode::Floor}>(r);
    (void)vec_rand(dst<32, 64, D>(0), ct<0u> {}, ct<0u> {}, ct<0x3F800000u> {});
    // OP-SFPU-REDUCE: one tile per call
    (void)vec_reduce<row_min>(dst<32, 32, D>(0));
#if LLK2_DEST_FP32 == 1
    (void)vec_typecast<vec_modifiers {.to = F::Int32}>(dst<32, 32, F::Float32>(0));
    (void)vec_typecast<vec_modifiers {.to = F::Float32}>(dst<32, 32, F::Int32>(0));
    (void)vec_typecast<vec_modifiers {.to = F::Float16_b}>(dst<32, 32, F::Float32>(0));
    (void)vec_typecast<vec_modifiers {.to = F::UInt16}>(dst<32, 32, F::UInt32>(0));
    (void)vec_reduce<col_sum>(dst<32, 32, F::Int32>(0));
    (void)vec_reduce<col_sum>(dst<32, 32, F::Float32>(0));
    (void)vec_reduce<vec_modifiers {.reduce_kind = ReduceKind::Max, .reduce_dim = ReduceDim::Row}>(dst<32, 32, F::UInt32>(0));
    // OP-SFPU-TRIANGLE-SOLVE: Qwen's form (L Float32 at a buffer front, negated)
    (void)vec_triangle_solve<vec_modifiers {.l_negated = true}>(l1<32, 32, F::Float32>(), dst<32, 32, F::Float32>(0), dst<32, 32, F::Float32>(64));
    (void)vec_triangle_solve(l1<32, 32, F::Float16_b>(), dst<32, 32, F::Float32>(0), dst<32, 32, F::Float32>(64));
#endif
#elif CASE == 1  // OP-SFPU-TYPECAST: no target format
    (void)vec_typecast(dst<32, 32, D>(0));
#elif CASE == 2  // OP-SFPU-TYPECAST (LLK2_DEST_FP32=1): Int32 -> UInt32 has no LLK1 conversion
    (void)vec_typecast<vec_modifiers {.to = F::UInt32}>(dst<32, 32, F::Int32>(0));
#elif CASE == 3  // OP-SFPU-TYPECAST: a block-float target is the packer's conversion (D-30)
    (void)vec_typecast<vec_modifiers {.to = F::Bfp8_b}>(dst<32, 32, D>(0));
#elif CASE == 4  // OP-VEC-CORE modifiers: .to on a non-typecast function
    (void)vec_exp<vec_modifiers {.to = F::Float32}>(dst<32, 32, D>(0));
#elif CASE == 5  // OP-SFPU-RAND: from as a float, not its bit pattern
    (void)vec_rand(dst<32, 32, D>(0), std::uint32_t {0}, 1.5f, std::uint32_t {0x3F800000});
#elif CASE == 6  // OP-VEC-FORMATS: rand into an integer Dest tensor
    (void)vec_rand(dst<32, 32, F::UInt16>(0), std::uint32_t {0}, std::uint32_t {0}, std::uint32_t {0x3F800000});
#elif CASE == 7  // OP-VEC-CORE modifiers: .reduce_kind on vec_rand
    (void)vec_rand<col_sum>(dst<32, 32, D>(0), std::uint32_t {0}, std::uint32_t {0}, std::uint32_t {0x3F800000});
#elif CASE == 8  // OP-SFPU-REDUCE: no kind / dim
    (void)vec_reduce(dst<32, 32, D>(0));
#elif CASE == 9  // OP-SFPU-REDUCE: more than one tile per call (ct = rt = 1, D-33)
    (void)vec_reduce<row_min>(dst<32, 64, D>(0));
#elif CASE == 10 // OP-VEC-STORAGE: reduce of an L1 tensor
    (void)vec_reduce<row_min>(l1<32, 32, F::Float16_b>());
#elif CASE == 11 // OP-SFPU-TRIANGLE-SOLVE (LLK2_DEST_FP32=0): 16-bit Dest
    (void)vec_triangle_solve(l1<32, 32, F::Float32>(), dst<32, 32, D>(0), dst<32, 32, D>(64));
#elif CASE == 12 // OP-SFPU-TRIANGLE-SOLVE (LLK2_DEST_FP32=1): L in Dest
    (void)vec_triangle_solve(dst<32, 32, F::Float32>(128), dst<32, 32, F::Float32>(0), dst<32, 32, F::Float32>(64));
#elif CASE == 13 // OP-SFPU-TRIANGLE-SOLVE (LLK2_DEST_FP32=1): L in Bfp8_b
    (void)vec_triangle_solve(l1<32, 32, F::Bfp8_b>(), dst<32, 32, F::Float32>(0), dst<32, 32, F::Float32>(64));
#elif CASE == 14 // OP-SFPU-TRIANGLE-SOLVE (LLK2_DEST_FP32=1): more than one tile
    (void)vec_triangle_solve(l1<32, 64, F::Float32>(), dst<32, 64, F::Float32>(0), dst<32, 64, F::Float32>(128));
#elif CASE == 15 // OP-VEC-CORE modifiers: .l_negated on a non-solve function
    (void)vec_exp<vec_modifiers {.l_negated = true}>(dst<32, 32, D>(0));
#endif
}
