// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Must-not-compile cases for the topk vec_ functions (CONTRACT.md OP-SFPU-TOPK-*, contract text from
// contract_topk.md). Each -DCASE=<n> holds one call the Compute API must refuse; python_tests/test_llk2_host_topk.py
// builds it (-fsyntax-only) and checks that the build fails with the case's sentence (its table maps CASE -> op id
// -> sentence). CASE=0 holds only accepted calls and must compile in both Dest modes (positive control): the
// bitonic family in a 16-bit Dest, the TopK-XL family in a 32-bit Dest, canonicalize in both.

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

inline constexpr vec_modifiers desc {.topk_order = TopkOrder::Descending, .topk_stable = true};

} // namespace

void kernel()
{
#if CASE == 0 // positive control: accepted calls
#if LLK2_DEST_FP32 == 0
    // Qwen sampling.cpp: values [32, 64] Float16_b at row 0, UInt16 indices 128 rows on.
    const auto v = dst<32, 64, F::Float16_b>(0);
    const auto i = dst<32, 64, F::UInt16>(128);
    const auto c = vec_topk_canonicalize_negzero_values(v);
    const auto s = vec_topk_local_sort<desc>(c, i, 32u);
    const auto m = vec_topk_merge<desc>(s.values, s.indices, 0u, 32u);
    const auto r = vec_topk_rebuild<desc>(m.values, m.indices, 0u, 32u, 1u);
    (void)vec_topk_local_sort<vec_modifiers {.topk_order = TopkOrder::Descending}>(r.values, r.indices, 16u);
    (void)vec_topk_local_sort<vec_modifiers {.thread = Thread::Pack, .topk_order = TopkOrder::Descending}>(v, i, 32u);
#else
    // Qwen topk_large_indices compute.cpp: fused words, 32-bit Dest.
    (void)vec_topk_canonicalize_negzero_values(dst<32, 64, F::Float32>(0));
    const auto keys = dst<32, 32, F::UInt32>(0);
    (void)vec_topk_add_lsb_indices<vec_modifiers {.topk_k = 1024}>(keys, ct<5u> {});
    (void)vec_topk_add_lsb_indices<vec_modifiers {.topk_k = 512}>(keys, std::uint32_t {31});
    (void)vec_topk_separate_indices<vec_modifiers {.topk_k = 1024}>(keys, dst<32, 32, F::UInt32>(64), std::uint32_t {2048});
    (void)vec_topk_separate_indices<vec_modifiers {.topk_k = 2048}>(dst<32, 64, F::UInt32>(0), dst<32, 64, F::UInt32>(128), std::uint32_t {0});
    (void)vec_topk_mark_neginf_indices<vec_modifiers {.topk_k = 1024}>(dst<32, 32, F::Float32>(0), dst<32, 32, F::UInt32>(64));
    (void)vec_topk_mark_neginf_indices<vec_modifiers {.topk_k = 2048}>(dst<32, 64, F::Float32>(0), dst<32, 64, F::Float32>(128));
#endif
#elif CASE == 1  // OP-SFPU-TOPK-LOCAL-SORT: no order
    (void)vec_topk_local_sort(dst<32, 64, F::Float16_b>(0), dst<32, 64, F::UInt16>(128), 32u);
#elif CASE == 2  // OP-SFPU-TOPK-MERGE: Ascending (not ported)
    (void)vec_topk_merge<vec_modifiers {.topk_order = TopkOrder::Ascending}>(dst<32, 64, F::Float16_b>(0), dst<32, 64, F::UInt16>(128), 0u, 32u);
#elif CASE == 3  // OP-SFPU-TOPK-REBUILD: values of one tile
    (void)vec_topk_rebuild<desc>(dst<32, 32, F::Float16_b>(0), dst<32, 32, F::UInt16>(128), 0u, 32u, 1u);
#elif CASE == 4  // OP-SFPU-TOPK-LOCAL-SORT: indices not UInt16
    (void)vec_topk_local_sort<desc>(dst<32, 64, F::Float16_b>(0), dst<32, 64, F::Float16_b>(128), 32u);
#elif CASE == 5  // OP-VEC-FORMATS (LLK2_DEST_FP32=1): bitonic topk has no Float32 body
    (void)vec_topk_local_sort<desc>(dst<32, 64, F::Float32>(0), dst<32, 64, F::UInt32>(128), 32u);
#elif CASE == 6  // OP-VEC-CORE modifiers: .topk_k on a bitonic function
    (void)vec_topk_merge<vec_modifiers {.topk_order = TopkOrder::Descending, .topk_k = 1024}>(
        dst<32, 64, F::Float16_b>(0), dst<32, 64, F::UInt16>(128), 0u, 32u);
#elif CASE == 7  // OP-VEC-CORE modifiers: .topk_order on canonicalize
    (void)vec_topk_canonicalize_negzero_values<desc>(dst<32, 64, F::Float16_b>(0));
#elif CASE == 8  // OP-VEC-CORE modifiers: .topk_order on a non-topk function
    (void)vec_exp<desc>(dst<32, 32, D>());
#elif CASE == 9  // OP-SFPU-TOPK-ADD-LSB-INDICES (LLK2_DEST_FP32=1): K not 512, 1024 or 2048
    (void)vec_topk_add_lsb_indices<vec_modifiers {.topk_k = 256}>(dst<32, 32, F::UInt32>(0), ct<0u> {});
#elif CASE == 10 // OP-SFPU-TOPK-ADD-LSB-INDICES (LLK2_DEST_FP32=1): no K
    (void)vec_topk_add_lsb_indices(dst<32, 32, F::UInt32>(0), ct<0u> {});
#elif CASE == 11 // OP-SFPU-TOPK-ADD-LSB-INDICES (LLK2_DEST_FP32=1): compile-time chunk id of 6 bits
    (void)vec_topk_add_lsb_indices<vec_modifiers {.topk_k = 1024}>(dst<32, 32, F::UInt32>(0), ct<32u> {});
#elif CASE == 12 // OP-SFPU-TOPK-SEPARATE-INDICES (LLK2_DEST_FP32=1): K = 2048 keys of one tile
    (void)vec_topk_separate_indices<vec_modifiers {.topk_k = 2048}>(dst<32, 32, F::UInt32>(0), dst<32, 32, F::UInt32>(64), std::uint32_t {0});
#elif CASE == 13 // OP-VEC-FORMATS: XL words in Float16_b (16-bit Dest)
    (void)vec_topk_mark_neginf_indices<vec_modifiers {.topk_k = 1024}>(dst<32, 32, F::Float16_b>(0), dst<32, 32, F::UInt16>(64));
#elif CASE == 14 // OP-VEC-CORE modifiers (LLK2_DEST_FP32=1): .topk_stable on an XL function
    (void)vec_topk_mark_neginf_indices<vec_modifiers {.topk_stable = true, .topk_k = 1024}>(dst<32, 32, F::Float32>(0), dst<32, 32, F::UInt32>(64));
#elif CASE == 15 // OP-SFPU-TOPK-LOCAL-SORT: values in L1
    (void)vec_topk_local_sort<desc>(l1<32, 64, F::Float16_b>(), dst<32, 64, F::UInt16>(128), 32u);
#elif CASE == 16 // OP-SFPU-TOPK-SEPARATE-INDICES (LLK2_DEST_FP32=1): chunk base not an integer
    (void)vec_topk_separate_indices<vec_modifiers {.topk_k = 1024}>(dst<32, 32, F::UInt32>(0), dst<32, 32, F::UInt32>(64), 1.5f);
#endif
}
