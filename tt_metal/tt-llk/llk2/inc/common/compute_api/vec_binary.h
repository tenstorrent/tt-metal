// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API: the SFPU functions with more than one Dest operand (ext.vec_binary_family). Each reads Dest tensors a
// and b (vec_copy: a only) and writes Dest tensor out, which may be a, b or another tensor of the same shape:
//
//   llk::vec_add(llk::tile(acc, 0), llk::tile(acc, 1), llk::tile(acc, 0));        // add_binary_tile(0, 1, 0)
//   llk::vec_sub(llk::tile(acc, 1), llk::tile(acc, 0), llk::tile(acc, 3));        // sub_binary_tile(1, 0, 3)
//   llk::vec_mul(llk::tile(acc, 0), llk::tile(acc, 1), llk::tile(acc, 1));        // mul_binary_tile(0, 1, 1)
//   llk::vec_mul(llk::tiles<4>(acc, 0), llk::tiles<4>(acc, 4), llk::tiles<4>(acc, 0));   // for k < 4: mul_binary_tile(k, 4 + k, k)
//   llk::vec_max<vec_modifiers{.region = VecRegion::TopFaces}>(m, m_old, m);      // binary_max_tile(0, 1, 0, VectorMode::R)
//   llk::vec_copy(llk::tile(acc, 0), llk::tile(acc, 2));                          // copy_dest_values(0, 2)
//   llk::vec_silu_glu(llk::tile(acc, t), llk::tile(acc, t + 1), llk::tile(acc, t)); // silu_glu_tile(t, t + 1, t)
//
// Against 1.0 (bit for bit on the same instruction stream):
//   vec_add / vec_sub / vec_mul   add / sub / mul_binary_tile on an FP32 Dest: one SFPMAD per datum, no rounding step
//   vec_mul on a BF16 Dest        mul_binary_tile on a 16-bit Dest: the SFPMAD, 1.0's software RNE to bf16, and
//                                 0 * x = x * 0 = +0
//   vec_max                       binary_max_tile: SFPSWAP's sign-magnitude max; the SFPLOADMACRO schedule on the
//                                 board, the plain SFPLOAD / SFPSWAP / SFPSTORE loop with DISABLE_SFPLOADMACRO (ttsim)
//   vec_copy(in, out)             copy_dest_values(in, out): SFPLOAD / SFPSTORE in the Dest format
//   vec_silu_glu(gate, up, out)   silu_glu_tile(gate, up, out): 1.0's generated polynomial, the same expressions
//
// Modifiers: vec_modifiers (resolver/modifiers.h), the vec_ calls' struct. These functions have one form (Exact) and
// no input scale. .region: All (the default), or TopFaces (faces 0 and 1, tile rows 0..15: 1.0's VectorMode::R;
// rows 16..31 of out keep their values). .thread: Math (the default) or Pack.
// Refused at compile time (resolver/vec_binary.h): a 16-bit Dest (but for vec_mul on BF16); LeftFaces regions; operands of different shapes;
// L1 operands.
//
// Result and owners. Every operand is taken over for the SFPU on the driving thread (a, b and out: out may hold a
// value another unit is still writing or reading); the result is out, now the SFPU's on that thread. When different
// tiles of one Dest tensor were written by different units, read the whole tensor through rejoin (compute_api/sync.h,
// phase1/dest_views.md).
//
// Resolver and llk-lib: vec_binary_op (resolver/vec_binary.h), llk_lib::vec_binary (llk_lib/vec_binary.h).

#pragma once

#include <cstdint>

#include "compute_api/counts.h"
#include "compute_api/modifiers.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec_binary.h"
#include "resolver/vec_binary.h"

namespace llk
{

namespace detail
{
/// The body every two-operand vec_ call shares: out = f(a, b), tile by tile, returned as the SFPU's.
template <vec_binary_call Call, const auto& A, class RA, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_binary(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<Dst, RD>& out)
{
    constexpr vec_modifiers Mods = Call.mods;
    constexpr const Accepts& ok  = accepted_parts<vec_binary_op, A, B, Call>;
    static_assert(ok.storage, "vec_add, vec_sub, vec_mul, vec_max, vec_copy and vec_silu_glu read Dest tensors");
    static_assert(ok.tiles, "the two-operand vec_ calls take 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.shapes, "the two-operand vec_ calls take a and b of the same shape (the same tile count)");
    static_assert(
        ok.formats,
        "the two-operand vec_ calls take Float32 Dest tensors with a 32-bit Dest (vec_mul also Float16_b ones with a 16-bit Dest). Not ported: "
        "a 16-bit Dest for the others");
    static_assert(
        ok.modifiers,
        "the two-operand vec_ calls have the Exact form only, no input scale, and run on region All or TopFaces, from the math or the pack thread");
    static_assert(ok.runtime, "the two-operand vec_ calls take a run-time size as tile rows, or as the tile columns of one tile row");
    static_assert(Dst.storage == Storage::Dest, "out is a Dest tensor");

    constexpr const Resolved& r = resolved<vec_binary_op, A, B, Call>;
    static_assert(
        equal(r.config.result.shape.sizes, Dst.shape.sizes) && same_runtime_size(r.config.result, Dst) && r.config.result.format == Dst.format,
        "out has a's shape and format");

    llk_lib::acquire<Mods.thread, Exu::Sfpu, A>();
    llk_lib::acquire<Mods.thread, Exu::Sfpu, B>();
    llk_lib::acquire<Mods.thread, Exu::Sfpu, Dst>();
    LLK_ASSERT(same_runtime_count(a, b) && same_runtime_count(a, out), "a, b and out hold different run-time sizes");
    const auto counts = work_counts<r.work>(a, b); // the Work's run-time counts; empty when every size is compile time
    llk_lib::vec_binary<Mods.thread, r.plan, Call.function>(counts, a.address, b.address, out.address);
    return as_owned<Mods.thread, Exu::Sfpu>(out);
}
} // namespace detail

/// out = a + b (1.0's add_binary_tile); returns out as the SFPU's.
template <vec_modifiers Mods = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_add(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<Dst, RD>& out)
{
    return detail::vec_binary<vec_binary_call {VecBinaryFunction::Add, Mods}>(a, b, out);
}

/// out = a - b (1.0's sub_binary_tile); returns out as the SFPU's.
template <vec_modifiers Mods = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_sub(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<Dst, RD>& out)
{
    return detail::vec_binary<vec_binary_call {VecBinaryFunction::Sub, Mods}>(a, b, out);
}

/// out = a * b (1.0's mul_binary_tile); returns out as the SFPU's.
template <vec_modifiers Mods = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_mul(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<Dst, RD>& out)
{
    return detail::vec_binary<vec_binary_call {VecBinaryFunction::Mul, Mods}>(a, b, out);
}

/// out = max(a, b) in the sign-magnitude order (1.0's binary_max_tile); returns out as the SFPU's.
template <vec_modifiers Mods = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_max(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<Dst, RD>& out)
{
    return detail::vec_binary<vec_binary_call {VecBinaryFunction::Max, Mods}>(a, b, out);
}

/// out = in (1.0's copy_dest_values(in, out)); returns out as the SFPU's.
template <vec_modifiers Mods = vec_modifiers {}, const auto& A, class RA, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_copy(const Tensor<A, RA>& in, const Tensor<Dst, RD>& out)
{
    return detail::vec_binary<vec_binary_call {VecBinaryFunction::Copy, Mods}>(in, in, out);
}

/// out = silu(gate) * up (1.0's silu_glu_tile(gate, up, out)); returns out as the SFPU's.
template <vec_modifiers Mods = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_silu_glu(const Tensor<A, RA>& gate, const Tensor<B, RB>& up, const Tensor<Dst, RD>& out)
{
    return detail::vec_binary<vec_binary_call {VecBinaryFunction::SiluGlu, Mods}>(gate, up, out);
}

} // namespace llk
