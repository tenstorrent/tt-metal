// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The two-operand SFPU calls: vec_<op>(a, b) computes a = a OP b on every tile of the Dest tensor a, in place, and
// returns a owned by Sfpu on the thread that drove it. b is read, not written. No L1 address is read.
//
//   y = vec_add(tile(d, 0), tile(d, 1));                                        // 1.0 add_binary_tile(0, 1, 0)
//   y = vec_sub<vec_binary_modifiers {.round = Rounding::NearestEven}>(a, b);   // sub_binary_tile<NearestEven>
//   y = vec_mul(a, b);                                                          // mul_binary_tile
//   y = vec_max(a, b);                                                          // binary_max_tile
//   y = vec_sub<vec_binary_modifiers {.bcast = Broadcast::Col}>(cols<3>(d, 0), cols<1>(d, 3));
//                                                                               // sfpu_sub_bcast_col(i, 3), i < 3
//
// Their inits (add/sub/mul_binary_tile_init, binary_max_tile_init, sfpu_bcast_col_init) have no 2.0 call: every
// vec_ call configures the SFPU itself.
//
// a, b: Dest tensors (ring tensors or views of them: tile(d, i), cols<N>(d, c), rows<N>(d, r)), contiguous, in the
// kernel's Dest format (Float16_b, or Float32 with LLK2_DEST_FP32), compile-time sizes. b has a's tile grid, or
// with .bcast = Col one tile per tile row of a ([R, 1]: column 0 of b's tile r is used for every tile of a's row r;
// Add, Sub and Mul with a 32-bit Dest, as 1.0). Two Dest tensors held at once: views of one ring tensor share its
// section; two ring tensors hold two sections (the whole default ring) until both are released.
//
// Modifiers (vec_binary_modifiers, resolver/vec_binary_call.h):
//   .bcast   None (default) or Col
//   .thread  Thread::Math (default) or Thread::Pack: the thread whose SFPU runs it (see compute_api/vec.h)
//   .round   Truncate (default, 1.0's DstRoundingMode::Default) or NearestEven: how vec_add / vec_sub narrow to a
//            16-bit Dest (vec_mul always rounds to nearest-even there, as 1.0)

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec_binary.h"
#include "resolver/vec_binary.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

namespace detail
{

template <vec_binary_call Call, const auto& A, class RA, const auto& B, class RB>
inline __attribute__((always_inline)) auto vec_binary(const Tensor<A, RA>& a, const Tensor<B, RB>& b)
{
    constexpr Accepts ok = accepted_parts<vec_binary_op, A, B, Call>;
    static_assert(ok.storage, "vec_add/sub/mul/max take two Dest tensors and rewrite the first in place");
    static_assert(ok.tiles, "vec_add/sub/mul/max take 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.shapes, "vec_add/sub/mul/max: b has a's tile grid, or with .bcast = Col one tile column per tile row of a");
    static_assert(ok.layout, "vec_add/sub/mul/max take contiguous Dest tensors. Not ported: a window of a wider Dest grid");
    static_assert(
        ok.formats,
        "vec_add/sub/mul/max take Float16_b or Float32 in Dest, both operands in one format; .bcast = Col takes Float32. "
        "Not ported: FP16 and integer Dest tensors");
    static_assert(
        ok.modifiers,
        "vec_add/sub/mul/max: .bcast None, or Col for add, sub and mul; .round NearestEven for add and sub; driven from the "
        "math or the pack thread");
    static_assert(ok.dest_mode, "vec_add/sub/mul/max take the kernel's Dest format: Float32 with LLK2_DEST_FP32, else Float16_b");
    static_assert(ok.runtime, "vec_add/sub/mul/max take compile-time sizes. Not ported: a run-time size");
    constexpr const Resolved& r = resolved<vec_binary_op, A, B, Call>;

    // The hand-off depends only on the owner: one per distinct owner (two views of one tensor share theirs).
    llk_lib::acquire<Call.mods.thread, Exu::Sfpu, A>();
    if constexpr (B.thread != A.thread || B.exu != A.exu)
    {
        llk_lib::acquire<Call.mods.thread, Exu::Sfpu, B>();
    }
    const auto counts = work_counts<r.work>(a, b);
    llk_lib::vec_binary<Call.mods.thread, r.plan, Call.mods.kept>(counts, a.address, b.address);
    return as_owned<Call.mods.thread, Exu::Sfpu>(a);
}

} // namespace detail

// Compile-time configured state (spec A1, scope form): configure the SFPU for Op (BinaryOp::Add, ...) of A and B now;
// later calls of that plan run with .kept = true.
template <BinaryOp Op, vec_binary_modifiers M, const auto& A, const auto& B>
inline __attribute__((always_inline)) void prepare_vec_binary()
{
    constexpr const Resolved& r = resolved<vec_binary_op, A, B, vec_binary_call {Op, M}>;
    llk_lib::vec_binary_prepare<M.thread, r.plan>();
}

// a + b.
template <vec_binary_modifiers M = vec_binary_modifiers {}, const auto& A, class RA, const auto& B, class RB>
inline auto vec_add(const Tensor<A, RA>& a, const Tensor<B, RB>& b)
{
    return detail::vec_binary<vec_binary_call {BinaryOp::Add, M}>(a, b);
}

// a - b.
template <vec_binary_modifiers M = vec_binary_modifiers {}, const auto& A, class RA, const auto& B, class RB>
inline auto vec_sub(const Tensor<A, RA>& a, const Tensor<B, RB>& b)
{
    return detail::vec_binary<vec_binary_call {BinaryOp::Sub, M}>(a, b);
}

// a * b.
template <vec_binary_modifiers M = vec_binary_modifiers {}, const auto& A, class RA, const auto& B, class RB>
inline auto vec_mul(const Tensor<A, RA>& a, const Tensor<B, RB>& b)
{
    return detail::vec_binary<vec_binary_call {BinaryOp::Mul, M}>(a, b);
}

// max(a, b) in the sign-magnitude total order (-0 < +0; NaNs at the ends by sign).
template <vec_binary_modifiers M = vec_binary_modifiers {}, const auto& A, class RA, const auto& B, class RB>
inline auto vec_max(const Tensor<A, RA>& a, const Tensor<B, RB>& b)
{
    return detail::vec_binary<vec_binary_call {BinaryOp::Max, M}>(a, b);
}

} // namespace llk
