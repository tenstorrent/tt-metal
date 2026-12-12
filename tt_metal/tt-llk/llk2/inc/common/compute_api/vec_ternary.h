// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The three-operand SFPU calls: vec_addcmul(a, b, c, v) and vec_lerp(a, b, w) compute a = f(a, b, c) on every tile
// of the Dest tensor a, in place, and return a owned by Sfpu on the thread that drove it. b and c are read, not
// written. No L1 address is read.
//
//   auto d  = reserve_back<Ring>();                     // a ring tensor of 3 tiles: dst_spec<32, 96, F>
//   auto ya = copy(xa, tile(d, 0));
//   auto yb = copy(xb, tile(d, 1));
//   auto yc = copy(xc, tile(d, 2));
//   auto y  = vec_addcmul(ya, yb, yc, v);               // 1.0 addcmul_tile<F>(0, 1, 2, 0, v)
//   auto z  = vec_lerp(ya, yb, yc);                     // 1.0 lerp_tile<F>(0, 1, 2, 0)
//   pack(y, o);
//
//   vec_addcmul(a, b, c, v)   a + v * b * c; v an FP32 bit pattern (1.0's uint32 `value`); the second product and
//                             the sum are one multiply-add (rounded once)
//   vec_lerp(a, b, w)         a + w * (b - a), evaluated at half scale (1.0's lerp_tile without fast_interpolate):
//                             no intermediate overflows for w in [0, 1]
// With a 16-bit Dest both round the result to bf16 before the store, as 1.0: addcmul to nearest with ties away from
// zero (SFP_STOCH_RND on Blackhole), lerp to nearest-even (an integer add). Their inits
// (addcmul_tile_init, lerp_tile_init) have no 2.0 call: every call configures the SFPU itself.
//
// a, b, c: Dest tensors of one tile grid (ring tensors or views of them: tile(d, i), cols<N>(d, c0)), contiguous, in
// the kernel's Dest format (Float16_b, or Float32 with LLK2_DEST_FP32), compile-time sizes, at any rows (b or c may
// sit below a). Three Dest tensors held at once: take them as views of one ring tensor, which holds one ring
// section; three ring tensors would hold three sections, more than the default ring has (the spec's two-section
// limit). The result is a: 1.0's odst is idst0 in every traced call.
//
// Modifiers (vec_modifiers, resolver/vec_function.h), as the vec family's: .thread = Thread::Math (default) or
// Thread::Pack (see compute_api/vec.h); the form, the region and exp's clamp and scale stay at their defaults.
//
// Synchronization: like every vec_ call, the operands are acquired for the SFPU (after copies: one STALLWAIT for
// the FPU per distinct owner).

#include <cstdint>

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec_ternary.h"
#include "resolver/vec_ternary.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

namespace detail
{

template <vec_call Call, const auto& A, const auto& X>
inline constexpr bool check_vec_ternary_pair()
{
    constexpr Accepts ok = accepted_parts<vec_ternary_op, A, X, Call>;
    static_assert(ok.storage, "vec_addcmul / vec_lerp take three Dest tensors and rewrite the first in place");
    static_assert(ok.tiles, "vec_addcmul / vec_lerp take 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.shapes, "vec_addcmul / vec_lerp: the three operands have one tile grid");
    static_assert(ok.layout, "vec_addcmul / vec_lerp take contiguous Dest tensors. Not ported: a window of a wider Dest grid");
    static_assert(ok.formats, "vec_addcmul / vec_lerp take Float16_b or Float32 in Dest, the three in one format. Not ported: FP16 and integer Dest tensors");
    static_assert(ok.modifiers, "vec_addcmul / vec_lerp: the Exact form on the All region, driven from the math or the pack thread");
    static_assert(ok.dest_mode, "vec_addcmul / vec_lerp take the kernel's Dest format: Float32 with LLK2_DEST_FP32, else Float16_b");
    static_assert(ok.runtime, "vec_addcmul / vec_lerp take compile-time sizes. Not ported: a run-time size");
    return true;
}

template <vec_call Call, const auto& A, class RA, const auto& B, class RB, const auto& C, class RC, class... Scalars>
inline __attribute__((always_inline)) auto vec_ternary(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<C, RC>& c, const Scalars... scalars)
{
    // The Resolver has two operand slots: it judges (a, b) and (a, c); the Plan is (a, b)'s.
    static_assert(check_vec_ternary_pair<Call, A, B>() && check_vec_ternary_pair<Call, A, C>());
    constexpr const Resolved& r = resolved<vec_ternary_op, A, B, Call>;

    // The hand-off depends only on the owner: one per distinct owner (views of one tensor share theirs).
    constexpr Thread on = Call.mods.thread;
    llk_lib::acquire<on, Exu::Sfpu, A>();
    if constexpr (B.thread != A.thread || B.exu != A.exu)
    {
        llk_lib::acquire<on, Exu::Sfpu, B>();
    }
    if constexpr ((C.thread != A.thread || C.exu != A.exu) && (C.thread != B.thread || C.exu != B.exu))
    {
        llk_lib::acquire<on, Exu::Sfpu, C>();
    }
    const auto counts = work_counts<r.work>(a, b);
    llk_lib::vec_ternary<on, r.plan>(counts, a.address, b.address, c.address, scalars...);
    return as_owned<on, Exu::Sfpu>(a);
}

} // namespace detail

// a + v * b * c, v an FP32 bit pattern.
template <vec_modifiers M = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& C, class RC>
inline auto vec_addcmul(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<C, RC>& c, const std::uint32_t v)
{
    return detail::vec_ternary<vec_call {VecFunction::Addcmul, M}>(a, b, c, v);
}

// a + w * (b - a).
template <vec_modifiers M = vec_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& W, class RW>
inline auto vec_lerp(const Tensor<A, RA>& a, const Tensor<B, RB>& b, const Tensor<W, RW>& w)
{
    return detail::vec_ternary<vec_call {VecFunction::Lerp, M}>(a, b, w);
}

} // namespace llk
