// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// add, sub, mul on the FPU: one family, one modifier struct (eltwise_binary_modifiers {bcast, accumulate}).
//
//   y = add(a, b, acc);                                  y = a + b; a, b in L1, acc a Dest tensor of a's tile grid
//   y = add<add_modifiers{.bcast = Broadcast::Row}>(a, bias, acc);   bias [1, ct]: its row 0 down every row
//   y = sub<sub_modifiers{.bcast = Broadcast::Col}>(s, m, acc);      m [rt, 1]: its column 0 across every column
//   y = mul<mul_modifiers{.bcast = Broadcast::Scalar}>(a, c, acc);   c [1, 1]: its datum [0, 0] everywhere
//   y = mul(a, b, acc);                                  in the kernel's fidelity (LLK2_MATH_FIDELITY)
//   y = mul<mul_modifiers{.accumulate = true}>(a, b, acc);           y = acc + a * b
//
//   in0, in1  L1 tensors (wait_front's, or views of them: in1 is often a row or a column of a wider grid)
//   acc       a Dest tensor with in0's tile grid in the format the op leaves there: Float32 with a 32-bit Dest,
//             else Float16_b (Float16 for 5-bit-exponent inputs); a fresh ring tensor (zero) unless .accumulate
//   returns   acc owned by Math·Fpu
//
// add and sub run one phase (LoFi) whatever the kernel's fidelity, mul the kernel's (as 1.0's effective fidelity).
// mul's ELWMUL adds to Dest: on a ring tensor (zeroed at reserve) it overwrites, as 1.0's mul on an acquired Dest;
// .accumulate says the add into a written acc is meant. Replaces 1.0's add_tiles / sub_tiles / mul_tiles, their
// *_tiles_bcast{,_rows,_cols,_scalar} forms, any_tiles_bcast, sub_tiles_bcast_cols_custom and every init of them.
// A run-time size: in0's tile rows, or the tile columns of one tile row (runtime_rows / runtime_cols); in1 marks
// the same size unless its broadcast leaves it one tile there.

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/eltwise_binary.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/eltwise_binary.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

namespace detail
{

// The body add, sub and mul share: the op resolved through Api, written into acc and returned as the FPU's.
template <const auto& Api, eltwise_binary_modifiers M, const auto& SA, class RA, const auto& SB, class RB, const auto& SD, class RD>
inline __attribute__((always_inline)) auto eltwise_binary(const Tensor<SA, RA>& in0, const Tensor<SB, RB>& in1, const Tensor<SD, RD>& acc)
{
    constexpr Accepts ok = accepted_parts<Api, SA, SB, M>;
    static_assert(ok.storage, "add, sub and mul read in0 and in1 from L1");
    static_assert(ok.tiles, "add, sub and mul take 32x32 tiles. Not ported: other tile sizes");
    static_assert(
        ok.shapes,
        "add, sub and mul take in1 of in0's tile grid, or with Broadcast::Row one tile row of in0's width, with Broadcast::Col one tile column of "
        "in0's height, with Broadcast::Scalar one tile");
    static_assert(ok.layout, "add, sub and mul take in0 and in1 contiguous, or as windows of a wider tile grid");
    static_assert(ok.formats, "add, sub and mul take float formats the unpacker can write to Src, both of one exponent width. Not ported: integers");
    static_assert(ok.modifiers, ".accumulate is mul's. Not ported: .accumulate for add and sub");
    static_assert(ok.dest_mode, "add, sub and mul: the Dest mode");
    static_assert(
        ok.runtime,
        "add, sub and mul take a run-time size as in0's tile rows, or as the tile columns of one tile row; in1 marks the same size unless its "
        "broadcast leaves it one tile there");
    constexpr const Resolved& r = resolved<Api, SA, SB, M>;
    static_assert(SD.storage == Storage::Dest, "add, sub and mul write acc, a Dest tensor");
    static_assert(
        SD.shape.sizes[TileY] == r.config.result.shape.sizes[TileY] && SD.shape.sizes[TileX] == r.config.result.shape.sizes[TileX] &&
            SD.format == r.config.result.format,
        "acc must have in0's tile grid and the format the op leaves in Dest (Float32 with a 32-bit Dest, else Float16_b, or Float16 for "
        "5-bit-exponent inputs)");
    static_assert(is_contiguous(SD), "acc is a contiguous Dest tensor");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SA>();
    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SB>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, SD>();
    const auto counts = work_counts<r.work>(in0, in1);
    llk_lib::unpack<Thread::Unpack, r.plan, M.kept>(counts, in0.address, in1.address);
    llk_lib::eltwise_binary<Thread::Math, r.plan, M.kept>(counts, acc.address);
    return as_owned<Thread::Math, Exu::Fpu>(acc);
}

} // namespace detail

// Compile-time configured state (spec A1, scope form): configure Api (add_op, sub_op, mul_op) of SA and SB now;
// later calls of that plan run with .kept = true.
template <const auto& Api, eltwise_binary_modifiers M, const auto& SA, const auto& SB>
inline __attribute__((always_inline)) void prepare_eltwise_binary()
{
    constexpr const Resolved& r = resolved<Api, SA, SB, M>;
    llk_lib::unpack_prepare<Thread::Unpack, r.plan>();
    llk_lib::eltwise_binary_prepare<Thread::Math, r.plan>();
}

template <add_modifiers M = add_modifiers {}, const auto& SA, class RA, const auto& SB, class RB, const auto& SD, class RD>
inline __attribute__((always_inline)) auto add(const Tensor<SA, RA>& in0, const Tensor<SB, RB>& in1, const Tensor<SD, RD>& acc)
{
    return detail::eltwise_binary<add_op, M>(in0, in1, acc);
}

template <sub_modifiers M = sub_modifiers {}, const auto& SA, class RA, const auto& SB, class RB, const auto& SD, class RD>
inline __attribute__((always_inline)) auto sub(const Tensor<SA, RA>& in0, const Tensor<SB, RB>& in1, const Tensor<SD, RD>& acc)
{
    return detail::eltwise_binary<sub_op, M>(in0, in1, acc);
}

template <mul_modifiers M = mul_modifiers {}, const auto& SA, class RA, const auto& SB, class RB, const auto& SD, class RD>
inline __attribute__((always_inline)) auto mul(const Tensor<SA, RA>& in0, const Tensor<SB, RB>& in1, const Tensor<SD, RD>& acc)
{
    return detail::eltwise_binary<mul_op, M>(in0, in1, acc);
}

} // namespace llk
