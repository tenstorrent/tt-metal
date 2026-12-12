// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// reduce<Mods>(in, scaler, acc) and reduce<Mods>(in, scaler, seed, acc): each row of in reduced into column 0.
//   in      [R, N] tiles in L1 (wait_front's, or a view of it: contiguous or a window of a wider tile grid); N may
//           be a run-time count (cols_up_to), at most 16
//   scaler  one tile in L1: Max multiplies by its row 0's exponents (1.0 in tt-metal's kernels), Sum by its
//           transposed faces 0 and 1 (tt-metal's reduce scaler: row 0 of each face)
//   seed    (Max) [R, 1] tiles in L1 whose column 0 is a running max to start from (SDPA's previous max)
//   acc     a Dest tensor [R, 1] in the kernel's Dest format. Sum adds into it. Max pools into it: give a fresh
//           Dest section (zeroed: it reads as minus infinity), or a seed
//   returns acc owned by Math·Fpu, the row maxes or sums in column 0 of each tile (other columns hold no result)
// Modifiers (reduce_modifiers): kind (Max | Sum).
// Threads: unpack (in's, the scaler's and the seed's L1 addresses) and math. Replaces 1.0's reduce_tile (REDUCE_ROW),
// reduce_block_max_row(_runtime), SDPA's seed copy (sdpa_reduce_copy_tile_to_dst_init_short + copy_tile) and
// their inits and uninits; pack writes the result (1.0's reduce pack mask, which zeroes the other columns, is not
// part of it).

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/copy.h"
#include "llk_lib/reduce.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/reduce.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

namespace reduce_detail
{

template <reduce_modifiers M, const auto& A, class RA, const auto& S, class RS, const auto& D, class RD>
inline void reduce_into(const Tensor<A, RA>& in, const Tensor<S, RS>& scaler, const Tensor<D, RD>& acc)
{
    constexpr Accepts ok = accepted_parts<reduce_op, A, S, M>;
    static_assert(ok.storage, "reduce reads in and the scaler from L1");
    static_assert(ok.tiles, "reduce takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.shapes, "reduce takes in [R, N] with N at most 16 tiles and a one-tile scaler");
    static_assert(ok.layout, "reduce takes in contiguous or as a window of a wider tile grid, and a contiguous scaler");
    static_assert(ok.formats, "reduce takes 8-bit-exponent float formats (Float32, Float16_b, Bfp8_b, ...). Not ported: Float16-family formats");
    static_assert(ok.runtime, "reduce takes a run-time size only as the row length of in (its tile columns)");
    constexpr const Resolved& r = resolved<reduce_op, A, S, M>;
    static_assert(D.storage == Storage::Dest && is_contiguous(D), "reduce: acc is a contiguous Dest tensor");
    static_assert(
        equal(r.config.result.shape.sizes, D.shape.sizes) && r.config.result.format == D.format,
        "acc must have reduce's output shape [R, 1] and the kernel's Dest format");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, A>();
    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, S>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, D>();
    const auto counts = work_counts<r.work>(in, scaler);
    llk_lib::unpack<Thread::Unpack, r.plan>(counts, in.address, scaler.address);
    llk_lib::reduce<Thread::Math, r.plan>(counts, acc.address);
}

} // namespace reduce_detail

template <reduce_modifiers M = reduce_modifiers {}, const auto& A, class RA, const auto& S, class RS, const auto& D, class RD>
inline auto reduce(const Tensor<A, RA>& in, const Tensor<S, RS>& scaler, const Tensor<D, RD>& acc)
{
    reduce_detail::reduce_into<M>(in, scaler, acc);
    return as_owned<Thread::Math, Exu::Fpu>(acc);
}

// The running max: seed's column 0 into acc (each face transposed inside itself, so it sits where the max pools),
// then the max of it and every row of in.
template <reduce_modifiers M, const auto& A, class RA, const auto& S, class RS, const auto& E, class RE, const auto& D, class RD>
inline auto reduce(const Tensor<A, RA>& in, const Tensor<S, RS>& scaler, const Tensor<E, RE>& seed, const Tensor<D, RD>& acc)
{
    static_assert(M.kind == ReduceKind::Max, "reduce takes a seed for a max only (a sum adds into acc)");
    static_assert(reduce_seed_accepts(E, D), "reduce's seed is [R, 1] contiguous L1 tiles of an 8-bit-exponent float format, R as acc");
    static_assert(D.storage == Storage::Dest && is_contiguous(D), "reduce: acc is a contiguous Dest tensor");
    constexpr const Resolved& s = reduce_seed_resolution<E, D>;
    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, E>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, D>();
    const auto counts = work_counts<s.work>(seed, acc);
    llk_lib::unpack<Thread::Unpack, s.plan>(counts, seed.address);
    llk_lib::copy<Thread::Math, s.plan>(counts, acc.address);
    reduce_detail::reduce_into<M>(in, scaler, acc);
    return as_owned<Thread::Math, Exu::Fpu>(acc);
}

} // namespace llk
