// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// matmul<Mods>(in0, in1, acc): y = acc + in0 * in1, over every K step.
//   in0  [M, K] tiles in L1 (wait_front's, or a view of it: contiguous or a window of a wider tile grid)
//   in1  [K, N] tiles in L1, likewise
//   acc  a Dest tensor [M, N] in the kernel's Dest format (a Dest ring's: its section starts at zero, so the first
//        matmul into it is the plain product)
//   returns acc owned by Math·Fpu (holding the run-time N when in1's N is run time)
// Modifiers (matmul_modifiers): transpose_in1 (each in1 tile transposed, as Q K^T; the tile grid is in1's as
// given), accumulate (true, the only form). Run-time sizes: K (in0's tile columns and in1's tile rows, both
// marked), or N (in1's tile columns) when in0 is one tile row.
// Threads: unpack (in0 and in1's L1 addresses) and math. 1.0's matmul_block called once per K step is one call.

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/matmul.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/matmul.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

template <matmul_modifiers M = matmul_modifiers {}, const auto& A, class RA, const auto& B, class RB, const auto& D, class RD>
inline auto matmul(const Tensor<A, RA>& in0, const Tensor<B, RB>& in1, const Tensor<D, RD>& acc)
{
    constexpr Accepts ok = accepted_parts<matmul_op, A, B, M>;
    static_assert(ok.storage, "matmul reads in0 and in1 from L1");
    static_assert(ok.tiles, "matmul takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.shapes, "matmul takes in0 [M, K] and in1 [K, N]: in0's tile columns are in1's tile rows");
    static_assert(ok.layout, "matmul takes in0 and in1 contiguous, or as windows of a wider tile grid");
    static_assert(ok.formats, "matmul takes formats the unpacker can write to Src, both float or both integer");
    static_assert(ok.modifiers, "matmul adds into acc. Not ported: .accumulate = false, a matmul that overwrites acc");
    static_assert(ok.dest_mode, "matmul of integers needs a 32-bit Dest (LLK2_DEST_FP32)");
    static_assert(
        ok.runtime,
        "matmul takes a run-time size as K (in0's tile columns and in1's tile rows, both marked), or as N (in1's tile columns) when in0 is one tile row");
    constexpr const Resolved& r = resolved<matmul_op, A, B, M>;
    static_assert(D.storage == Storage::Dest && is_contiguous(D), "matmul: acc is a contiguous Dest tensor");
    static_assert(
        equal(r.config.result.shape.sizes, D.shape.sizes) && r.config.result.format == D.format,
        "acc must have matmul's output shape [M, N] and the kernel's Dest format");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, A>();
    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, B>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, D>();
    const auto counts = work_counts<r.work>(in0, in1);
    LLK2_ASSERT(r.work.k_from == CountSource::Fixed || size_of(in0, TileX) == size_of(in1, TileY), "matmul: in0 and in1 hold different run-time K");
    llk_lib::unpack<Thread::Unpack, r.plan, M.kept>(counts, in0.address, in1.address);
    llk_lib::matmul<Thread::Math, r.plan, M.kept>(counts, acc.address);
    if constexpr (r.work.cols_from != CountSource::Fixed)
    {
        return with_count<TileX>(as_owned<Thread::Math, Exu::Fpu>(acc), value(counts.cols));
    }
    else
    {
        return as_owned<Thread::Math, Exu::Fpu>(acc);
    }
}

// Compile-time configured state (spec A1, scope form): configure unpack and math for a matmul of A by B now (e.g.
// before a loop of matmuls of that plan); those calls then run with .kept = true.
template <matmul_modifiers M, const auto& A, const auto& B>
inline __attribute__((always_inline)) void prepare_matmul()
{
    static_assert(!M.kept, "prepare_matmul: the modifiers of the configuring call");
    constexpr const Resolved& r = resolved<matmul_op, A, B, M>;
    llk_lib::unpack_prepare<Thread::Unpack, r.plan>();
    llk_lib::matmul_prepare<Thread::Math, r.plan>();
}

} // namespace llk
