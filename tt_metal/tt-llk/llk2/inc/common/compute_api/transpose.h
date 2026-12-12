// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// transpose_dest(d): every 32x32 tile of a Dest tensor transposed in place (B[w, h] = A[h, w] per tile).
//   d        a Dest tensor, contiguous, 32x32 tiles: Float32 with a 32-bit Dest, Float16_b with a 16-bit one
//   returns  d owned by Math·Fpu
// Replaces 1.0's transpose_dest_init / transpose_dest<is_32bit> (transpose_of_faces = true). A transpose on the way
// from L1 is copy<{.transpose = true}>.

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/transpose_dest.h"
#include "llk_lib/unpack.h"
#include "resolver/transpose_dest.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

template <transpose_modifiers M = transpose_modifiers {}, const auto& SD, class RD>
inline auto transpose_dest(const Tensor<SD, RD>& d)
{
    constexpr Accepts ok = accepted_parts<transpose_dest_op, SD, SD, M>;
    static_assert(ok.storage, "transpose_dest transposes a Dest tensor (a transpose from L1 is copy<{.transpose = true}>)");
    static_assert(ok.tiles, "transpose_dest takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.layout, "transpose_dest takes a contiguous Dest tensor");
    static_assert(ok.formats, "transpose_dest takes Float32 (32-bit Dest) or Float16_b (16-bit Dest). Not ported: Float16, integers");
    static_assert(ok.dest_mode, "transpose_dest: Float32 needs a 32-bit Dest, Float16_b a 16-bit one (LLK2_DEST_FP32)");
    static_assert(ok.runtime, "transpose_dest takes compile-time sizes. Not ported: a run-time size");
    constexpr const Resolved& r = resolved<transpose_dest_op, SD, SD, M>;

    // Only math reads d; the unpacker sets the Src banks valid without touching it.
    llk_lib::acquire<Thread::Math, Exu::Fpu, SD>();
    const auto counts = work_counts<r.work>(d, d);
    llk_lib::unpack<Thread::Unpack, r.plan>(counts, 0);
    llk_lib::transpose_dest<Thread::Math, r.plan>(counts, d.address);
    return as_owned<Thread::Math, Exu::Fpu>(d);
}

} // namespace llk
