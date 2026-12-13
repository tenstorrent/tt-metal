// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// copy(src, acc): L1 tiles -> Dest, each tile as it is, transposed (.transpose) or with its row 0, column 0 or
// first datum spread over it (.bcast = Row | Col | Scalar).
//   src  an L1 tensor (wait_front's, owned by Unpack·Unpacker), contiguous, 32x32 tiles
//   acc  a Dest tensor with src's tile grid, in the format the copy leaves in Dest (copy_dest_format):
//        src's format straight to Dest (32-bit, 32-bit Dest, plain copy) or for UInt16, else Float32 with a
//        32-bit Dest, Float16_b / Float16 with a 16-bit one
//   returns acc owned by Math·Fpu
// Replaces 1.0's copy_tile, copy_block, transpose_wh_tile, unary_bcast and their inits.

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/copy.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/copy.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

template <copy_modifiers M = copy_modifiers {}, const auto& SS, class RS, const auto& SD, class RD>
inline auto copy(const Tensor<SS, RS>& src, const Tensor<SD, RD>& acc)
{
    constexpr Accepts ok = accepted_parts<copy_op, SS, SD, M>;
    static_assert(ok.storage, "copy reads src from L1");
    static_assert(ok.tiles, "copy takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.layout, "copy takes a contiguous src. Not ported: a window of a wider tile grid");
    static_assert(
        ok.formats,
        "copy takes a float format the unpacker can write to Src (or a 32-bit one straight to Dest), or UInt16 without "
        ".bcast. Not ported: other integer formats");
    static_assert(ok.modifiers, "copy takes at most one of .transpose and .bcast");
    static_assert(ok.dest_mode, "copy of UInt16 needs a 16-bit Dest (LLK2_DEST_FP32 = 0)");
    static_assert(ok.runtime, "copy takes compile-time sizes. Not ported: a run-time size");
    constexpr const Resolved& r = resolved<copy_op, SS, SD, M>;
    static_assert(SD.storage == Storage::Dest, "copy writes acc in Dest");
    static_assert(SD.shape.sizes[TileY] == SS.shape.sizes[TileY] && SD.shape.sizes[TileX] == SS.shape.sizes[TileX], "acc has src's tile grid");
    static_assert(SD.format == r.config.result.format, "acc's format is what the copy leaves in Dest (copy_dest_format)");
    static_assert(is_contiguous(SD), "acc is a contiguous Dest tensor");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SS>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, SD>();
    const auto counts = work_counts<r.work>(src, acc);
    llk_lib::unpack<Thread::Unpack, r.plan, M.kept>(counts, src.address);
    llk_lib::copy<Thread::Math, r.plan, M.kept>(counts, acc.address);
    return as_owned<Thread::Math, Exu::Fpu>(acc);
}

// Compile-time configured state (spec A1, scope form): configure a copy of SS into SD now, on the unpack and math
// threads, without waiting for any data; later copies of that plan run with .kept = true.
template <copy_modifiers M, const auto& SS, const auto& SD>
inline __attribute__((always_inline)) void prepare_copy()
{
    constexpr const Resolved& r = resolved<copy_op, SS, SD, M>;
    llk_lib::unpack_prepare<Thread::Unpack, r.plan>();
    llk_lib::copy_prepare<Thread::Math, r.plan>();
}

} // namespace llk
