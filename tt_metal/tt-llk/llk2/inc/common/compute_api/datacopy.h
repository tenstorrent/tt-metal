// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// datacopy(src, dst): L1 tiles -> Dest, unchanged (the format conversion the unpacker and Dest mode make aside).
// The minimal copy the base's end-to-end tests run; the full copy op (transpose, broadcast) is a later item.
//   src  an L1 tensor (wait_front's, owned by Unpack·Unpacker)
//   dst  a Dest tensor with src's tile grid, in the format the copy leaves in Dest:
//        dest_float_format(src format, Dest mode), or src's 32-bit format when it goes straight to Dest
//   returns dst owned by Math·Fpu
// Modifiers: datacopy_modifiers {.straight}: a 32-bit src with a 32-bit Dest goes straight to Dest (default), or,
// with .straight = false, through SrcA (19-bit Tf32), as 1.0's Default unpack mode does.

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/datacopy.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "resolver/datacopy.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

template <datacopy_modifiers M = datacopy_modifiers {}, const auto& SS, class RS, const auto& SD, class RD>
inline auto datacopy(const Tensor<SS, RS>& src, const Tensor<SD, RD>& dst)
{
    constexpr Accepts ok = accepted_parts<datacopy_op, SS, SD, M>;
    LLK2_CHECK_ACCEPTS("datacopy", ok);
    constexpr const Resolved& r = resolved<datacopy_op, SS, SD, M>;
    static_assert(SD.storage == Storage::Dest, "datacopy: dst is a Dest tensor");
    static_assert(SD.shape.sizes[TileY] == SS.shape.sizes[TileY] && SD.shape.sizes[TileX] == SS.shape.sizes[TileX], "datacopy: dst has src's tile grid");
    static_assert(SD.format == r.config.result.format, "datacopy: dst's format is what the copy leaves in Dest (dest_float_format)");
    static_assert(is_contiguous(SD), "datacopy: dst is a contiguous Dest tensor");

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SS>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, SD>();
    const auto counts = work_counts<r.work>(src, dst);
    llk_lib::unpack<Thread::Unpack, r.plan>(counts, src.address);
    llk_lib::datacopy<Thread::Math, r.plan>(counts, dst.address);
    return as_owned<Thread::Math, Exu::Fpu>(dst);
}

} // namespace llk
