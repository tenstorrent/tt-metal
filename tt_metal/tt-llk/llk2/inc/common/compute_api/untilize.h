// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// untilize<Mods>(src, dst): L1 tiles -> row-major L1 rows, through Dest.
//   src  an L1 tensor (wait_front's, owned by Unpack·Unpacker), contiguous, 32x32 tiles, [R, C]
//   dst  a row-major L1 tensor (l1_rows_spec<32 R, 32 C, F>, or a column window of a wider one, cols<C>(rows, c0))
//        with src's tile grid; its format is the output format (no block float)
//   returns dst owned by Pack·Packer
// The op takes its own Dest ring sections (one per tile row, or per 2/3/4-tile chunk in the fast plan) and gives
// them back before it returns: hold no ring tensor of more than one section across the call.
// Modifiers (untilize_modifiers): fast (allow the fast plan: Float16_b in and out, C >= 2), straight (as copy's).
// Replaces 1.0's pack_untilize_init/block/uninit and fast_untilize_init/block/uninit (and their _skip_remap and
// _impl forms: the Dest remap is the Dest ring's, llk_lib/dest.h).

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/untilize.h"
#include "resolver/untilize.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

template <untilize_modifiers M = untilize_modifiers {}, const auto& SS, class RS, const auto& SD, class RD>
inline auto untilize(const Tensor<SS, RS>& src, const Tensor<SD, RD>& dst)
{
    constexpr Accepts ok = accepted_parts<untilize_op, SS, SD, M>;
    static_assert(ok.storage, "untilize reads src from L1 and writes dst in L1");
    static_assert(ok.tiles, "untilize takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(
        ok.shapes,
        "untilize: dst has src's tile grid; a plain plan's tile row fits a Dest section (8 tiles, 4 with a 32-bit "
        "Dest); a fast plan's dst rows are narrower than the packer's carried offset (256 KiB / 31)");
    static_assert(ok.layout, "untilize takes a contiguous tiled src and a row-major dst (l1_rows_spec)");
    static_assert(ok.formats, "untilize: a src format copy takes and a dst format the packer writes (no block float)");
    static_assert(ok.modifiers && ok.dest_mode, "untilize: copy's rules for src (UInt16 needs a 16-bit Dest)");
    static_assert(ok.runtime, "untilize takes compile-time sizes. Not ported: a run-time size");
    constexpr const Resolved& r = resolved<untilize_op, SS, SD, M>;

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SS>();
    llk_lib::acquire<Thread::Pack, Exu::Packer, SD>();
    const auto counts = work_counts<r.work>(src, dst);
    llk_lib::untilize<r.plan>(counts, src.address, dst.address);
    return as_owned<Thread::Pack, Exu::Packer>(dst);
}

} // namespace llk
