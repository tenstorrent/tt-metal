// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// pack<Mods>(src, dst[, l1_acc]): Dest -> L1.
//   src     a Dest tensor (any owner: math's results are handed over here)
//   dst     an L1 tensor with src's tile grid (or one tile with .sum_tiles), contiguous or a window of a wider
//           grid; its format is the output format
//   l1_acc  the run-time switch when Mods.l1_acc is Toggle::Runtime
//   returns dst owned by Pack·Packer
// Modifiers (pack_modifiers): relu (None/Zero/MinThreshold/MaxThreshold) and relu_threshold (16 bits, in the
// Dest format's upper half), l1_acc (Off/On/Runtime), sum_tiles (every src tile added into dst's one tile),
// untilize (dst a row-major L1 tensor, l1_rows_spec or a column window of one: src's tiles as rows; 1.0's
// pack_untilize_dest; src at most 8 tiles wide).

#include "compute_api/checks.h"
#include "kernel_settings.h"
#include "llk_lib/pack.h"
#include "llk_lib/sync.h"
#include "llk_lib/untilize.h"
#include "resolver/pack.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

template <pack_modifiers M = pack_modifiers {}, const auto& SS, class RS, const auto& SD, class RD>
inline auto pack(const Tensor<SS, RS>& src, const Tensor<SD, RD>& dst, const bool l1_acc = false)
{
    constexpr Accepts ok = accepted_parts<pack_op, SS, SD, M>;
    LLK2_CHECK_ACCEPTS("pack", ok);
    constexpr const Resolved& r = resolved<pack_op, SS, SD, M>;
    LLK2_ASSERT(M.l1_acc == Toggle::Runtime || !l1_acc, "pack: the l1_acc argument is for Toggle::Runtime");

    llk_lib::acquire<Thread::Pack, Exu::Packer, SS>();
    llk_lib::acquire<Thread::Pack, Exu::Packer, SD>();
    const auto counts = work_counts<r.work>(src, dst);
    if constexpr (M.untilize)
    {
        llk_lib::pack_untilize<Thread::Pack, r.plan>(counts, src.address, dst.address);
    }
    else
    {
        llk_lib::pack<Thread::Pack, r.plan, M.kept>(counts, src.address, dst.address, l1_acc);
    }
    return as_owned<Thread::Pack, Exu::Packer>(dst);
}

// Compile-time configured state (spec A1, scope form): configure a pack of SS into SD now, without waiting for
// Dest or L1 space; later packs of that plan run with .kept = true.
template <pack_modifiers M, const auto& SS, const auto& SD>
inline __attribute__((always_inline)) void prepare_pack()
{
    static_assert(!M.untilize, "prepare_pack: not for untilize");
    constexpr const Resolved& r = resolved<pack_op, SS, SD, M>;
    // The call's count types (compile time or run time, from the Work) set the packer's MOP (A2/B3 forms).
    using Counts = WorkCounts<r.work>;
    llk_lib::pack_prepare<Thread::Pack, r.plan, false, decltype(Counts::rows), decltype(Counts::cols)>();
}

} // namespace llk
