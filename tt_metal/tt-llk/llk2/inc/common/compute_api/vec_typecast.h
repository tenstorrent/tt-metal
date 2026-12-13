// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_typecast<{.to = F}>(acc): converts every datum of the Dest tensor acc to format F, in place, and returns acc
// re-typed as F (same rows, same release). pack then writes F (or what the packer makes of it).
//
//   auto y = llk::copy(x, acc);                                          // Float32 L1 -> Float32 Dest
//   auto z = llk::vec_typecast<{.to = DataFormat::Float16_b}>(y);         // 1.0 typecast_tile<Float32, Float16_b>
//   llk::pack(z, out_bf16);
//
// Against 1.0 (typecast_tile_init<IN, OUT> + typecast_tile<IN, OUT>(i), fp32_dest_acc_en; the init has no 2.0 call):
//   Float32 in Dest   -> Float16_b   bf16 nearest even on the SFPU (calculate_typecast_fp32_to_fp16b)
//   Float32 in Dest   -> Float32     nothing runs: a bf16 copied into a 32-bit Dest is already a Float32 there
//                                    (1.0's Float16_b -> Float32 issues no code either)
//   Float16_b in Dest -> Float32     nothing runs (the words already hold the Float32)
//   a float in Dest   -> UInt8       the integer part mod 256 on the SFPU (calculate_typecast_fp32_to_uint8)
// When nothing runs the result keeps acc's owner; otherwise it is owned by Sfpu on M.thread.
//
// Modifiers (typecast_modifiers, resolver/typecast_modifiers.h): .to (required), .thread (Math, default, or Pack: the
// thread whose SFPU runs it, as the vec_ calls). Needs a 32-bit Dest (LLK2_DEST_FP32); acc contiguous, 32x32 tiles,
// as the vec_ calls (a ring tensor, a tile of one, a run-time number of tile rows or of one tile row's columns).

#include <cstdint>

#include "kernel_settings.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec.h"
#include "resolver/vec_typecast.h"
#include "resolver/work_counts.h"
#include "tensor/tensor.h"

namespace llk
{

// t re-typed as F: the same Dest rows, release and owner (the result of vec_typecast; also for a tensor whose tile
// views were converted one by one).
template <DataFormat F, const auto& S, class R>
constexpr Tensor<spec_object<with_format(S, F)>, R> as_format(const Tensor<S, R>& t)
{
    if constexpr (has_runtime_size(S))
    {
        return Tensor<spec_object<with_format(S, F)>, R>(t.address, t.release_action(), t.count);
    }
    else
    {
        return Tensor<spec_object<with_format(S, F)>, R>(t.address, t.release_action());
    }
}

template <typecast_modifiers M, const auto& D, class RD>
inline auto vec_typecast(const Tensor<D, RD>& acc)
{
    constexpr Accepts ok = accepted_parts<vec_typecast_op, D, D, M>;
    static_assert(ok.storage, "vec_typecast takes a Dest tensor and converts it in place");
    static_assert(ok.tiles, "vec_typecast takes 32x32 tiles. Not ported: other tile sizes");
    static_assert(ok.layout, "vec_typecast takes a contiguous Dest tensor. Not ported: a window of a wider Dest grid");
    static_assert(
        ok.formats,
        "vec_typecast converts a float in Dest (Float32, or Float16_b) to Float16_b, Float32 or UInt8. Not ported: "
        "integer or block-float sources, other targets");
    static_assert(ok.modifiers, "vec_typecast is driven from the math or the pack thread");
    static_assert(ok.dest_mode, "vec_typecast needs a 32-bit Dest (LLK2_DEST_FP32 = 1), as 1.0's typecast_tile");
    static_assert(ok.runtime, "vec_typecast takes a run-time size as tile rows, or as the tile columns of one tile row");
    constexpr const Resolved& r = resolved<vec_typecast_op, D, D, M>;

    if constexpr (r.plan.math.vec == VecFunction::None)
    {
        return as_format<M.to>(acc);
    }
    else
    {
        llk_lib::acquire<M.thread, Exu::Sfpu, D>();
        const auto counts = work_counts<r.work>(acc, acc);
        llk_lib::vec<M.thread, r.plan, M.kept>(counts, acc.address);
        return as_format<M.to>(as_owned<M.thread, Exu::Sfpu>(acc));
    }
}

// Compile-time configured state (spec A1, scope form): configure the SFPU for a typecast of D now; later typecasts
// of that plan run with .kept = true (no other SFPU op or FPU configure on the thread in between).
template <typecast_modifiers M, const auto& D>
inline __attribute__((always_inline)) void prepare_vec_typecast()
{
    constexpr const Resolved& r = resolved<vec_typecast_op, D, D, M>;
    if constexpr (r.plan.math.vec != VecFunction::None)
    {
        llk_lib::vec_prepare<M.thread, r.plan>();
    }
}

} // namespace llk
