// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API: untilize (llk-regen extension llk2.ext.untilize; the form of an op: compute_api/modifiers.h). Threads:
// unpack, math, pack. src's L1 address is read on the unpack thread, out's on the pack thread.
//
//   out = untilize(src, acc, dst);   // src: [1, N] tiles in L1 (N = 2, 3, 4), acc: a Dest tensor of a Dest ring
//                                    // (UntilizeRing below), dst: N pages in L1 for the rows
//
// dst receives src's 32 x (N * 32) datums row-major: row r of the block, N * 32 datums, at byte r * N * 64 (BF16).
// Replaces 1.0's fast_untilize_block (+ fast_untilize_init / _uninit, Blackhole), the path compute_kernel_lib::untilize
// takes for BF16 blocks of 2 or more tiles; and pack_untilize_block for the same blocks.
//
// One op for three units, because the Dest layout between math and the packer is not a tensor any other op reads or
// writes (llk_lib/untilize.h, "The layout"): the unpackers run a plain copy's unpack (one tile per SrcA bank), math
// moves the faces into the layout, the packer reads it in strided mode. acc is the Dest section the layout lives in:
// reserve it from a ring whose spec spans the layout (untilize_dest_spec, 256 rows), release it after the call, as for
// any op whose result is packed (compute_api/dest.h).
//
//   using UntilizeRing = llk::DestRing<llk::untilize_dest_spec>;
//   const auto x   = llk::wait_front_deferred<src_spec>(in);     // or wait_front
//   const auto acc = llk::reserve_back<UntilizeRing>();
//   llk::release(llk::untilize(x, acc, llk::reserve_back<out_spec>(out)));   // pushes dst's pages
//   llk::release(x);
//   llk::release(acc);
//
// Result and owners. out is dst, written, the packers'. untilize takes src over for the unpackers, acc for the FPU,
// then acc (math's) and dst for the packer (compute_api/sync.h).
//
// BF16 (Float16_b) in L1, a 16-bit Dest, a BF16 dst (1.0's fast untilize gate: has_supported_fast_untilize_format).
// Not ported: a 32-bit Dest (1.0: ELWADD with a zero SrcB), block float inputs, one tile (1.0's pack_untilize_block),
// rows wider than four tiles (1.0's strided chunks), a run-time size.

#pragma once

#include <cstdint>

#include "compute_api/counts.h"
#include "compute_api/deferred_ops.h"
#include "compute_api/modifiers.h"
#include "llk_lib/sync.h"
#include "llk_lib/unpack.h"
#include "llk_lib/untilize.h"
#include "resolver/copy.h"
#include "resolver/pack.h"

namespace llk
{

/// The spec of the Dest tensor an untilize lays its block out in: the layout's rows (llk_lib/untilize.h), as a
/// [1, 4]-tile tensor in the kernel's Dest format.
inline constexpr const Spec& untilize_dest_spec =
    dst_spec<default_tile_dim, llk_lib::untilize_dest_rows * dest_row_datums / default_tile_dim, kernel_dest_format>;

namespace detail
{
/// What untilize takes in src: one tile row of 2..4 32x32 BF16 tiles, contiguous, compile-time sized.
template <const Spec& S>
inline constexpr bool untilize_src_ok = S.storage == Storage::L1 && has_default_tiles(S.shape) && is_contiguous(S.shape) && !has_runtime_size(S) &&
                                        S.shape.sizes[TileY] == 1 && S.shape.sizes[TileX] >= llk_lib::untilize_min_tiles &&
                                        S.shape.sizes[TileX] <= llk_lib::untilize_max_tiles && S.format == DataFormat::Float16_b && !S.unpack_to_dest;

/// untilize's body; arrive: src's deferred wait between the unpack configure and execute (deferred_ops.h).
template <const auto& SrcSpec, class RA, const auto& AccSpec, class RD, const auto& O, class RO, class Arrive>
inline __attribute__((always_inline)) auto untilize(const Tensor<SrcSpec, RA>& src, const Tensor<AccSpec, RD>& acc, const Tensor<O, RO>& dst, const Arrive& arrive)
{
    static_assert(untilize_src_ok<SrcSpec>, "untilize takes src in L1: one tile row of 2, 3 or 4 32x32 Float16_b tiles, contiguous, of a compile-time size");
    static_assert(!kernel_settings.dest_fp32, "untilize takes a 16-bit Dest (LLK2_DEST_FP32 0). Not ported: a 32-bit Dest");
    static_assert(
        AccSpec.storage == Storage::Dest && AccSpec.format == kernel_dest_format && llk_lib::dest_rows(AccSpec) >= llk_lib::untilize_dest_rows,
        "untilize lays the block out in acc: a Dest tensor of at least untilize_dest_spec's rows (a DestRing<untilize_dest_spec>)");
    static_assert(
        O.storage == Storage::L1 && equal(O.shape.sizes, SrcSpec.shape.sizes) && has_default_tiles(O.shape) && is_contiguous(O.shape) && !has_runtime_size(O) &&
            O.format == DataFormat::Float16_b,
        "untilize writes dst in L1: src's tile grid, Float16_b, dense");

    // The unpackers' part is a plain copy's (one tile per SrcA bank, in L1 order); its Plan also names the SrcA format.
    constexpr const Resolved& unpack = resolved<copy_op, SrcSpec, SrcSpec, copy_modifiers {}>;
    // The packer's formats and geometry are a plain pack's of the same tiles from Dest to dst.
    constexpr const Resolved& pack = resolved<pack_op, dst_spec<default_tile_dim, SrcSpec.shape.sizes[TileX] * default_tile_dim, kernel_dest_format>, O, pack_modifiers {}>;
    constexpr llk_lib::untilize_params params = llk_lib::untilize_params_from(unpack.plan, pack.plan.pack, kernel_dest_sections);

    llk_lib::acquire<Thread::Unpack, Exu::Unpacker, SrcSpec>();
    llk_lib::acquire<Thread::Math, Exu::Fpu, AccSpec>();
    const auto counts = work_counts<unpack.work>(src, src); // empty: no run-time size
    unpack_arriving<unpack.plan>(counts, arrive, src.address);
    llk_lib::untilize_math<Thread::Math, params>(acc.address);

    // The packer is programmed before math hands acc over (configure reads no tensor), as pack does.
    llk_lib::untilize_pack_configure_entry<Thread::Pack, params>();
    llk_lib::acquire<Thread::Pack, Exu::Packer, owned_by<AccSpec, Thread::Math, Exu::Fpu>>();
    llk_lib::acquire<Thread::Pack, Exu::Packer, O>();
    llk_lib::untilize_pack_execute_entry<Thread::Pack, params>(acc.address, dst.address);
    return as_owned<Thread::Pack, Exu::Packer>(dst);
}
} // namespace detail

/// src's block, row-major, into dst through the Dest tensor acc; dst returned as the packers'.
template <const auto& SrcSpec, class RA, const auto& AccSpec, class RD, const auto& O, class RO>
inline __attribute__((always_inline)) auto untilize(const Tensor<SrcSpec, RA>& src, const Tensor<AccSpec, RD>& acc, const Tensor<O, RO>& dst)
{
    return detail::untilize(src, acc, dst, detail::NoArrive {});
}

namespace detail
{
/// untilize's deferred entry: makes the DeferredKey to the handle's tensor.
struct UntilizeDeferred
{
    template <class Src, const auto& AccSpec, class RD, const auto& O, class RO>
    static inline __attribute__((always_inline)) auto run(const Src& src, const Tensor<AccSpec, RD>& acc, const Tensor<O, RO>& dst)
    {
        return untilize(operand_tensor(DeferredKey(), src), acc, dst, [&]() __attribute__((always_inline)) { arrive(src); });
    }
};
} // namespace detail

/// untilize of a deferred src (compute_api/deferred.h): waited for after the unpack configure.
template <class Src, const auto& AccSpec, class RD, const auto& O, class RO, if_deferred_operands<Src> = 0>
inline __attribute__((always_inline)) auto untilize(const Src& src, const Tensor<AccSpec, RD>& acc, const Tensor<O, RO>& dst)
{
    return detail::UntilizeDeferred::run(src, acc, dst);
}

} // namespace llk
