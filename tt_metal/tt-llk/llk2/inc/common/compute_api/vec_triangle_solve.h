// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API: vec_triangle_solve (ext.vec_triangle_solve_op, sfpu.triangle_solve). Solves L X = RHS for one 32x32
// tile by forward substitution on the SFPU, L unit lower-triangular: the diagonal is implicit and never read, nor is
// the upper triangle. L is an L1 tensor at a buffer's front, read in place by the math RISC (never unpacked, never in
// Dest, never rounded); RHS and X are two different Dest tiles.
//
//   const auto l = llk::wait_front<l_spec>(cb_l);                          // FP32 32x32, the unpackers'
//   const auto x = llk::vec_triangle_solve(l, llk::tile(acc, 0), llk::tile(acc, 1));
//   llk::release(l);                                                       // pop: after math's last read of L
//
// Against 1.0: triangle_solve_tile_init(); triangle_solve_tile<DataFormat::Float32, false>(cb_l, 0, 0, 1), bit for bit
// (the same TTI stream and the same L1 reads, llk_lib/vec/triangle_solve.h). The init has no 2.0 call: the op
// configures the SFPU itself.
//
// The L1 hand-off is the op's, on every thread (llk_lib/vec_triangle_solve.h): unpack sends L's address to math and
// does not return until math has released L (math -> unpack mailbox, after its last L1 load), so a release(l) after
// the call cannot pop the page while math still reads it. 1.0's get_tile_address + llk_unpack_triangle_solve_wait_l_released.
//
// Modifiers: vec_triangle_solve_modifiers (resolver/vec_triangle_solve_modifiers.h).
//   .l_negated  the tile holds -L below the diagonal (1.0's L_NEGATED); default false
//   .thread     Thread::Math (the default and the only one)
// Refused at compile time (resolver/vec_triangle_solve.h): L not at a buffer's front, a Float16_b L, more than one
// tile, a 16-bit Dest, the pack thread, an out of another shape or format than rhs. Not ported: 1.0's uncached reads (L_CACHED = false).
//
// Result and owners: rhs and out are taken over for the SFPU on math (out may hold a value another unit is still
// writing or reading); the result is out, now the SFPU's on math. L keeps its owner (the unpackers): the hand-off of L
// to math is the address on the mailbox, which unpack sends after its wait_front returned.

#pragma once

#include <cstdint>

#include "compute_api/counts.h"
#include "compute_api/modifiers.h"
#include "llk_lib/sync.h"
#include "llk_lib/vec_triangle_solve.h"
#include "resolver/vec_triangle_solve.h"

namespace llk
{

/// X = L^-1 rhs (L unit lower-triangular, read from L1) into out; returns out as the SFPU's on math.
template <vec_triangle_solve_modifiers Mods = vec_triangle_solve_modifiers {}, const auto& L, class RL, const auto& B, class RB, const auto& Dst, class RD>
inline __attribute__((always_inline)) auto vec_triangle_solve(const Tensor<L, RL>& l, const Tensor<B, RB>& rhs, const Tensor<Dst, RD>& out)
{
    constexpr const Accepts& ok = accepted_parts<vec_triangle_solve_op, L, B, Mods>;
    static_assert(ok.storage, "vec_triangle_solve reads L from L1 at a buffer's front (wait_front) and rhs from Dest");
    static_assert(ok.tiles, "vec_triangle_solve takes 32x32 tiles of four 16x16 faces");
    static_assert(ok.shapes, "vec_triangle_solve solves one tile per call: L and rhs are one tile each");
    static_assert(ok.formats, "vec_triangle_solve takes an FP32 L and an FP32 rhs. Not ported: a Float16_b L");
    static_assert(ok.dest_mode, "vec_triangle_solve needs a 32-bit Dest (LLK2_DEST_FP32)");
    static_assert(ok.modifiers, "vec_triangle_solve is driven from the math thread only");
    static_assert(ok.runtime, "vec_triangle_solve takes no run-time sizes");
    static_assert(Dst.storage == Storage::Dest, "out is a Dest tensor");

    constexpr const Resolved& r = resolved<vec_triangle_solve_op, L, B, Mods>;
    static_assert(
        equal(r.config.result.shape.sizes, Dst.shape.sizes) && same_runtime_size(r.config.result, Dst) && r.config.result.format == Dst.format,
        "out has rhs's shape and format");

    llk_lib::acquire<Mods.thread, Exu::Sfpu, B>();
    llk_lib::acquire<Mods.thread, Exu::Sfpu, Dst>();
    llk_lib::vec_triangle_solve<Mods.thread, r.plan, Mods.l_negated>(l.address, rhs.address, out.address);
    return as_owned<Mods.thread, Exu::Sfpu>(out);
}

} // namespace llk
