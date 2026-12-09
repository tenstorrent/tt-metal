// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The OpApi of vec_triangle_solve (ext.vec_triangle_solve_op, sfpu.triangle_solve) on Blackhole: L X = RHS by forward
// substitution on the SFPU, L unit lower-triangular. in0 is L, a tensor in L1 at a buffer's front (the unpackers'),
// which the math RISC reads with its own loads (the unpackers never touch it); in1 is RHS in Dest. The result X goes
// to a third Dest tensor out (out != rhs), which the Compute API checks against the result spec. Nothing is unpacked:
// the Plan's unpack streams are None and its walk is empty.
//
//   accepts   L in L1 and the unpackers' (from wait_front, not popped), one 32x32 FP32 tile; rhs in Dest, one 32x32
//             FP32 tile, with a 32-bit Dest; no run-time sizes; driven from the math thread
//   options   the SFPU reads and writes Dest in FP32; the result has rhs's spec
//   work      rhs's tile grid (one tile) and the tile geometry
//   plan      the Dest mode
//
// Not ported (refused at compile time), outside the usage contract (pg_gp3:137 only, sfpu_mapping.json):
// a Float16_b L (1.0's L_FORMAT = Float16_b), more than one tile per call, a 16-bit Dest, the pack thread, and 1.0's
// uncached reads (L_CACHED = false: L is always read through the math RISC's L1 data cache, invalidated first).

#pragma once

#include <cstdint>

#include "resolver/resolver.h"
#include "resolver/vec_triangle_solve_modifiers.h"

namespace llk
{

/// accepts: see the file comment. l is in0, rhs in1.
constexpr Accepts vec_triangle_solve_accepts(const Spec& l, const Spec& rhs, const vec_triangle_solve_modifiers& mods, const KernelSettings& settings)
{
    const bool storage = l.storage == Storage::L1 && l.thread == Thread::Unpack && l.exu == Exu::Unpacker && rhs.storage == Storage::Dest;
    const bool tiles   = has_default_tiles(l.shape) && has_default_tiles(rhs.shape) && faces_per_tile(l.shape) == 4 && faces_per_tile(rhs.shape) == 4;
    const bool shapes  = tile_count(l.shape) == 1 && tile_count(rhs.shape) == 1;
    const bool formats = l.format == DataFormat::Float32 && rhs.format == DataFormat::Float32;
    const bool dest    = settings.dest_fp32;
    const bool mod     = mods.thread == Thread::Math;
    const bool runtime = !has_runtime_size(l) && !has_runtime_size(rhs);
    return {.storage = storage, .tiles = tiles, .shapes = shapes, .formats = formats, .modifiers = mod, .dest_mode = dest, .runtime = runtime};
}

/// options: the SFPU reads and writes Dest in FP32; L is read by the RISC, not unpacked; the result has rhs's spec.
constexpr OpConfig vec_triangle_solve_options(const Spec& l, const Spec& rhs, const vec_triangle_solve_modifiers&, const KernelSettings&)
{
    return {
        .in0           = {.where = Where::None, .format = l.format},
        .in1           = {.where = Where::Dest, .format = rhs.format},
        .math_fidelity = math_fidelity_lofi, // no fidelity phases
        .result        = rhs,
    };
}

/// work: rhs's tile grid; no K.
constexpr Work vec_triangle_solve_work(const Spec&, const Spec& rhs, const OpConfig&)
{
    return tile_grid_work(rhs);
}

/// plan: nothing unpacked; the Dest mode on the SFPU.
constexpr Plan vec_triangle_solve_plan(const Spec&, const Spec&, const vec_triangle_solve_modifiers&, const OpConfig& config, const Work& work)
{
    const MathPlan math {
        .math_fidelity   = config.math_fidelity,
        .dest_fp32       = is_32bit_format(config.result.format),
        .format          = config.in1.format,
        .transpose_faces = false,
    };
    return {.in0 = {}, .in1 = {}, .walk = {}, .math = math, .pack = {}, .work = work};
}

inline constexpr OpApi<vec_triangle_solve_modifiers> vec_triangle_solve_op {
    &vec_triangle_solve_accepts, &vec_triangle_solve_options, &vec_triangle_solve_work, &vec_triangle_solve_plan};

} // namespace llk
