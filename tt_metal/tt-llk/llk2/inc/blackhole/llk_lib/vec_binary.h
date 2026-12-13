// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, the SFPU functions with more than one Dest operand on Blackhole (ext.vec_binary_family: vec_add, vec_sub,
// vec_mul, vec_max, vec_copy, vec_silu_glu). Ported from llk_math_eltwise_binary_sfpu.h,
// llk_math_eltwise_binary_sfpu_params.h and llk_math_eltwise_sfpu_common.h; the bodies from ckernel_sfpu_binary.h,
// ckernel_sfpu_binary_max_min.h, ckernel_sfpu_copy_dest_values.h and ckernel_sfpu_silu_glu.h (llk_lib/vec/
// binary_arith.h, binary_max.h, copy_dest.h, silu_glu.h), instruction for instruction / expression for expression.
// The same rules as llk_lib/vec.h: HAL calls around the function, SFPI for its body, no init state kept, nothing of
// the 1.0 SFPU library included.
//
//   vec_binary_params                       one struct; configure and execute take the same one
//   vec_binary_params_from(Plan, function)  fills it from the Resolver's Plan and the call's function
//   vec_binary_configure<P>()               waits for math and SFPU to drain, sets the SFPU's Dest mode, resets the
//                                           lane config, programs addr_mod_hold, clears the row counters, then the
//                                           function's init
//   vec_binary_execute<P>(a, b, out, tiles) the function on `tiles` tiles: tile t of out = f(tile t of a, tile t of b).
//                                           a, b, out are the tensors' absolute Dest rows; tiles a ct or an rt
//   vec_binary<On, Plan, Function>(counts, a, b, out)
//                                           the per-thread call the Compute API makes
//
// How the operands are addressed. As in 1.0 (_llk_math_eltwise_binary_sfpu_start_(0) and dst_index * 32 SFPI rows):
// the Dest offset is fixed for the whole call, here at Dest row 0 so the tensors' absolute rows are the addresses,
// and each operand's tile is the address field of the SFPI loads and stores (Dest rows for the instruction-by-
// instruction max, SFPI rows = Dest rows / 2 for the SFPI C++ bodies). So out may be a, b or another tile: every
// iteration loads a and b before it stores out, row for row.
//
// The walk of a tile (1.0's _llk_math_eltwise_sfpu_apply_vector_mode_): All, the 4 faces, one call of 8 iterations
// each (VectorMode::RC); TopFaces, faces 0 and 1 only (VectorMode::R), tile rows 0..15. After each face call the row
// counter's CR moves on one face (two SETRWC half steps), and after each tile it goes back to 0.

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "llk_lib/math_common.h" // set_hold_addr_mod, reset_math_counters, set_math_dest_row
#include "llk_lib/outline.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/sfpu.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/vec_binary_function.h"
#include "resolver/work_counts.h"

#include "llk_lib/vec/binary_arith.h"
#include "llk_lib/vec/binary_max.h"
#include "llk_lib/vec/common.h"
#include "llk_lib/vec/copy_dest.h"
#include "llk_lib/vec/silu_glu.h"

namespace llk::llk_lib
{

// ---- parameters -----------------------------------------------------------------------------------------------------

inline constexpr std::uint32_t vec_binary_max_rwc_step = 15; ///< the largest step SETRWC takes (a 4-bit field)

/// Parameters of a two-operand SFPU function on the thread that drives the SFPU.
struct vec_binary_params
{
    VecBinaryFunction function; ///< which function
    VecRegion region;           ///< the datums of each tile it writes: All or TopFaces
    bool dest_fp32;             ///< 32-bit Dest mode
    std::uint32_t tiles;        ///< tiles of each operand, row-major in Dest
    std::uint32_t face_r_dim;   ///< rows per face
    std::uint32_t num_faces;    ///< faces per tile
};

/// The Plan of a two-operand SFPU function, and the call's function, as parameters.
constexpr vec_binary_params vec_binary_params_from(const Plan& plan, VecBinaryFunction function)
{
    return {
        .function   = function,
        .region     = plan.math.vec_region,
        .dest_fp32  = plan.math.dest_fp32,
        .tiles      = plan.work.tile_rows * plan.work.tile_cols,
        .face_r_dim = plan.work.face_r_dim,
        .num_faces  = plan.work.num_faces,
    };
}

// ---- configure ------------------------------------------------------------------------------------------------------

/// The function's init (llk_lib/vec/<function>.h). flatten: as vec_function_init (llk_lib/vec.h).
template <vec_binary_params P>
inline __attribute__((always_inline, flatten)) void vec_binary_function_init()
{
#ifdef LLK2_SFPU_THREAD
    if constexpr (P.function == VecBinaryFunction::Max)
    {
        vec_binary_max_init();
    }
    else if constexpr (P.function == VecBinaryFunction::SiluGlu)
    {
        vec_silu_glu_init();
    }
    else if constexpr (P.function == VecBinaryFunction::Copy)
    {
        vec_copy_dest_init();
    }
    else
    {
        vec_binary_arith_init();
    }
#endif
}

/// Programs the SFPU for P: Dest mode, lane config, addr_mod_hold, row counters, then the function's init.
template <vec_binary_params P>
inline __attribute__((always_inline)) void vec_binary_configure()
{
    using hal::sync::StallCondition;
    using hal::sync::StallTarget;
    namespace cfg = hal::cfg;
    static_assert(P.num_faces == faces_per_full_tile && P.face_r_dim == max_face_rows, "32x32 tiles only: the face walk assumes four 16-row faces");
    static_assert(P.function != VecBinaryFunction::None, "name an SFPU function");

    // Before any write: the SFPI code this configure sets up may carry replay records the compiler inserted
    // (math_common.h), and the Dest mode below is FPU state too. Explicit, not left to set_hold_addr_mod.
    math_forget_configuration();

    // The SFPU's Dest mode is ALU config, shared with the FPU: wait for both to drain before writing it.
    const auto write_dest_mode = [] __attribute__((always_inline))
    { cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::SFPU_Fp32_enabled, cfg::Sec::S0, P.dest_fp32 ? 1u : 0u>(); };
    platform::stall_scope<StallTarget::Config, StallCondition::MathIdle | StallCondition::SfpuIdle>(write_dest_mode);

    vec_reset_lane_control();
    set_hold_addr_mod(); // the SFPI loads and stores: no counter moves
    reset_math_counters();
    vec_binary_function_init<P>();
}

// ---- execute --------------------------------------------------------------------------------------------------------

/// The function on one face, from the Dest row counter on; a, b, out are the Dest rows of the operands' tiles.
template <vec_binary_params P>
inline __attribute__((always_inline)) void vec_binary_function_face(
    [[maybe_unused]] std::uint32_t a, [[maybe_unused]] std::uint32_t b, [[maybe_unused]] std::uint32_t out)
{
#ifdef LLK2_SFPU_THREAD
    constexpr int n = vec_iterations_per_face;
    // SFPI C++ addresses count SFPI rows: two Dest rows each.
    constexpr std::uint32_t sfpi_row = vec_rows_per_iteration_step;
    if constexpr (P.function == VecBinaryFunction::Max)
    {
        vec_binary_max_iterations<n>(a, b, out);
    }
    else if constexpr (P.function == VecBinaryFunction::SiluGlu)
    {
        vec_silu_glu_iterations<n>(a / sfpi_row, b / sfpi_row, out / sfpi_row);
    }
    else if constexpr (P.function == VecBinaryFunction::Copy)
    {
        vec_copy_dest_iterations<n>(a / sfpi_row, out / sfpi_row);
    }
    else
    {
        vec_binary_arith_iterations<P.function, n, P.dest_fp32>(a / sfpi_row, b / sfpi_row, out / sfpi_row);
    }
#endif
}

/// Tile t of out = f(tile t of a, tile t of b) for t < tiles; a, b and out are the tensors' absolute Dest rows. tiles
/// is a ct (P.tiles) or a run-time count of at most that.
template <vec_binary_params P, class Tiles, ctrt<Tiles, std::uint32_t> = 0>
inline __attribute__((always_inline)) void vec_binary_execute(std::uint32_t a, std::uint32_t b, std::uint32_t out, const Tiles& tiles)
{
    using namespace hal::counters::rwc;
    constexpr std::uint32_t calls        = P.region == VecRegion::TopFaces ? 2 : P.num_faces; // faces 0, 1 (R) or all (RC)
    constexpr std::uint32_t half_face    = P.face_r_dim / 2;                                // two SETRWC steps per face
    constexpr std::uint32_t rows_of_tile = dest_rows_per_tile(P);
    static_assert(half_face <= vec_binary_max_rwc_step, "a half face must fit one SETRWC step");
    constexpr auto next_half_face = MathCounter {.dest = AdvanceAndReset(half_face)};
    if constexpr (wrapper::is_rt_v<Tiles>)
    {
        LLK_ASSERT(wrapper::value(tiles) >= 1 && wrapper::value(tiles) <= P.tiles, "a run-time tile count is outside 1..its bound");
    }

    // The Dest offset at row 0 for the whole call: the operands' rows are their addresses.
    set_math_dest_row(0);
    for (std::uint32_t tile = 0; tile < wrapper::value(tiles); tile++)
    {
        const std::uint32_t step = tile * rows_of_tile;
// unroll 0: one copy of the function's iterations for all the faces of a tile.
#pragma GCC unroll 0
        for (std::uint32_t face = 0; face < calls; face++)
        {
            vec_binary_function_face<P>(a + step, b + step, out + step);
            set<next_half_face>();
            set<next_half_face>();
        }
        set<MathCounter {.dest = Set(0)}>(); // the next tile starts from row 0 of its own addresses
    }
}

// ---- per-thread entry -----------------------------------------------------------------------------------------------

/// configure, then the function on every tile: one out-of-line body per P, shared by every call site with the same
/// parameters (llk_lib/outline.h); the Dest addresses are its arguments.
template <vec_binary_params P, class Tiles>
LLK2_OUTLINE void vec_binary_run(std::uint32_t a, std::uint32_t b, std::uint32_t out, const Tiles tiles)
{
    vec_binary_configure<P>();
    vec_binary_execute<P>(a, b, out, tiles);
}

/// The driving thread's part of a two-operand vec_ call: configure, then the function on every tile.
template <Thread On, Plan Pl, VecBinaryFunction Function>
inline __attribute__((always_inline)) void vec_binary(const WorkCounts<Pl.work>& counts, std::uint32_t a, std::uint32_t b, std::uint32_t out)
{
    static_assert(On == Thread::Math || On == Thread::Pack, "the SFPU is driven from the math or the pack thread");
    constexpr vec_binary_params params = vec_binary_params_from(Pl, Function);
    if constexpr (runs_on<On>)
    {
        vec_binary_run<params>(a, b, out, plan_count<WorkCount::Tiles, Pl.work.tile_rows * Pl.work.tile_cols>(counts));
    }
}

} // namespace llk::llk_lib
