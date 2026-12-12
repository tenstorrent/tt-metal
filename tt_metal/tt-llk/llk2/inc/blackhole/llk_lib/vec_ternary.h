// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_ternary (math or pack): a = f(a, b, c) on the SFPU, tile by tile, a, b and c Dest tensors at any rows. The
// SFPI bodies are llk_lib/vec/addcmul.h and lerp.h; the SFPU setup is the vec driver's (vec_configure); the walk is
// here.
//
//   vec_ternary_params                          function, Dest mode, faces
//   vec_ternary_params_from(Plan)
//   vec_ternary_configure<P>()                  vec_configure: SFPU drained, the SFPU's Dest mode, ADDR_MOD_7 (no
//                                               step), lane config, counters, then the function's init (lerp:
//                                               ADDR_MOD_5, its store step)
//   vec_ternary_execute<P>(a, b, c, n, s...)    n tiles of each operand, 64 Dest rows apart from rows a, b, c;
//                                               s... the function's run-time scalars (FP32 bit patterns)
//
// Where the operands are. 1.0 addresses all three from one Dest base (tile 0 of the section) with the tile indices
// in the load and store immediates. Here a tile's base (MATH_Offset) is the lowest of the three tiles' rows, and the
// other two are their distances from it, in the immediates. Each distance is a constant when the operands are views
// of one tensor (it folds); no address wraps around Dest. With a, b, c = tiles 0, 1, 2 of a section the code is
// 1.0's (base tile 0, immediates 0, 32, 64 vectors).
//
// The walk is 1.0's VectorMode::None for these functions on Blackhole: one call per tile of 32 iterations, the
// function stepping Dest itself through the four faces in order; Dest counter and base back to 0 after each tile.

#include <cstdint>

#include "llk_lib/math_common.h"
#include "llk_lib/platform/sfpu.h"
#include "llk_lib/thread.h"
#include "llk_lib/vec.h"
#include "llk_lib/vec/addcmul.h"
#include "llk_lib/vec/lerp.h"
#include "resolver/plan.h"

namespace llk::llk_lib
{

struct vec_ternary_params
{
    VecFunction function    = VecFunction::None;
    bool dest_fp32          = false;
    std::uint32_t num_faces = 4;
};

constexpr vec_ternary_params vec_ternary_params_from(const Plan& p)
{
    return vec_ternary_params {p.math.vec, p.math.dest_fp32, p.work.num_faces};
}

// The vec driver's parameters for the same call (its configure and the function's init and face take them).
template <vec_ternary_params P>
inline constexpr vec_params vec_ternary_vec_params = vec_params {P.function, VecForm::Exact, VecRegion::All, P.dest_fp32, P.num_faces};

namespace vec_ternary_detail
{

inline constexpr std::uint32_t tile_rows = 64; // a 32x32 tile in Dest rows, either Dest mode

constexpr std::int32_t lowest(const std::int32_t x, const std::int32_t y, const std::int32_t z)
{
    const std::int32_t xy = x < y ? x : y;
    return xy < z ? xy : z;
}

} // namespace vec_ternary_detail

template <vec_ternary_params P>
inline __attribute__((always_inline)) void vec_ternary_configure()
{
    static_assert(P.function == VecFunction::Addcmul || P.function == VecFunction::Lerp, "vec_ternary: Addcmul or Lerp");
    static_assert(P.num_faces == 4, "vec_ternary: 32x32 tiles of four faces");
    vec_configure<vec_ternary_vec_params<P>>();
}

#if LLK2_SFPU_THREAD
template <vec_ternary_params P, class Count, class... Scalars>
inline __attribute__((always_inline)) void vec_ternary_execute(
    const std::uint32_t a, const std::uint32_t b, const std::uint32_t c, const Count n, const Scalars... scalars)
{
    using vec_ternary_detail::tile_rows;
    using F                = vec_function<P.function>;
    constexpr vec_params V = vec_ternary_vec_params<P>;
    static_assert(vec_walks_whole_tile<P.function, V>::value, "vec_ternary: the functions walk a whole tile");
    for (std::uint32_t t = 0; t < value(n); t++)
    {
        const std::uint32_t ra = a + t * tile_rows;
        // Distances from a: constants when a, b and c are views of one tensor.
        const std::int32_t db  = static_cast<std::int32_t>(b - a);
        const std::int32_t dc  = static_cast<std::int32_t>(c - a);
        const std::int32_t low = vec_ternary_detail::lowest(0, db, dc);
        math_dest_row(ra + low);
        // sfpi rows are 2 Dest rows.
        F::template face<V>(
            vec_loop<32, 1> {},
            static_cast<std::uint32_t>(-low) / 2,
            static_cast<std::uint32_t>(db - low) / 2,
            static_cast<std::uint32_t>(dc - low) / 2,
            scalars...);
        platform::sfpu_dest_counter_reset();
    }
}
#endif

// The entry: a = f(a, b, c) over every tile of a (counts.rows x counts.cols) at Dest rows a, b, c, on thread On.
template <Thread On, Plan Pl, class Counts, class... Scalars>
inline __attribute__((always_inline)) void vec_ternary(
    const Counts& counts, const std::uint32_t a, const std::uint32_t b, const std::uint32_t c, const Scalars... scalars)
{
    static_assert(On == Thread::Math || On == Thread::Pack, "the SFPU is driven from the math or the pack thread");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_ternary_params P = vec_ternary_params_from(Pl);
        vec_ternary_configure<P>();
        vec_ternary_execute<P>(a, b, c, value(counts.rows) * value(counts.cols), scalars...);
#endif
    }
}

} // namespace llk::llk_lib
