// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec (math or pack): an SFPU function on every tile of a Dest tensor, in place. The driver here owns everything
// around a function: the SFPU setup, the Dest offset of each tile, the walk over the region's faces and the row
// counter steps; each function's arithmetic is SFPI code in llk_lib/vec/<function>.h (llk_lib/vec/common.h has
// their shape).
//
//   vec_params                    function, form, region, Dest mode, faces (llk_lib/vec/common.h)
//   vec_params_from(Plan)
//   vec_configure<P>()            waits for the SFPU to drain, the SFPU's Dest mode, the address modifier SFPI loads
//                                 and stores use (7: no step), the lane config reset, the row counters reset, then
//                                 the function's init
//   vec_execute<P>(row, n, s...)  n tiles at Dest rows row, row + 64, ...; s... the function's run-time scalars
//                                 (FP32 bit patterns)
//
// Which thread. The math or the pack thread drives the SFPU (vec_modifiers::thread). Each has its own Dest offset
// register, row counters and address modifiers, so configure and execute are the same on both; the row is the
// tensor's absolute Dest row (the ring section's base included), on either thread. The hand-off into and out of
// the SFPU is the owners' (llk_lib/sync.h), not the op's: the Compute API acquires the tensor for Sfpu on the
// driving thread first (math: a STALLWAIT for the FPU; pack: math posts math_pack_sync and pack takes it), and the
// next op acquires the result from Sfpu.
//
// The region walk (1.0's VectorMode and step_faces): All runs faces 0, 1, 2, 3; LeftFaces faces 0 and 2 (tile
// columns 0..15, column 0 included); LeftFacesEvenColumns faces 0 and 2 with half the iterations, two vectors
// apart (the even columns). After each face the Dest counter moves to the next face from the face base, whatever
// the function left it at; after each tile counter and base go back to 0.
//
// A function may walk a whole tile in one face call (vec_function<F>::whole_tile<P>(), llk_lib/vec/common.h): the
// driver then calls it once per tile with 32 iterations, as 1.0's VectorMode::None (the exp's hand-scheduled forms).
//
// Adding a function:
//   1. resolver/vec_function.h      one VecFunction entry
//   2. resolver/vec.h               its row in vec_traits (forms, regions)
//   3. llk_lib/vec/<function>.h     vec_function<VecFunction::X> {init, face} (shape: llk_lib/vec/common.h), and
//                                   its #include below
//   4. compute_api/vec.h            vec_<function>(acc, scalars...), three lines on detail::vec
//   5. a host check in tests/host/vec_test.cpp and a case in tools/llk2_regen/vec_op_tests.py
// A function that needs more than SFPI in a face (a stepping address modifier, LOADMACRO, a replay) programs it in
// its init; the spec allows the fast exp to reprogram its modifier in execute.

#include <cstdint>

#include "hal/sync.h"
#include "llk_lib/configured.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/sfpu.h"
#include "llk_lib/thread.h"
#include "llk_lib/vec/common.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

// The functions (one file each).
#include "llk_lib/vec/add_scalar.h"
#include "llk_lib/vec/exp.h"
#include "llk_lib/vec/fill.h"
#include "llk_lib/vec/gelu_tanh.h"
#include "llk_lib/vec/hardtanh.h"
#include "llk_lib/vec/mul_scalar.h"
#include "llk_lib/vec/recip.h"
#include "llk_lib/vec/reduce.h"
#include "llk_lib/vec/rsqrt.h"
#include "llk_lib/vec/silu.h"
#include "llk_lib/vec/square.h"
#include "llk_lib/vec/trig.h"
#include "llk_lib/vec/typecast.h"

namespace llk::llk_lib
{

constexpr vec_params vec_params_from(const Plan& p)
{
    return vec_params {p.math.vec, p.math.vec_form, p.math.vec_region, p.math.dest_fp32, p.work.num_faces, p.math.scale};
}

inline constexpr std::uint32_t vec_tile_rows = 64; // a 32x32 tile in Dest rows, either Dest mode

namespace vec_detail
{

// The region's faces: which, how many iterations each, how many vectors apart. WholeTile (All only): one call of
// 32 iterations for the whole tile, the function stepping Dest itself across the faces.
template <VecRegion R, bool WholeTile = false>
struct region_walk
{
    static_assert(!WholeTile || R == VecRegion::All, "vec: a whole-tile walk is the All region");
    static constexpr std::uint32_t faces      = WholeTile ? 1 : R == VecRegion::All ? 4 : 2;
    static constexpr std::uint32_t face_step  = R == VecRegion::All ? 1 : 2; // faces from one walked face to the next
    static constexpr std::uint32_t iterations = WholeTile ? 32 : R == VecRegion::LeftFacesEvenColumns ? 4 : 8;
    static constexpr std::uint32_t step       = R == VecRegion::LeftFacesEvenColumns ? 2 : 1;
};

inline constexpr std::uint32_t face_rows = 16;

#if defined(LLK2_VEC_KEEP_CONFIGURED)
// Kernel opt-in (spec experiment, A1 for the SFPU): the vec function this thread's SFPU state was last configured
// for. A call of the same function with the same params skips vec_configure (the constants, macros and replay slots it
// would write are already there); any other one configures and takes the tag. Only for kernels whose thread runs
// nothing else that writes the SFPU's state (the SDPA kernels: vec functions on the pack thread, packs).
template <vec_params P>
inline constexpr char tag     = 0;
inline const char* configured = nullptr;
#endif

} // namespace vec_detail

template <vec_params P>
inline __attribute__((always_inline)) void vec_configure()
{
    static_assert(P.function != VecFunction::None, "vec: no function");
    static_assert(P.num_faces == 4, "vec: 32x32 tiles of four faces");
    configured::forget_for_sfpu(); // see there

    // No SFPU instruction of an earlier op may still read the config being changed.
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::SfpuIdle>();
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_SFPU_Fp32_enabled)>(P.dest_fp32 ? 1 : 0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_7, 0, 0, 0); // SFPI's loads and stores: no step
    platform::sfpu_lane_config_reset();
    platform::sfpu_counters_reset();
    vec_function<P.function>::template init<P>();
}

#if LLK2_SFPU_THREAD
template <vec_params P, class Count, class... Scalars>
inline __attribute__((always_inline)) void vec_execute(const std::uint32_t row, const Count n, const Scalars... scalars)
{
    using W = vec_detail::region_walk<P.region, vec_walks_whole_tile<P.function, P>::value>;
    using F = vec_function<P.function>;
    for (std::uint32_t t = 0; t < value(n); t++)
    {
        math_dest_row(row + t * vec_tile_rows);
#pragma GCC unroll 0
        for (std::uint32_t f = 0; f < W::faces; f++)
        {
            F::template face<P>(vec_loop<W::iterations, W::step> {}, scalars...);
            if (f + 1 < W::faces)
            {
                platform::sfpu_dest_step_from_base<W::face_step * vec_detail::face_rows>();
            }
        }
        platform::sfpu_dest_counter_reset();
    }
}
#endif

// The entry: every tile of the tensor at Dest row `row` (rows x cols tiles, 64 rows apart), on thread On.
// Configured state of the SFPU (only for the check of a kept call): one tag per plan.
template <vec_params P>
inline char vec_configured_tag = 0;

// The configure step of the entry (llk::prepare_* runs it alone). Kept: the thread's SFPU holds P's configuration
// (configured.h, compile-time form): only the SFPU counter reset.
template <Thread On, Plan Pl, bool Kept = false>
inline __attribute__((always_inline)) void vec_prepare()
{
    static_assert(On == Thread::Math || On == Thread::Pack, "the SFPU is driven from the math or the pack thread");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_params P = vec_params_from(Pl);
        if constexpr (Kept)
        {
            configured::check_kept_sfpu(&vec_configured_tag<P>);
            platform::sfpu_counters_reset();
        }
        else
        {
            vec_configure<P>();
            if constexpr (configured::enabled)
            {
                configured::held_sfpu = &vec_configured_tag<P>;
            }
        }
#endif
    }
}

template <Thread On, Plan Pl, bool Kept = false, class Counts, class... Scalars>
inline __attribute__((always_inline)) void vec(const Counts& counts, const std::uint32_t row, const Scalars... scalars)
{
    static_assert(On == Thread::Math || On == Thread::Pack, "the SFPU is driven from the math or the pack thread");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_params P = vec_params_from(Pl);
#if defined(LLK2_VEC_KEEP_CONFIGURED)
        // The SDPA kernels' run-time tag (vec_detail): a call of the function this thread last configured skips the
        // configure. A kept call (compile-time form) never configures.
        if constexpr (!Kept)
        {
            if (vec_detail::configured != &vec_detail::tag<P>)
            {
                vec_prepare<On, Pl, false>();
                vec_detail::configured = &vec_detail::tag<P>;
            }
        }
        else
        {
            vec_prepare<On, Pl, true>();
        }
#else
        vec_prepare<On, Pl, Kept>();
#endif
        vec_execute<P>(row, value(counts.rows) * value(counts.cols), scalars...);
#endif
    }
}

} // namespace llk::llk_lib
