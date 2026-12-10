// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, the triangle solve on Blackhole (ext.vec_triangle_solve_op, sfpu.triangle_solve): an SFPU op whose math
// RISC reads an L1 tensor. Ported from llk_math_triangle_solve_sfpu_entry.h, llk_triangle_solve_sync.h,
// llk_math_eltwise_binary_sfpu_init<SfpuType::triangle_solve> and cb_api.h get_tile_address; the body from
// ckernel_sfpu_triangle_solve.h (llk_lib/vec/triangle_solve.h), instruction for instruction. No init state is kept.
//
//   vec_triangle_solve_params                      one struct; configure and execute take the same one
//   vec_triangle_solve_params_from(Plan, negated)  fills it from the Resolver's Plan and the call's modifier
//   vec_triangle_solve_configure<P>()              waits for math and SFPU to drain, sets the SFPU's Dest mode,
//                                                  resets the lane config, programs addr_mod_hold (1.0's ADDR_MOD_7),
//                                                  clears the row counters
//   vec_triangle_solve_execute<P>(l, rhs, out)     the solve: L1 data cache on for it and invalidated, the body, the
//                                                  cache back as the firmware left it
//   vec_triangle_solve<On, Plan, Negated>(l, rhs, out)
//                                                  the per-thread call the Compute API makes
//
// The L1 hand-off (1.0's get_tile_address + MATH -> UNPACK release, now inside the op). L's address is valid on the
// unpack thread only (compute_api/dataflow.h: a front's pointer). So, per call:
//   unpack  sends l (the byte address) to math on the unpack -> math mailbox, then waits on the math -> unpack mailbox
//           for math's release and checks its tag. It returns only then, so the kernel's release(l) (the pop), which
//           runs on unpack after the call, cannot precede math's last load of L
//   math    takes the address from its mailbox (sent after unpack's wait_front: the page is written), solves, and posts
//           the release once every load of L has returned (each load feeds an instruction word the RISC has issued)
//   pack    nothing
// The mailboxes are FIFOs that pair by program order; read_value (unpack -> math) and copy (math -> unpack) use the same
// two, each op consuming its own words before it returns, so the pairs stay in order. The tag catches a mispairing
// with LLK_ASSERT, as 1.0's does.
//
// Dest: as in 1.0 (_llk_math_eltwise_sfpu_start_(0) and dst_index * 64), the Dest offset is 0 for the whole call and
// the tensors' absolute Dest rows are the address fields of the body's loads and stores.

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/sync.h"
#include "llk_assert.h"
#include "llk_lib/math_common.h" // set_hold_addr_mod, reset_math_counters, set_math_dest_row
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/l1_cache.h"
#include "llk_lib/platform/mailbox.h"
#include "llk_lib/platform/sfpu.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"

#include "llk_lib/vec/common.h"
#include "llk_lib/vec/triangle_solve.h"

namespace llk::llk_lib
{

/// The tag of math's release of L on the math -> unpack mailbox ('TSLR', 1.0's TRIANGLE_SOLVE_L_RELEASED).
inline constexpr std::uint32_t vec_triangle_solve_l_released = 0x54534C52;

/// Parameters of the triangle solve on the math thread.
struct vec_triangle_solve_params
{
    bool dest_fp32;           ///< 32-bit Dest mode
    bool l_negated;           ///< L's tile holds -L below the diagonal
    std::uint32_t face_r_dim; ///< rows per face
    std::uint32_t num_faces;  ///< faces per tile
};

/// The Plan of the triangle solve, and the call's l_negated, as parameters.
constexpr vec_triangle_solve_params vec_triangle_solve_params_from(const Plan& plan, bool l_negated)
{
    return {
        .dest_fp32  = plan.math.dest_fp32,
        .l_negated  = l_negated,
        .face_r_dim = plan.work.face_r_dim,
        .num_faces  = plan.work.num_faces,
    };
}

/// Programs the SFPU for P: Dest mode, lane config, addr_mod_hold, row counters (1.0's
/// _llk_math_eltwise_binary_sfpu_init_<SfpuType::triangle_solve>: _init_sfpu_config_reg + reset_counters).
template <vec_triangle_solve_params P>
inline __attribute__((always_inline)) void vec_triangle_solve_configure()
{
    using hal::sync::StallCondition;
    using hal::sync::StallTarget;
    namespace cfg = hal::cfg;
    static_assert(P.num_faces == faces_per_full_tile && P.face_r_dim == max_face_rows, "32x32 tiles only: the solve's Dest layout assumes four 16-row faces");
    static_assert(P.dest_fp32, "the triangle solve runs on a 32-bit Dest");

    // Before any write: the SFPI code this configure sets up may carry replay records the compiler inserted
    // (math_common.h), and the Dest mode below is FPU state too. Explicit, not left to set_hold_addr_mod.
    math_forget_configuration();

    const auto write_dest_mode = [] __attribute__((always_inline))
    { cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::SFPU_Fp32_enabled, cfg::Sec::S0, P.dest_fp32 ? 1u : 0u>(); };
    platform::stall_scope<StallTarget::Config, StallCondition::MathIdle | StallCondition::SfpuIdle>(write_dest_mode);

    vec_reset_lane_control();
    set_hold_addr_mod(); // the body's loads and stores: no counter moves (1.0's ADDR_MOD_7)
    reset_math_counters();
#ifdef LLK2_SFPU_THREAD
    vec_triangle_solve_init();
#endif
}

/// The solve on the math thread: L at L1 byte address l, RHS the Dest tile at absolute row rhs, X to the one at out.
template <vec_triangle_solve_params P>
inline __attribute__((always_inline)) void vec_triangle_solve_execute(
    [[maybe_unused]] std::uint32_t l, [[maybe_unused]] std::uint32_t rhs, [[maybe_unused]] std::uint32_t out)
{
    LLK_ASSERT(rhs != out, "vec_triangle_solve: out must be another Dest tile than rhs");
    // L is read through the L1 data cache (1.0's L_CACHED = true): on for the solve when the firmware left it off, and
    // invalidated first: it may still hold these addresses from an earlier tile the packer or the NoC wrote.
    constexpr bool switch_cache = !platform::l1_cache::on_at_entry;
    if constexpr (switch_cache)
    {
        platform::l1_cache::set<true>();
    }
    platform::l1_cache::invalidate();
    set_math_dest_row(0); // the Dest offset at row 0: the operands' rows are their addresses
#ifdef LLK2_SFPU_THREAD
    vec_triangle_solve_tile<P.l_negated>(rhs, out, l);
#endif
    if constexpr (switch_cache)
    {
        platform::l1_cache::set<false>();
        platform::l1_cache::invalidate();
    }
}

/// Every thread's part of a vec_triangle_solve call: see the top of this file. l is L's byte address (valid on unpack),
/// rhs and out the Dest tensors' absolute rows (valid on math).
template <Thread On, Plan Pl, bool Negated>
inline __attribute__((always_inline)) void vec_triangle_solve(
    [[maybe_unused]] std::uint32_t l, [[maybe_unused]] std::uint32_t rhs, [[maybe_unused]] std::uint32_t out)
{
    static_assert(On == Thread::Math, "the triangle solve is driven from the math thread");
    constexpr vec_triangle_solve_params params = vec_triangle_solve_params_from(Pl, Negated);
    using platform::mailbox::Thread;
    if constexpr (runs_on<::llk::Thread::Unpack>)
    {
        platform::mailbox::write(Thread::Math, l);
        [[maybe_unused]] const std::uint32_t msg = platform::mailbox::read(Thread::Math);
        LLK_ASSERT(msg == vec_triangle_solve_l_released, "vec_triangle_solve: unexpected math -> unpack mailbox word");
    }
    if constexpr (runs_on<On>)
    {
        const std::uint32_t l_address = platform::mailbox::read(Thread::Unpack);
        vec_triangle_solve_configure<params>();
        vec_triangle_solve_execute<params>(l_address, rhs, out);
        platform::mailbox::write(Thread::Unpack, vec_triangle_solve_l_released); // every load of L has returned
    }
}

} // namespace llk::llk_lib
