// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 / DataflowBuffer (DFB) FPU compute kernel for binary_ng, Quasar-native: the binary op on each output tile,
// with each operand in its mode (A_MODE, B_MODE; kernels_qsr/common/operand_walk.hpp).
//
// Diverges from kernels_dfb/compute/eltwise_binary_no_bcast_dfb.cpp in four ways: thread c of C
// processes its own share of num_tiles; a borrowed shard's tiles past the largest multiple of C
// come through the tail rings (TAIL_TILES); a ROW operand is expanded with unary_bcast<ROW>, one compute batch at a
// time, into its staging ring, which the binary op reads; and a held operand (COL, SCALAR) is expanded once per page
// change into its held ring, and a VALUE operand is one ring entry, which the binary op reads at entry 0 for every
// tile. Which tiles a thread gets is the DFB's assignment.
//
// Otherwise mirrors the CircularBuffer kernels/compute/eltwise_binary_no_bcast.cpp, with the CB->DFB
// swap. Uses the same define machinery the descriptor factory builds: BINARY_OP / BINARY_OP_TYPE
// (the binary op), HAS_ACTIVATIONS / PREPROCESS / PROCESS_POST_ACTIVATIONS (lhs/rhs/post activation
// chains), PACK_RELU (fused RELU fast path). Apart from the tail rings and the expansions, the reader and the writer
// absorb every layout difference.
//
// DFB operand naming mirrors the CB CBIndex mapping:
//   dfb::pre_lhs  (= CBIndex::c_0)   dfb::pre_rhs (= c_1)   dfb::out (= c_2)
//   dfb::post_lhs (= c_3, used only when LHS has activations)   dfb::post_rhs (= c_4, RHS activations)
// post_* default to pre_* when that operand has no activations (HAS_ACTIVATIONS(op) == 0).
//   dfb::stage_lhs, dfb::stage_rhs: the expanded tiles of a ROW operand, one compute batch per compute thread.
//   dfb::held_lhs, dfb::held_rhs: the expanded page of a held operand, two entries per compute thread.

#include <cstdint>

#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "eltwise_utils_common.hpp"
#include "ttnn/operations/experimental/quasar/binary_ng/device/kernels_qsr/common/operand_walk.hpp"
#if A_FILLED || B_FILLED
#error "a filled operand runs on the SFPU kernel: fp32 runs nothing on the FPU kernel"
#endif
#if HAS_MAIN_RING
// Its format reference names dfb::pre_lhs, which a program with no borrowed ring does not have.
#include "eltwise_utils_dfb.hpp"
#endif

void kernel_main() {
#if HAS_MAIN_RING
    const uint32_t num_tiles = get_arg(args::num_tiles);

    constexpr uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);

    constexpr auto dfb_pre_lhs_id = static_cast<uint32_t>(dfb::pre_lhs);
    constexpr auto dfb_pre_rhs_id = static_cast<uint32_t>(dfb::pre_rhs);
    constexpr auto dfb_out_id = static_cast<uint32_t>(dfb::out);

    // post_lhs/post_rhs DFBs (c_3/c_4) exist only when that operand has an activation chain, so the
    // factory binds dfb::post_lhs / dfb::post_rhs only in that case. Guard the references with #if (not
    // a ?: ) so the no-activation build, where the accessors are unbound, still compiles. When absent,
    // the post id aliases the pre id (PREPROCESS is a no-op and the binary op reads pre directly). A held operand runs
    // its chain while it expands, and has no post ring.
#if HAS_ACTIVATIONS(LHS) && !A_HELD
    constexpr uint32_t dfb_post_lhs_id = static_cast<uint32_t>(dfb::post_lhs);
#else
    constexpr uint32_t dfb_post_lhs_id = dfb_pre_lhs_id;
#endif
#if HAS_ACTIVATIONS(RHS) && !B_HELD
    constexpr uint32_t dfb_post_rhs_id = static_cast<uint32_t>(dfb::post_rhs);
#else
    constexpr uint32_t dfb_post_rhs_id = dfb_pre_rhs_id;
#endif
    // The ring that the binary op reads for each operand: a ROW operand's staging ring, a held operand's held ring,
    // else its post ring. A held or VALUE operand is read at entry 0 for every tile.
#if A_ROW
    constexpr uint32_t dfb_stage_lhs_id = static_cast<uint32_t>(dfb::stage_lhs);
    constexpr uint32_t dfb_bin_lhs_id = dfb_stage_lhs_id;
#elif A_HELD
    constexpr uint32_t dfb_held_lhs_id = static_cast<uint32_t>(dfb::held_lhs);
    constexpr uint32_t dfb_bin_lhs_id = dfb_held_lhs_id;
#else
    constexpr uint32_t dfb_bin_lhs_id = dfb_post_lhs_id;
#endif
#if B_ROW
    constexpr uint32_t dfb_stage_rhs_id = static_cast<uint32_t>(dfb::stage_rhs);
    constexpr uint32_t dfb_bin_rhs_id = dfb_stage_rhs_id;
#elif B_HELD
    constexpr uint32_t dfb_held_rhs_id = static_cast<uint32_t>(dfb::held_rhs);
    constexpr uint32_t dfb_bin_rhs_id = dfb_held_rhs_id;
#else
    constexpr uint32_t dfb_bin_rhs_id = dfb_post_rhs_id;
#endif
    constexpr bool a_one_entry = A_HELD || A_VALUE;
    constexpr bool b_one_entry = B_HELD || B_VALUE;

    compute_kernel_hw_startup(dfb_bin_lhs_id, dfb_bin_rhs_id, dfb_out_id);
#ifdef PACK_RELU
    pack_relu_config(ReluConfig::zero());
#endif

#if not(HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST))
    binary_tiles_init<true, BINARY_OP_TYPE>(dfb_bin_lhs_id, dfb_bin_rhs_id);
#endif

    DataflowBuffer dfb_post_lhs(dfb_post_lhs_id);
    DataflowBuffer dfb_post_rhs(dfb_post_rhs_id);
    DataflowBuffer dfb_out(dfb_out_id);
    // An activation chain reads its operand from the pre ring. Each object drains once, at kernel exit.
#if HAS_ACTIVATIONS(LHS) && !A_HELD
    DataflowBuffer dfb_pre_lhs(dfb_pre_lhs_id);
#endif
#if HAS_ACTIVATIONS(RHS) && !B_HELD
    DataflowBuffer dfb_pre_rhs(dfb_pre_rhs_id);
#endif
#if A_ROW
    DataflowBuffer dfb_stage_lhs(dfb_stage_lhs_id);
#endif
#if B_ROW
    DataflowBuffer dfb_stage_rhs(dfb_stage_rhs_id);
#endif
#if A_HELD
    DataflowBuffer dfb_held_lhs(dfb_held_lhs_id);
    bool holding_lhs = false;
#endif
#if B_HELD
    DataflowBuffer dfb_held_rhs(dfb_held_rhs_id);
    bool holding_rhs = false;
#endif
#if A_HELD || B_HELD
    // The change bits of the batch's first tile (bit 0 a, bit 1 b): a held operand expands its new page there.
    uint32_t batch_changed = 0;
#endif

    // A VALUE operand is one entry for the whole op: wait for it once, and pop it at the end. Its activation chain runs
    // once, into its post ring. Every compute thread takes its entry, also with no tiles.
#if A_VALUE
    PREPROCESS(LHS, dfb_pre_lhs, dfb_post_lhs, dfb_out_id, 1);
    dfb_post_lhs.wait_front(1);
#endif
#if B_VALUE
    PREPROCESS(RHS, dfb_pre_rhs, dfb_post_rhs, dfb_out_id, 1);
    dfb_post_rhs.wait_front(1);
#endif

    // Inline helper to process n tiles
    auto process_tiles = [&](uint32_t n) {
#if A_HELD
        hold_dfb<A_MODE == QSR_MODE_COL ? BroadcastType::COL : BroadcastType::SCALAR, (HAS_ACTIVATIONS(LHS) != 0)>(
            dfb_post_lhs,
            dfb_held_lhs,
            dfb_out_id,
            n,
            (batch_changed & 1u) != 0,
            holding_lhs,
            [&]([[maybe_unused]] uint32_t i) { PROCESS_ACTIVATIONS(LHS, i); });
#elif !A_VALUE
        PREPROCESS(LHS, dfb_pre_lhs, dfb_post_lhs, dfb_out_id, n);
        dfb_post_lhs.wait_front(n);
#endif
#if A_ROW
        // The activation chain, if any, ran on the row tiles. Their row 0 now fills each tile the binary op reads.
        expand_dfb<BroadcastType::ROW>(dfb_post_lhs, dfb_stage_lhs, dfb_out_id, n);
        dfb_post_lhs.pop_front(n);
        dfb_stage_lhs.wait_front(n);
#endif

#if B_HELD
        hold_dfb<B_MODE == QSR_MODE_COL ? BroadcastType::COL : BroadcastType::SCALAR, (HAS_ACTIVATIONS(RHS) != 0)>(
            dfb_post_rhs,
            dfb_held_rhs,
            dfb_out_id,
            n,
            (batch_changed & 2u) != 0,
            holding_rhs,
            [&]([[maybe_unused]] uint32_t i) { PROCESS_ACTIVATIONS(RHS, i); });
#elif !B_VALUE
        PREPROCESS(RHS, dfb_pre_rhs, dfb_post_rhs, dfb_out_id, n);
        dfb_post_rhs.wait_front(n);
#endif
#if B_ROW
        expand_dfb<BroadcastType::ROW>(dfb_post_rhs, dfb_stage_rhs, dfb_out_id, n);
        dfb_post_rhs.pop_front(n);
        dfb_stage_rhs.wait_front(n);
#endif

        dfb_out.reserve_back(n);

        // An expansion and an activation chain each reprogram the unpacker and the math, so the binary op's init
        // runs again for each batch.
#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST) or A_ROW or B_ROW or A_HELD or B_HELD
        binary_tiles_init<true, BINARY_OP_TYPE>(dfb_bin_lhs_id, dfb_bin_rhs_id);
#endif
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            BINARY_OP(dfb_bin_lhs_id, dfb_bin_rhs_id, a_one_entry ? 0u : i, b_one_entry ? 0u : i, i);
            PROCESS_POST_ACTIVATIONS(i);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, dfb_out_id);
        }
        tile_regs_release();

        dfb_out.push_back(n);
#if A_ROW
        dfb_stage_lhs.pop_front(n);
#elif !A_HELD && !A_VALUE
        dfb_post_lhs.pop_front(n);
#endif
#if B_ROW
        dfb_stage_rhs.pop_front(n);
#elif !B_HELD && !B_VALUE
        dfb_post_rhs.pop_front(n);
#endif
    };

    // Thread c of C consumes its own share. WHICH tiles is the DFB's business, so unlike the
    // dataflow kernels only the trip count changes here. The DFB hands consumer thread c the
    // sub-stream {c, c+C, ...}, whose length is floor(n/C) + (c < n mod C): low thread ids take
    // the remainder. A truncating divide would leave num_tiles % C entries unconsumed and hang.
    const uint32_t num_threads = get_num_threads();
    const uint32_t my_tiles = (num_tiles / num_threads) + ((get_my_thread_id() < (num_tiles % num_threads)) ? 1u : 0u);

#if A_HELD || B_HELD
    // This thread's tiles are c, c + C, ... of the cluster's walk. A cursor follows them, as the reader's does, to find
    // each change of a held operand's page. A batch ends at the next multiple of the batch size, as in the same-shape
    // loop below, or earlier where a held page changes: every tile of a batch reads one held entry.
    ComputeWalk walk = compute_walk(get_my_thread_id(), num_threads);
    constexpr uint32_t held_mask = (A_HELD ? 1u : 0u) | (B_HELD ? 2u : 0u);
    binary_ng_qsr::for_each_batch(
        walk.cursor, walk.step, my_tiles, num_tiles_per_cycle, held_mask, [&](uint32_t n, uint32_t changed) {
            batch_changed = changed;
            process_tiles(n);
        });
#if A_HELD
    if (holding_lhs) {
        dfb_held_lhs.pop_front(1);
    }
#endif
#if B_HELD
    if (holding_rhs) {
        dfb_held_rhs.pop_front(1);
    }
#endif
#else
    const uint32_t num_full_chunks = my_tiles / num_tiles_per_cycle;
    for (uint32_t chunk = 0; chunk < num_full_chunks; ++chunk) {
        process_tiles(num_tiles_per_cycle);
    }
    // The batch need not divide a thread's share, so a remainder can be left. Dropping it would hang a NoC
    // writer on credits that never arrive, or leave borrowed output tiles uncomputed. Mirrors kernels_dfb's
    // compute kernel.
    const uint32_t remainder = my_tiles % num_tiles_per_cycle;
    if (remainder > 0) {
        process_tiles(remainder);
    }
#endif
#if A_VALUE
    dfb_post_lhs.pop_front(1);
#endif
#if B_VALUE
    dfb_post_rhs.pop_front(1);
#endif
#else
    // No borrowed ring: a shard smaller than C lives entirely in the tail rings.
    compute_kernel_hw_startup(
        static_cast<uint32_t>(dfb::pre_lhs_tail),
        static_cast<uint32_t>(dfb::pre_rhs_tail),
        static_cast<uint32_t>(dfb::out_tail));
#endif
#if TAIL_TILES
#if HAS_ACTIVATIONS(LHS) or HAS_ACTIVATIONS(RHS) or HAS_ACTIVATIONS(POST) or defined(PACK_RELU)
#error "the tail rings carry no activation chain or fused RELU: the factory runs no tail beside one"
#endif
    // A borrowed shard's tiles past the largest multiple of C: one tail entry per compute thread. A thread
    // past TAIL_TILES computes on padding, which the writer drops.
    {
        constexpr auto dfb_tail_lhs_id = static_cast<uint32_t>(dfb::pre_lhs_tail);
        constexpr auto dfb_tail_rhs_id = static_cast<uint32_t>(dfb::pre_rhs_tail);
        constexpr auto dfb_tail_out_id = static_cast<uint32_t>(dfb::out_tail);
        DataflowBuffer dfb_tail_lhs(dfb_tail_lhs_id);
        DataflowBuffer dfb_tail_rhs(dfb_tail_rhs_id);
        DataflowBuffer dfb_tail_out(dfb_tail_out_id);
        binary_tiles_init<true, BINARY_OP_TYPE>(dfb_tail_lhs_id, dfb_tail_rhs_id);
        // pack_tile keeps writing to the ring the packer was set up for, whatever id it is given, so
        // retarget it; the format is the output's already.
        pack_init(dfb_tail_out_id);
        dfb_tail_lhs.wait_front(1);
        dfb_tail_rhs.wait_front(1);
        dfb_tail_out.reserve_back(1);
        tile_regs_acquire();
        BINARY_OP(dfb_tail_lhs_id, dfb_tail_rhs_id, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dfb_tail_out_id);
        tile_regs_release();
        dfb_tail_out.push_back(1);
        dfb_tail_lhs.pop_front(1);
        dfb_tail_rhs.pop_front(1);
    }
#endif
}
