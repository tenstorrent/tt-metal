// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, compute. Each core runs the units its reader takes from the work queue (expert, up to
// unit_tiles row tiles) start to end.
// Per unit:
//   tilize the unit's x tile-rows (bf16) into cb_x;
//   per hidden block j (block_tiles hidden tiles): for each row tile and pair of hidden tiles one matmul over the d
//     tiles into dest [gate h, up h, gate h+1, up h+1] (fp32 dest), the activation on the pack thread in dest, bf16
//     hidden tiles packed out; then the down matmul of the block's hidden tiles into fp32 partials (packer L1
//     accumulation over the blocks);
//   the partials (unpacked straight to dest as fp32) packed untilized to bf16 rows for the writer.
// Precision: x and the hidden activations bf16; gate / up / down accumulate in fp32.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

#include "routed_expert_glu.hpp"
#include "expert_prof.hpp"

namespace {

constexpr uint32_t cb_x_rm = get_named_compile_time_arg_val("cb_x_rm");
constexpr uint32_t cb_gate_up = get_named_compile_time_arg_val("cb_gate_up");
constexpr uint32_t cb_down = get_named_compile_time_arg_val("cb_down");
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_hidden = get_named_compile_time_arg_val("cb_hidden");
constexpr uint32_t cb_partial = get_named_compile_time_arg_val("cb_partial");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan");
constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
constexpr uint32_t NB = get_named_compile_time_arg_val("block_tiles");
constexpr uint32_t MT = get_named_compile_time_arg_val("unit_tiles");
constexpr uint32_t DN_CT = get_named_compile_time_arg_val("down_pack_tiles");  // down output tiles per dest acquire
constexpr bool SWIGLU_OAI = get_named_compile_time_arg_val("swiglu_oai") != 0;
constexpr bool PROF = get_named_compile_time_arg_val("prof") != 0;
constexpr bool FINE = PROF && get_named_compile_time_arg_val("prof_fine") != 0;
constexpr bool GLU_PAIRS = get_named_compile_time_arg_val("glu_pairs") != 0;  // routed_expert_glu_pairs
// Timing study only (wrong output): NO_ACT packs the gate tiles without the activation; NO_MATH keeps only the circular
// buffer protocol (no tilize, matmul, activation, pack or untilize), i.e. the op's data-movement time.
constexpr bool NO_ACT = get_named_compile_time_arg_val("study_no_act") != 0;
constexpr bool NO_MATH = get_named_compile_time_arg_val("study_no_math") != 0;
// Gate / up with the pack thread pipelined over the two dest halves: the packer packs acquire a-1's hidden tiles and
// half a-1 is released while the SFPU already runs acquire a's activation (the default SwiGLU-OAI only).
constexpr bool PACK_PIPE = get_named_compile_time_arg_val("pack_pipe") != 0 && SWIGLU_OAI && !NO_MATH && !NO_ACT;

constexpr uint32_t NUM_BLOCKS = get_named_compile_time_arg_val("num_blocks");
constexpr uint32_t GU_WIDTH = 2 * NB;
constexpr uint32_t GU_TILES = DT * GU_WIDTH;
constexpr uint32_t DN_TILES = NB * DT;
constexpr uint32_t X_MAX = MT * DT;
constexpr uint32_t H_MAX = MT * NB;
constexpr uint32_t P_MAX = MT * DT;

#if defined(TRISC_PACK) || defined(TRISC_MATH)
FORCE_INLINE void glu(uint32_t gate, uint32_t up, uint32_t out) {
    ckernel::routed_expert_glu_tile<SWIGLU_OAI>(gate, up, out);  // the header's default degree / Newton steps
}
#endif

// Profiling only: this thread's Tensix work issued so far has finished (phase times count work, not issue).
FORCE_INLINE void sync_for_prof() {
    if constexpr (PROF) {
        ckernel::tensix_sync();
    }
}

FORCE_INLINE void drain_packer() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK)); }

// dest is not cleared between kernels and the matmuls accumulate into it from their first acquire: clear both halves.
FORCE_INLINE void clear_dest() {
    MATH(({
        using namespace ckernel;
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
        TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
    }));
}

// A value the unpack thread read from L1, given to the math and pack threads.
FORCE_INLINE uint32_t share(uint32_t v) {
    UNPACK(({
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return v;
}

#if defined(TRISC_PACK)
// PACK_PIPE, pack thread, gate / up acquire a (hidden tiles 2a, 2a + 1). For a > 0 the activation of acquire a-1 is
// issued and its dest half still held: its hidden tiles are packed while the SFPU starts on acquire a, and the half is
// released between acquire a's two activation tiles (by then the packer is done with it), so the math thread can start
// acquire a+1 while the SFPU finishes acquire a. The thread issues in order, so each wait sits where its condition is
// already (or about to be) met.
FORCE_INLINE void pipe_acquire(uint32_t a) {
    using namespace ckernel;
    // acquire a committed: MATH_PACK still counts acquire a-1, so the math thread posts FPU_SFPU per commit as well
    t6_semaphore_wait_on_zero<p_stall::STALL_TDMA | p_stall::STALL_SYNC>(semaphore::FPU_SFPU);
    t6_semaphore_get(semaphore::FPU_SFPU);
    if (a > 0) {
        TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
        pack_tile<true>(0, cb_hidden, 2 * a - 2);
        pack_tile<true>(2, cb_hidden, 2 * a - 1);
    }
    // the packer's dest offset still selects half a-1 (a > 0), or half a (a == 0)
    const uint32_t half = a > 0 ? DEST_REGISTER_HALF_SIZE - packer::get_packer_dest_offset()
                                : packer::get_packer_dest_offset();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, half);
    routed_expert_glu_pair<true>(0);
    if (a > 0) {
        tile_regs_release();  // half a-1: waits for the packer, clears the half, flips the packer to half a
    }
    routed_expert_glu_pair<false>(2);
}
#endif

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_gate_up, cb_hidden);
    clear_dest();
    PACK((ckernel::routed_expert_glu_init<SWIGLU_OAI>()));
    if constexpr (PACK_PIPE) {
        MATH((ckernel::t6_semaphore_init(ckernel::semaphore::FPU_SFPU, 0, 2)));
    }

    CircularBuffer cbxrm(cb_x_rm), cbgu(cb_gate_up), cbdn(cb_down), cbx(cb_x), cbh(cb_hidden), cbpart(cb_partial),
        cbout(cb_out), cbplan(cb_plan);
    // slots (each thread its own): 2 unit page waits, 3 tilize phase, 4 x row waits, 5 weight block waits, 6 gate / up
    // phase, 7 down phase, 8 untilize phase, 9 / 10 / 11 see FINE, 12 hidden waits, 13 units, 14 row tiles, 15 output
    // room waits
    expert_prof::Counters<PROF> pc;
    uint32_t tp = 0;  // phase start
    // FINE (profiling only): per dest acquire, the thread's pipe drained before and after its work, slot 9 the gate /
    // up matmul (math) or activation (pack), 10 the down matmul (math) or down packs (pack), 11 the hidden packs
    const auto fine_mark = [&]() {
        if constexpr (FINE) {
            ckernel::tensix_sync();
            pc.mark();
        }
    };
    // PROF, math thread slot 11: matmul calls that found the firmware's throttle flag set (they run the throttled MOP,
    // at most 33 % of the matmul rate; matmul.h's dynamic throttling)
    const auto count_throttled = [&]() {
        if constexpr (PROF) {
            pc.count(11, *ckernel::throttle_ptr & 1);
        }
    };
    const auto fine_add = [&](uint32_t k) {
        if constexpr (FINE) {
            ckernel::tensix_sync();
            pc.add(k);
        }
    };
    // units one page each from the reader (the work queue), up to a page with no row tiles
    while (true) {
        pc.mark();
        cbplan.wait_front(1);
        uint32_t mt = 0;
        UNPACK(({
            asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the unit page
            mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_plan).fifo_rd_ptr << 4)[2];
        }));
        mt = share(mt);
        cbplan.pop_front(1);
        pc.add(2);
        if (mt == 0) {
            break;
        }
        pc.count(13);
        pc.count(14, mt);

        // x rows (bf16) -> tiles
        tp = pc.stamp();
        reconfig_data_format_srca(cb_x_rm);
        pack_reconfig_data_format(cb_x);
        PACK((llk_pack_reconfig_l1_acc(0)));
        if constexpr (!NO_MATH) {
            tilize_init(cb_x_rm, DT, cb_x);
        }
        cbx.reserve_back(X_MAX);
        for (uint32_t m = 0; m < mt; ++m) {
            pc.mark();
            cbxrm.wait_front(DT);
            pc.add(4);
            if constexpr (!NO_MATH) {
                tilize_block(cb_x_rm, DT, cb_x, 0, m * DT);
            }
            cbxrm.pop_front(DT);
        }
        if constexpr (!NO_MATH) {
            tilize_uninit(cb_x_rm, cb_x);
        }
        cbx.push_back(X_MAX);
        cbx.wait_front(X_MAX);
        sync_for_prof();
        pc.since(3, tp);

        cbpart.reserve_back(P_MAX);
        for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
            tp = pc.stamp();
            pc.mark();
            cbgu.wait_front(GU_TILES);
            cbdn.wait_front(DN_TILES);
            pc.add(5);

            // gate / up + activation -> hidden (bf16)
            reconfig_data_format(cb_gate_up, cb_x);
            pack_reconfig_data_format(cb_hidden);
            PACK((llk_pack_reconfig_l1_acc(0)));
            matmul_block_init(cb_x, cb_gate_up, 0, 4, 1, DT);
            cbh.reserve_back(H_MAX);
            if constexpr (PACK_PIPE) {
                PACK((ckernel::routed_expert_glu_block_begin()));
            }
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t s = 0; s < NB / 2; ++s) {
                    tile_regs_acquire();
                    fine_mark();
                    MATH(count_throttled());
                    if constexpr (!NO_MATH) {
                        matmul_block_k(cb_x, cb_gate_up, m * DT, 4 * s, 0, 0, 4, 1, DT, DT, GU_WIDTH);
                    }
                    MATH(fine_add(9));
                    tile_regs_commit();
                    if constexpr (PACK_PIPE) {
                        MATH((ckernel::t6_semaphore_post(ckernel::semaphore::FPU_SFPU)));
                        PACK((pipe_acquire(m * (NB / 2) + s)));
                        continue;
                    }
                    tile_regs_wait();
                    fine_mark();
                    if constexpr (!NO_MATH && !NO_ACT) {
                        PACK(TT_SETC16(
                            DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                        if constexpr (GLU_PAIRS && SWIGLU_OAI) {
                            PACK((ckernel::routed_expert_glu_pairs(2)));
                        } else {
                            PACK((glu(0, 1, 0)));
                            PACK((glu(2, 3, 2)));
                        }
                    }
                    PACK(fine_add(9));
                    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                    if constexpr (!NO_MATH) {
                        pack_tile<true>(0, cb_hidden, m * NB + 2 * s);
                        pack_tile<true>(2, cb_hidden, m * NB + 2 * s + 1);
                    }
                    PACK(fine_add(11));
                    tile_regs_release();
                }
            }
            if constexpr (PACK_PIPE) {
                // the last acquire: its activation, pack and release
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                pack_tile<true>(0, cb_hidden, mt * NB - 2);
                pack_tile<true>(2, cb_hidden, mt * NB - 1);
                tile_regs_release();
                PACK((ckernel::routed_expert_glu_block_end()));
            }
            cbh.push_back(H_MAX);
            pc.mark();
            cbh.wait_front(H_MAX);
            pc.add(12);
            sync_for_prof();
            pc.since(6, tp);
            tp = pc.stamp();

            // partials (fp32) += hidden block @ down block
            drain_packer();  // the hidden packs land before L1 accumulation is turned on
            reconfig_data_format(cb_down, cb_hidden);
            pack_reconfig_data_format(cb_partial);
            PACK((llk_pack_reconfig_l1_acc(j == 0 ? 0 : 1)));
            matmul_block_init(cb_hidden, cb_down, 0, DN_CT, 1, NB);
            for (uint32_t m = 0; m < mt; ++m) {
                for (uint32_t c = 0; c < DT; c += DN_CT) {
                    tile_regs_acquire();
                    fine_mark();
                    MATH(count_throttled());
                    if constexpr (!NO_MATH) {
                        matmul_block_k(cb_hidden, cb_down, m * NB, c, 0, 0, DN_CT, 1, NB, NB, DT);
                    }
                    MATH(fine_add(10));
                    tile_regs_commit();
                    tile_regs_wait();
                    fine_mark();
                    if constexpr (!NO_MATH) {
                        for (uint32_t i = 0; i < DN_CT; ++i) {
                            pack_tile<true>(i, cb_partial, m * DT + c + i);
                        }
                    }
                    PACK(fine_add(10));
                    tile_regs_release();
                }
            }
            drain_packer();  // the next block's accumulating packs must not overtake these
            cbh.pop_front(H_MAX);
            cbgu.pop_front(GU_TILES);
            cbdn.pop_front(DN_TILES);
            sync_for_prof();
            pc.since(7, tp);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cbpart.push_back(P_MAX);
        cbx.pop_front(X_MAX);

        // partials (fp32) -> bf16 rows
        tp = pc.stamp();
        cbpart.wait_front(P_MAX);
        reconfig_data_format_srca(cb_partial);
        pack_reconfig_data_format(cb_out);
        copy_init(cb_partial);
        pack_untilize_dest_init<DN_CT, DT>(cb_out);
        for (uint32_t m = 0; m < mt; ++m) {
            pc.mark();
            cbout.reserve_back(DT);
            pc.add(15);
            for (uint32_t c = 0; c < DT; c += DN_CT) {
                tile_regs_acquire();
                if constexpr (!NO_MATH) {
                    for (uint32_t i = 0; i < DN_CT; ++i) {
                        copy_tile(cb_partial, m * DT + c + i, i);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (!NO_MATH) {
                    pack_untilize_dest<DN_CT, DT>(cb_out, 1, c / DN_CT);
                }
                tile_regs_release();
            }
            cbout.push_back(DT);
        }
        pack_untilize_uninit(cb_out);
        cbpart.pop_front(P_MAX);
        sync_for_prof();
        pc.since(8, tp);
    }
    sync_for_prof();
    pc.end();
    if constexpr (PROF) {
        EXPERT_PROF_EMIT(pc);
    }
}
