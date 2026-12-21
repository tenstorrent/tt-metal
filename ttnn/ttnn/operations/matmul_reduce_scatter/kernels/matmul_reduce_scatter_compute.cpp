// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute (matmul cores only).
//
// Per round r (step t = r / C, chunk c = r % C), in transport order, ROW-MAJOR and DEST-resident (Perf 2):
//   for each row s of the round, DEST (fp32, 1 x nb) = A row s (cb_act, row blocks of ka K-tiles) @ W columns of step t
//   (cb_weight, resident), all of K accumulated in DEST (no fp32 piece in L1, no packer L1 accumulation over K, no
//   separate combine pass). Then:
//   - t == 0 (this chip starts the chain): the row is packed bf16 into cb_finished (the port pulls it from there).
//   - t > 0: the PACKER folds the upstream chip's bf16 partial in: row s is packed with packer L1 accumulation onto its
//     land row (cb_land slot r - C), in place. The finished piece of a t > 0 round therefore lives in the land slot (the
//     port and the own-block store read it there); cb_finished gets one nb-page push per row as the "row done" signal
//     only (no data), and the writer releases those slots without waiting for the port's ack. Only the PACK thread
//     waits for the land (it polls cb_land's tiles_received; the unpacker never touches cb_land), so the math runs on
//     into the other DEST half: the land is needed before row 2's matmul, not after row 0's.
//   Head (round 0 only): W of step 0 is still streaming in, so a row-major row 0 would wait for all of it (measured
//   +13 us); round 0 keeps the K-block-major order (packer L1 accumulation into cb_acc, then a copy pass to bf16). Every
//   later round's W is resident before the round starts (cb_weight holds two steps: the writer streams step t + 1
//   during step t).
//
// W: the step's pages stay fronted (cumulative waits on the step's first round); the step's last round pops the whole
// step after its last row's matmul.
//
// Precision (same config: HiFi2, fp32 DEST, bf16 / bf8b / bf16): the K sum stays fp32 in DEST; the cross-chip add is the
// packer's L1 accumulation onto the bf16 land row (one more bf16 rounding of the local partial than the previous fp32
// DEST add). Worst chip PCC 0.999991, rel RMS 5.14e-3 (previous path 4.61e-3), median got/true 0.9972 (= ttnn.matmul
// HiFi2's own bias); deterministic. Measured option kept for the record (changelog "Perf 2"): an exact fold on the math
// thread (identity tile in0 x land in1 per row, srcA reconfig bf8b <-> bf16 per row) gives rel RMS 4.83e-3 at +3.6 us.
//
// RAW LLK — measured helper bypass (do NOT "fix" back to compute_kernel_lib helpers):
//   ckernel::matmul_block_k<row_mop> as in Perf 1 (kb inner steps per call, Blackhole row MOP), accumulated over all of
//   K in one DEST acquire; the land fold by packer L1 accumulation into a CB slot this kernel consumes (pack_tile<true>
//   at an absolute land-slot index) with a PACK-thread wait on the CB's received counter. compute_kernel_lib::matmul_block
//   has no K-resident DEST row accumulation and compute_kernel_lib::add (the combine it replaces) is a separate
//   unpack -> add -> pack pass with no pack-thread wait: whole op (fastest chip) 360.9 us with the helper combine ->
//   351.4 us this path without the A read-ahead -> 341.3 us with it (perf_experiments/dest_resident_combine).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/reg_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#define MRS_ZONE_IF(name, cond, ...)   \
    do {                               \
        if (cond) {                    \
            DeviceZoneScopedN(name);   \
            __VA_ARGS__;               \
        } else {                       \
            __VA_ARGS__;               \
        }                              \
    } while (0)
#else
#define MaybeDeviceZoneScope(name)
#define MRS_ZONE_IF(name, cond, ...) \
    do {                             \
        __VA_ARGS__;                 \
    } while (0)
#endif
#endif

namespace ckl = compute_kernel_lib;

#ifndef MRS_ROW_MOP
#define MRS_ROW_MOP 0
#endif

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight = get_compile_time_arg_val(1);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_land = get_compile_time_arg_val(3);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(4);
    constexpr uint32_t mb = get_compile_time_arg_val(5);
    constexpr uint32_t nb = get_compile_time_arg_val(6);
    constexpr uint32_t kb = get_compile_time_arg_val(7);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t rounds_per_step = get_compile_time_arg_val(9);  // C
    constexpr uint32_t num_steps = get_compile_time_arg_val(10);       // G
    constexpr uint32_t ka = get_compile_time_arg_val(11);  // A K-tiles per row block (row-major rounds)
    constexpr uint32_t Kt = num_k_blocks * kb;
    constexpr uint32_t piece_tiles = mb * nb;
    constexpr uint32_t weight_block_tiles = kb * nb;
    constexpr uint32_t weight_step_tiles = Kt * nb;
    constexpr uint32_t act_block_tiles = mb * kb;
    constexpr uint32_t a_row_blocks = Kt / ka;
    constexpr uint32_t kpa = ka / kb;  // W K-blocks per A row block
    constexpr bool row_mop = MRS_ROW_MOP != 0;
    constexpr uint32_t num_rounds = num_steps * rounds_per_step;
    static_assert(nb <= 4, "fp32 half-sync DEST holds 4 tiles");
    static_assert(ka % kb == 0 && Kt % ka == 0, "A row blocks are whole W K-blocks");

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weight, cb_acc);

    {
        // ---- round 0: K-block-major (W of step 0 streams in), packer L1 accumulation, then a copy pass ----
        DataflowBuffer acc_in(cb_acc), finished_out(cb_finished);
        {
            MaybeDeviceZoneScope("mm_round");
            ckernel::matmul_block_init<row_mop>(cb_act, cb_weight, false, nb, 1, kb);
            cb_reserve_back(cb_acc, piece_tiles);
            for (uint32_t j = 0; j < num_k_blocks; ++j) {
                {
                    MaybeDeviceZoneScope("mm_wait_in");  // head: both operands of the K-block from DRAM
                    cb_wait_front(cb_act, act_block_tiles);
                    cb_wait_front(cb_weight, (j + 1) * weight_block_tiles);
                }
                if (j == 1) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
                for (uint32_t s = 0; s < mb; ++s) {
                    tile_regs_acquire();
#ifndef SKIP_COMPUTE
                    ckernel::matmul_block_k<row_mop>(
                        cb_act, cb_weight, s * kb, j * weight_block_tiles, 0, false, nb, 1, kb, kb, nb);
#endif
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < nb; ++i) {
                        pack_tile<true>(i, cb_acc, s * nb + i);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_act, act_block_tiles);
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_push_back(cb_acc, piece_tiles);
            if (rounds_per_step == 1) {
                cb_pop_front(cb_weight, weight_step_tiles);
            }
        }
        {
            MaybeDeviceZoneScope("combine_round");
            ckl::copy<ckl::input(cb_acc), ckl::output(cb_finished)>(
                ckl::IterationShape::tiles(piece_tiles), acc_in, finished_out);
        }
        // back to the matmul: srcA = W (in1), srcB = A (in0), pack = bf16 cb_finished
        reconfig_data_format(cb_weight, cb_act);
        PACK((pack_reconfig_data_format(cb_finished)));
    }
    constexpr uint32_t r0 = 1;  // rounds done K-block-major (the head)
    ckernel::matmul_block_init<row_mop>(cb_act, cb_weight, false, nb, 1, kb);
    bool l1_acc_on = false;

    for (uint32_t r = r0; r < num_rounds; ++r) {
        const uint32_t t = r / rounds_per_step;
        const uint32_t c = r % rounds_per_step;
        const bool last_of_step = c + 1 == rounds_per_step;
        MaybeDeviceZoneScope("mm_round");
        for (uint32_t s = 0; s < mb; ++s) {
            tile_regs_acquire();
            for (uint32_t h = 0; h < a_row_blocks; ++h) {
                // unpacker: the A row block (zone sampled on step 1 for the marker budget)
                MRS_ZONE_IF("mm_wait_in", t == 1, cb_wait_front(cb_act, ka));
                for (uint32_t jj = 0; jj < kpa; ++jj) {
                    const uint32_t j = h * kpa + jj;
                    if (c == 0 && s == 0) {
                        // the step's first row: W of the step (streamed during the previous step) is fronted cumulatively
                        MRS_ZONE_IF("mm_wait_w", t == 1, cb_wait_front(cb_weight, (j + 1) * weight_block_tiles));
                    }
#ifndef SKIP_COMPUTE
                    ckernel::matmul_block_k<row_mop>(
                        cb_act, cb_weight, jj * kb, j * weight_block_tiles, 0, false, nb, 1, ka, kb, nb);
#endif
                }
                cb_pop_front(cb_act, ka);
            }
            if (last_of_step && s + 1 == mb) {
                cb_pop_front(cb_weight, weight_step_tiles);  // the writer may stream step t + 2 into these pages
            }
            // pack_acc: the packer folds the land. Row s is packed with L1 accumulation ONTO the upstream chip's bf16
            // partial in the land slot (in place), so the finished piece of a t > 0 round lives in cb_land's slot
            // r - C (the port and the own-block store read it there); cb_finished still carries one nb-page push per
            // row as the "row done" signal (no data). Only the PACK thread waits for the land, so the math runs
            // ahead into the other DEST half: the land is needed before row 2's matmul, not after row 0's.
            tile_regs_commit();
            MRS_ZONE_IF("out_wait", t == 1, cb_reserve_back(cb_finished, nb));
            tile_regs_wait();
            if (t > 0) {
                if (s == 0) {
                    const uint32_t need = (r - rounds_per_step + 1) * piece_tiles;
                    MaybeDeviceZoneScope("land_wait");  // packer: the upstream chip's piece landed (one-line zone name)
                    PACK(({
                        volatile tt_l1_ptr uint32_t* rx = get_cb_tiles_received_ptr(cb_land);
                        while (static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(rx))) < need) {
                        }
                    }));
                }
                if (!l1_acc_on) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                    l1_acc_on = true;
                }
                const uint32_t slot = (r - rounds_per_step) * piece_tiles + s * nb;
                for (uint32_t i = 0; i < nb; ++i) {
                    pack_tile<true>(i, cb_land, slot + i);
                }
            } else {
                for (uint32_t i = 0; i < nb; ++i) {
                    pack_tile(i, cb_finished);
                }
            }
            tile_regs_release();
            cb_push_back(cb_finished, nb);
        }
    }
}
