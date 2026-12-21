// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute kernel of a matmul core (r, g).
//
// Per pass j (one transport unit: rt rows x ct columns of the partial product, whole K):
//   DEST += A[rows, :] x W[:, cols] over every K-window, then (relay / final passes) DEST += the partial that landed
//   from the previous chip, pack the bf16 sum to this pass's stage slot.
// Every cross-chip add is therefore the matmul's own fp32 DEST accumulation.
//
// Raw LLK (helper bypass), documented per the helper-first rule:
//   compute_kernel_lib::matmul_block (ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl:214, :307) acquires DEST per
//   K-block per sub-block and spills / reloads the partial through its own interm buffer (or packer L1 accumulation),
//   so (1) the accumulator cannot stay in DEST across all K-windows of a pass and (2) it cannot be seeded from a
//   separate CB (the landed partial) before the first K-block. It also restarts in0 at index 0 every K-block
//   (matmul_block_helpers.inl:293) with no in0 base-offset hook (only In1BaseOffsetFn,
//   matmul_block_helpers.hpp:166), so the resident multi-window A strip cannot be addressed. Closing the gap needs a
//   "seed + no-spill + in0 base offset" mode in the helper. The block operation here is matmul_block_k
//   (api/compute/matmul.h:339) per K-window with the init once per pass, issued as the Blackhole row MOP
//   (matmul_block_init / matmul_block_k<row_mop = true>, bit-identical to the per-tile MOP) one reuse row per call:
//   rt calls of 1 x ct when ct >= rt (the reused A tile's row), else one rt x ct call (ct = 1 there: UNIT_COLS
//   drops to 1 when Mloc > 2, so the reused W column is the call's only reuse row). With a single reuse row the LLK
//   writes the DEST offset once per call and runs one MOP per K step over the row's tiles, instead of one MOP per
//   output tile per K step: 25.3 us per 2 x 2 x 264 pass vs 27.2 (SOL 25.0, HiFi2) in the isolated pass bench
//   (perf_experiments/mm_pass_efficiency). DEST stays row-major, so the pack is unchanged.
//
// Fused leading passes (perf_experiments/pass01_fusion): pass 0 waits for the A strip window by window (the A row
// all-gather, ~48.7 us) while one pass of compute is ~25 us. The host fuses a column's leading step-0 passes (no
// arrival, same ct; n_fused per column) into one group computed window by window as A lands: per K-window b, each
// unit's W window is multiplied into its own DEST half (half-sync: one acquire per unit per window) and packed with
// the packer's L1 accumulation into the unit's fp32 accumulator in cb_acc (n_fused x slot tiles, Float32). The last
// window reloads the accumulator into DEST through unpack-to-dest (cb_acc is UnpackToDestFp32: fp32 exact, never the
// srcA TF32 path), adds its own window in DEST and packs the bf16 sum to the unit's stage slot, in pass order.
// Raw LLK (helper bypass): compute_kernel_lib::matmul_block has packer L1 accumulation, but per K-block over ONE
// output block, with in0 restarted at index 0 (no in0 base offset into the resident window-major A strip) and no
// way to interleave the K-blocks of two outputs that share in0 (each unit has its own W stream, the A window is
// shared); the reload / L1-acc / pack-format switches below are the ones the ttnn matmul kernel uses
// (bmm_large_block_zm_fused_bias_activation.cpp, PACKER_L1_ACC + FP32 reload).
// Seed (relay / final passes, Perf 2): the landed partial is added AFTER the pass's K-windows, so its arrival has a
// whole pass of slack. The fused group ends with every step-0 output at once and the column's next seeded pass starts
// right then: seeded before its windows (a copy into DEST, Perf 1) that relay waited 3-25 us on the slowest chip in
// back-to-back calls. Added last on every relay pass, the whole op measured the same as last only on the first relay
// after the group (287.10 / 299.56 vs 287.11 / 297.79 us), so it is the one seed path. DEST += P as one extra K step per
// output row of the same row-MOP matmul (in0 = one identity tile in cb_ident, in1 = the row's tiles of the landing
// slot): exact, the identity is 1.0 / 0.0 in srcB and P (bf16) sits in srcA, whose bits HiFi2's two phases cover
// (perf_experiments/mm_pass_efficiency MMV_SEED). A copy into DEST cannot add (it overwrites), and an eltwise add
// with DEST reuse would move the fp32 sum through srcA (TF32).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
// Stage zones are permanent; the host compiles them in (MRS_STAGE_ZONES) only for a per-stage breakdown run
// (TT_MRS_STAGE_ZONES=1): the whole-op perf protocol traces 600 programs per profiler read, which leaves ~2 zones per
// RISC per program in the device profiler's DRAM buffer.
#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

void kernel_main() {
    constexpr uint32_t cb_a_strip = get_compile_time_arg_val(0);    // resident A rows (bf16), window-major
    constexpr uint32_t cb_w_window = get_compile_time_arg_val(1);   // W K-window (bf8b), kb x ct row-major
    constexpr uint32_t cb_landing = get_compile_time_arg_val(2);    // landed partials (bf16), one slot per arrival
    constexpr uint32_t cb_stage = get_compile_time_arg_val(3);      // pass outputs (bf16), one slot per pass
    constexpr uint32_t m_max = get_compile_time_arg_val(4);         // rows per core (A window row stride)
    constexpr uint32_t kb = get_compile_time_arg_val(5);            // K tiles per window
    constexpr uint32_t nkb = get_compile_time_arg_val(6);           // K-windows per pass
    constexpr uint32_t n_max = get_compile_time_arg_val(7);         // widest unit (tiles)
    constexpr uint32_t cb_acc = get_compile_time_arg_val(8);        // fused group's fp32 accumulators (UnpackToDestFp32)
    constexpr uint32_t cb_ident = get_compile_time_arg_val(9);      // one identity tile (bf16), late seeds
    constexpr uint32_t slot_tiles = m_max * n_max;
    constexpr uint32_t w_window_tiles = kb * n_max;
    constexpr uint32_t a_window_tiles = m_max * kb;

    uint32_t arg = 0;
    const uint32_t rt = get_arg_val<uint32_t>(arg++);        // rows of this core (<= m_max)
    const uint32_t n_passes = get_arg_val<uint32_t>(arg++);
    const uint32_t n_fused = get_arg_val<uint32_t>(arg++);    // leading passes computed together (1: none)
    const uint32_t n_seeded = get_arg_val<uint32_t>(arg++);   // passes with a landed partial (0: no identity tile)
    const uint32_t pass_args = arg;                           // per pass: ct | has_arrival << 8

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_strip, cb_w_window, cb_stage);
    if (n_seeded > 0) {
        cb_wait_front(cb_ident, 1);  // the reader builds it at kernel start
    }

    uint32_t j0 = 0;
    if (n_fused > 1) {
        MaybeDeviceZoneScope("mm_fused");
        // Every unit of the group: same ct, no arrival (host-guaranteed). W windows arrive unit-interleaved.
        const uint32_t ct = get_arg_val<uint32_t>(pass_args) & 0xFF;
        const uint32_t out_tiles = rt * ct;
        const bool by_rows = ct >= rt;
        auto mm_init = [&]() { matmul_block_init<true>(cb_a_strip, cb_w_window, 0, ct, by_rows ? 1 : rt, kb); };
        mm_init();
        pack_reconfig_data_format(cb_stage, cb_acc);
        for (uint32_t b = 0; b < nkb; ++b) {
            cb_wait_front(cb_a_strip, (b + 1) * a_window_tiles);  // A arrives window by window
            const bool last = b + 1 == nkb;
            const bool spill_push = b + 2 == nkb;  // this spill is the one the last window reloads
            if (last) {
                pack_reconfig_data_format(cb_acc, cb_stage);
                pack_reconfig_l1_acc(0);
            } else if (b == 1) {
                pack_reconfig_l1_acc(1);  // windows 1 .. nkb-2 accumulate onto the spill in L1
            }
            for (uint32_t f = 0; f < n_fused; ++f) {
                tile_regs_acquire();
                if (last && b > 0) {
                    // DEST <- the unit's fp32 sum of windows 0 .. nkb-2 (unpack to DEST: exact).
                    cb_wait_front(cb_acc, slot_tiles);
                    reconfig_data_format_srca(cb_w_window, cb_acc);
                    copy_init(cb_acc);
                    copy_block(cb_acc, 0, 0, out_tiles);
                    reconfig_data_format_srca(cb_acc, cb_w_window);
                    cb_pop_front(cb_acc, slot_tiles);
                    mm_init();
                }
                cb_wait_front(cb_w_window, w_window_tiles);
                if (by_rows) {
                    for (uint32_t r = 0; r < rt; ++r) {
                        matmul_block_k<true>(
                            cb_a_strip, cb_w_window, b * a_window_tiles + r * kb, 0, r * ct, 0, ct, 1, kb, kb, ct);
                    }
                } else {
                    matmul_block_k<true>(cb_a_strip, cb_w_window, b * a_window_tiles, 0, 0, 0, ct, rt, kb, kb, ct);
                }
                cb_pop_front(cb_w_window, w_window_tiles);
                tile_regs_commit();
                if (last) {
                    cb_reserve_back(cb_stage, slot_tiles);
                    tile_regs_wait();
                    for (uint32_t i = 0; i < out_tiles; ++i) {
                        pack_tile(i, cb_stage);
                    }
                    tile_regs_release();
                    cb_push_back(cb_stage, slot_tiles);
                } else {
                    // Unit f's accumulator is tiles f * slot .. of cb_acc. Windows before the reloaded spill pack at
                    // fixed offsets (no CB traffic); the reloaded spill goes through reserve / push (the reload's
                    // wait orders it after the packer), unit by unit, so the write pointer sits on unit f then.
                    if (spill_push) {
                        cb_reserve_back(cb_acc, slot_tiles);
                    }
                    tile_regs_wait();
                    const uint32_t base = spill_push ? 0 : f * slot_tiles;
                    for (uint32_t i = 0; i < out_tiles; ++i) {
                        pack_tile<true>(i, cb_acc, base + i);
                    }
                    tile_regs_release();
                    if (spill_push) {
                        cb_push_back(cb_acc, slot_tiles);
                    }
                }
            }
        }
        j0 = n_fused;
    }

    for (uint32_t j = j0; j < n_passes; ++j) {
        const uint32_t word = get_arg_val<uint32_t>(pass_args + j);
        const uint32_t ct = word & 0xFF;
        const bool has_arrival = (word >> 8) & 1;
        const uint32_t out_tiles = rt * ct;

        tile_regs_acquire();
        {
            MaybeDeviceZoneScope("mm_pass");
            const bool by_rows = ct >= rt;  // one call per reuse row (see the head comment)
            matmul_block_init<true>(cb_a_strip, cb_w_window, 0, ct, by_rows ? 1 : rt, kb);
            for (uint32_t b = 0; b < nkb; ++b) {
                if (j == 0) {
                    cb_wait_front(cb_a_strip, (b + 1) * a_window_tiles);  // A arrives window by window in pass 0
                }
                cb_wait_front(cb_w_window, w_window_tiles);
                if (by_rows) {
                    for (uint32_t r = 0; r < rt; ++r) {
                        matmul_block_k<true>(
                            cb_a_strip, cb_w_window, b * a_window_tiles + r * kb, 0, r * ct, 0, ct, 1, kb, kb, ct);
                    }
                } else {
                    matmul_block_k<true>(cb_a_strip, cb_w_window, b * a_window_tiles, 0, 0, 0, ct, rt, kb, kb, ct);
                }
                cb_pop_front(cb_w_window, w_window_tiles);
            }
            if (has_arrival) {
                {
                    MaybeDeviceZoneScope("mm_seed_wait");
                    cb_wait_front(cb_landing, slot_tiles);
                }
                MaybeDeviceZoneScope("mm_seed_add");
                // DEST row r += I x P(row r): one K step per output row, a 1 x ct call (the pass's init when it runs
                // by rows; an rt x 1 pass re-inits for one reuse row, the next pass inits again anyway).
                reconfig_data_format_srca(cb_w_window, cb_landing);
                if (!by_rows) {
                    matmul_block_init<true>(cb_ident, cb_landing, 0, ct, 1, 1);
                }
                for (uint32_t r = 0; r < rt; ++r) {
                    matmul_block_k<true>(cb_ident, cb_landing, 0, r * ct, r * ct, 0, ct, 1, 1, 1, ct);
                }
                reconfig_data_format_srca(cb_landing, cb_w_window);
                cb_pop_front(cb_landing, slot_tiles);
            }
        }
        tile_regs_commit();
        MaybeDeviceZoneScope("mm_pack");
        cb_reserve_back(cb_stage, slot_tiles);
        tile_regs_wait();
        for (uint32_t i = 0; i < out_tiles; ++i) {
            pack_tile(i, cb_stage);
        }
        tile_regs_release();
        cb_push_back(cb_stage, slot_tiles);
    }
    cb_pop_front(cb_a_strip, nkb * a_window_tiles);
}
