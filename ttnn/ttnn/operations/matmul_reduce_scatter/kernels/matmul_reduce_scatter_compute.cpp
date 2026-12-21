// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute (TRISCs). Two roles, selected by the MRS_PORT define.
//
// Matmul core: matmul_unit per round — the resident band of A (m_band x Kt) times the round's W column (Kt x COL_UNIT,
// pushed in K blocks of KB), all Kt accumulated in ONE fp32 DEST window (HiFi2 by default), one bf16 pack of the
// m_band x COL_UNIT output into cb_partial_out. Each K block is waited for and popped on its own (the data movement's
// KB protocol), so round 0 starts on the first K block of the band that lands.
//
// RAW LLK — measured helper bypass (do NOT "fix" back to compute_kernel_lib::matmul_block). The helper's K loop
// acquires and packs DEST once per K block: with KB < Kt it spills every K block's fp32 partial (packer L1 acc into an
// fp32 interm CB) and on the last K block reloads it into DEST (copy_init + copy_block + matmul_block_init, the unpacker
// first waiting for the previous K block's pack); it cannot keep one output block in DEST across K blocks the producer
// pushes separately, and KB = Kt (whole K in DEST) forces the band to arrive as one 786 KB block, which loses the
// round-0 overlap (whole op 236.3 vs 229.8 us). It also issues one matmul_block per K step; matmul_block_k<row_mop>
// runs a K block's KB steps as one LLK call with one MOP per step (Blackhole row MOP, bit-identical to the per-tile
// MOP). Measured on glm53_dense_ffn_down_packed2 (1x4 ring, HiFi2, fp32 DEST): compute alone 10.46 -> 9.13 us per
// round (36.8 -> 32.1 cycles per tile-matmul; HiFi2 SOL 32); whole op fastest chip 229.9 -> 218.0 us, slowest
// 243.1 -> 235.7 us (whole_k_rounds bake-off, Perf 1). Same precision contract: fp32 DEST accumulation, bf16 out.
//
// Round-0 wave (wave = R > 1 rounds, the host's WAVE_ROUNDS clamped to W_DEPTH, the rounds and L1): while the band
// lands K block by K block, rounds 0..R-1 are computed K-outer: as K block b of the band lands, it is multiplied into
// each of the R rounds (their W arrives K-major from the writer: one block of R x KB tiles per K block), so the fill
// overlaps R rounds of work instead of one third of a round per K block. DEST (fp32, half-sync) holds one round's
// output block, so between K blocks each round's fp32 partial lives in slot r of an fp32 CB (cb_wave): K block 0
// packs it, K blocks 1..last-1 accumulate onto it in the packer (L1 accumulation, fp32), K block last reloads it into
// DEST with an exact unpack-to-DEST copy (cb_wave is UnpackToDestFp32), multiplies the last K block on top and packs
// bf16 into cb_partial_out as today. Accumulation stays fp32 throughout; the association of the K-block partials
// differs from one DEST window (bit-identical on the focus case, 1-ulp bf16 differences in 2-48 of ~8M outputs at
// HiFi4 / K 4096). Rounds R.. run the whole-K path below unchanged.
// RAW LLK — measured (Perf 2 round0_wave). compute_kernel_lib::matmul_block cannot express the wave: its K loop is per
// output block (it cannot interleave several output blocks' K blocks against one input K block, nor read in1 at a
// per-round offset of a CB block it pops once per K block), and its packer-L1-acc spill keeps one interm region per
// call. Measured on glm53_dense_ffn_down_packed2 (1x4 ring, HiFi2, fp32 DEST), eval harness, fastest / slowest chip:
// 211.55 / 228.61 -> 205.98 / 223.40 us and 211.59 / 229.40 -> 206.21 / 223.28 us (two sessions, order reversed);
// rounds 0..2 done (zones, chip 0) 38.5 / 47.6 / 56.7 -> 40.2 / 43.7 / 47.2 us.
//
// Row piece (last-round balance): the host may give my last round only rows [r0, r0 + rows) of the band (one piece of
// an extra unit split over several grid columns). Same raw path, re-initialised for rt_dim = rows, in0 tiles from row
// r0 of each K block (the band is still waited for and popped K block by K block); `rows` tiles are packed. Each output
// tile is the same K sequence in the same fp32 DEST: bit-identical to the full round's tile.
//
// Port / final core: add_strip per (step >= 1, half column) — compute_kernel_lib::add of own partial + landed partial sum,
// accumulated in fp32 DEST (fp32_dest_acc_en) and packed bf16: every cross-device addition is fp32. Ports first copy
// their chain-start strips (step 0, bf16 -> DEST -> bf16: exact) into the sum CB, so the writer sends every strip from
// one CB and the port's L1 holds no pass CB (it goes to the landing ring, op_design: L1 landing). Final cores
// (MRS_FINAL) stream it one DEST window at a time (wait, add, pack, push, pop per 4 tiles): the reader pushes each grid
// row's unit as it lands and the writer stores chunks, so the add and the store start on the first unit.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#ifndef MRS_PORT
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#else
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#endif

// Stage zones: opt-in (MRS_STAGE_ZONES=1 in the host environment adds the define). Always on, the per-round and
// per-strip zones overflow the device profiler's buffer and the whole-op measurement loses programs.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

#ifndef MRS_PORT

void kernel_main() {
    constexpr uint32_t cb_act_band = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight_block = get_compile_time_arg_val(1);
    constexpr uint32_t cb_partial_out = get_compile_time_arg_val(2);
    constexpr uint32_t m_band = get_compile_time_arg_val(3);
    constexpr uint32_t col_unit = get_compile_time_arg_val(4);
    constexpr uint32_t KB = get_compile_time_arg_val(5);
    constexpr uint32_t Kt = get_compile_time_arg_val(6);
    constexpr uint32_t num_kblocks = Kt / KB;
    constexpr uint32_t kblock_tiles = m_band * KB;  // band layout [K block][row][k]: K block b is contiguous
    constexpr uint32_t out_tiles = m_band * col_unit;
    static_assert(col_unit == 1, "matmul_block_k: in1_k_stride = col_unit = 1, row MOP over the single in1 column");
    static_assert(out_tiles <= compute_kernel_lib::DEST_AUTO_LIMIT, "the round's output block is one DEST window");
    constexpr uint32_t cb_wave = get_compile_time_arg_val(7);  // fp32 slots of the wave's rounds (UnpackToDestFp32)
    constexpr uint32_t wave = get_compile_time_arg_val(8);     // rounds computed K-outer while the band lands
    const uint32_t rounds = get_arg_val<uint32_t>(0);
    const uint32_t last_r0 = get_arg_val<uint32_t>(1);    // last round: first band row
    const uint32_t last_rows = get_arg_val<uint32_t>(2);  // last round: band rows (m_band: a whole unit)
    // the reader and the writer compute the same R (no band re-push for rounds 1..R-1; the wave's W goes out K-major)
    const uint32_t R = (wave > 1 && num_kblocks > 1) ? (rounds < wave ? rounds : wave) : 1;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_band, cb_weight_block, cb_partial_out);
    MaybeDeviceZoneScope("MM-ALL-ROUNDS");
    reconfig_data_format(cb_weight_block, cb_act_band);  // matmul: srcA = in1, srcB = in0
    PACK((pack_reconfig_data_format(cb_partial_out)));
    ckernel::matmul_block_init<true>(cb_act_band, cb_weight_block, false, col_unit, m_band, KB);
    uint32_t r_first = 0;
    if (R > 1) {
        // cb_wave holds slot r of every wave round, reserved once; K block last-1 pushes the slots one by one (so the
        // write pointer then sits on slot r: relative index 0), K block last reloads and pops them in order.
        cb_reserve_back(cb_wave, R * out_tiles);
        PACK((pack_reconfig_data_format(cb_wave)));
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            const bool last = b + 1 == num_kblocks;
            const bool push = b + 2 == num_kblocks;
            if (last) {
                PACK((pack_reconfig_data_format(cb_partial_out)));
                PACK((llk_pack_reconfig_l1_acc(0)));
            } else if (b == 1) {
                PACK((llk_pack_reconfig_l1_acc(1)));  // K blocks 1..last-1 accumulate onto slot r (fp32)
            }
            cb_wait_front(cb_act_band, kblock_tiles);
            cb_wait_front(cb_weight_block, R * KB);  // K block b of the R wave columns: round r at offset r * KB
            for (uint32_t r = 0; r < R; ++r) {
                tile_regs_acquire();
                if (last) {
                    // exact fp32 reload of round r's partial (K blocks 0..last-1) into DEST 0..out_tiles-1
                    cb_wait_front(cb_wave, out_tiles);
                    reconfig_data_format_srca(cb_weight_block, cb_wave);
                    copy_init(cb_wave);
                    copy_block(cb_wave, 0, 0, out_tiles);
                    cb_pop_front(cb_wave, out_tiles);
                    reconfig_data_format_srca(cb_wave, cb_weight_block);
                    ckernel::matmul_block_init<true>(cb_act_band, cb_weight_block, false, col_unit, m_band, KB);
                }
#ifndef SKIP_COMPUTE
                ckernel::matmul_block_k<true>(
                    cb_act_band, cb_weight_block, 0, r * KB, 0, false, col_unit, m_band, KB, KB, col_unit);
#endif
                tile_regs_commit();
                if (last) {
                    cb_reserve_back(cb_partial_out, out_tiles);
                    tile_regs_wait();
                    pack_block(0, cb_partial_out, out_tiles);  // fp32 DEST -> bf16
                    tile_regs_release();
                    cb_push_back(cb_partial_out, out_tiles);
                } else {
                    const uint32_t slot = push ? 0 : r * out_tiles;
                    tile_regs_wait();
                    for (uint32_t t = 0; t < out_tiles; ++t) {
                        pack_tile<true>(t, cb_wave, slot + t);
                    }
                    tile_regs_release();
                    if (push) {
                        cb_push_back(cb_wave, out_tiles);
                    }
                }
            }
            cb_pop_front(cb_weight_block, R * KB);
            cb_pop_front(cb_act_band, kblock_tiles);
        }
        r_first = R;
    }
    for (uint32_t r = r_first; r < rounds; ++r) {
        // last-round balance: my last round may be rows [last_r0, last_r0 + last_rows) of an extra unit (the host never
        // puts a piece inside the wave)
        const bool piece = r + 1 == rounds && last_rows != m_band;
        const uint32_t rows = piece ? last_rows : m_band;
        const uint32_t in0_first = piece ? last_r0 * KB : 0;
        const uint32_t n_out = rows * col_unit;
        if (piece) {
            ckernel::matmul_block_init<true>(cb_act_band, cb_weight_block, false, col_unit, rows, KB);
        }
        tile_regs_acquire();
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            cb_wait_front(cb_act_band, kblock_tiles);
            cb_wait_front(cb_weight_block, KB * col_unit);
#ifndef SKIP_COMPUTE
            // KB steps: in0 tiles (row i, step k) at in0_first + i * KB + k, in1 tile (step k) at k; into DEST 0.
            ckernel::matmul_block_k<true>(
                cb_act_band, cb_weight_block, in0_first, 0, 0, false, col_unit, rows, KB, KB, col_unit);
#endif
            cb_pop_front(cb_act_band, kblock_tiles);
            cb_pop_front(cb_weight_block, KB * col_unit);
        }
        tile_regs_commit();
        cb_reserve_back(cb_partial_out, n_out);
        tile_regs_wait();
        pack_block(0, cb_partial_out, n_out);  // fp32 DEST -> bf16
        tile_regs_release();
        cb_push_back(cb_partial_out, n_out);
    }
}

#else  // MRS_PORT

namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_own_strip = get_compile_time_arg_val(0);
    constexpr uint32_t cb_landed_strip = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sum_strip = get_compile_time_arg_val(2);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(3);
    const uint32_t num_strips = get_arg_val<uint32_t>(0);  // ports: relay strips; final cores: own-block strips
#if !defined(MRS_FINAL)
    const uint32_t num_pass = get_arg_val<uint32_t>(1);  // ports: chain-start strips (step 0)
#endif

    compute_kernel_hw_startup(cb_own_strip, cb_landed_strip, cb_sum_strip);
    DataflowBuffer own(cb_own_strip), landed(cb_landed_strip), sum(cb_sum_strip);
#if defined(MRS_FINAL)
    constexpr auto own_s = ckl::input(
        cb_own_strip, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    constexpr auto landed_s = ckl::input(
        cb_landed_strip, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    constexpr auto sum_s = ckl::output(cb_sum_strip, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize);
    for (uint32_t s = 0; s < num_strips; ++s) {
        MaybeDeviceZoneScope("PORT-ADD");
        ckl::add<own_s, landed_s, sum_s>(
            ckl::IterationShape::tiles(strip_tiles).block_size(compute_kernel_lib::DEST_AUTO_LIMIT), own, landed, sum);
    }
#else
    constexpr auto own_in =
        ckl::input(cb_own_strip, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
    constexpr auto landed_in =
        ckl::input(cb_landed_strip, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
    constexpr auto sum_out = ckl::output(cb_sum_strip, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd);
    for (uint32_t s = 0; s < num_pass; ++s) {
        MaybeDeviceZoneScope("PORT-COPY");
        ckl::copy<own_in, sum_out>(
            ckl::IterationShape::tiles(strip_tiles).block_size(compute_kernel_lib::DEST_AUTO_LIMIT), own, sum);
    }
    for (uint32_t s = 0; s < num_strips; ++s) {
        {
            // Unpack-thread wait for both inputs, hoisted out of the helper so the add zone below is payload only.
            MaybeDeviceZoneScope("PORT-ADD-WAIT");
            cb_wait_front(cb_own_strip, strip_tiles);
            cb_wait_front(cb_landed_strip, strip_tiles);
        }
        MaybeDeviceZoneScope("PORT-ADD");
        // DEST_AUTO_LIMIT tiles per DEST window (4 in fp32 half-sync): one acquire / commit / pack batch per 4 tiles.
        ckl::add<own_in, landed_in, sum_out>(
            ckl::IterationShape::tiles(strip_tiles).block_size(compute_kernel_lib::DEST_AUTO_LIMIT), own, landed, sum);
    }
#endif
}

#endif  // MRS_PORT
