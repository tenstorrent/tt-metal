// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute (TRISCs). Two roles, selected by the MRS_PORT define.
//
// Matmul core: matmul_unit per round — compute_kernel_lib::matmul_block over the resident band of A (m_band x Kt)
// and the round's W column (Kt x COL_UNIT, K blocks of KB), fp32 DEST (HiFi2 by default), one bf16 pack of the
// m_band x COL_UNIT output into cb_partial_out. With KB < Kt the K blocks accumulate in L1 (packer L1 acc, fp32
// cb_mm_interm); with KB = Kt the whole K stays in DEST.
// add_own_unit (own block, step G-1): own unit + its landed partial sum (compute_kernel_lib::add, fp32 DEST, bf16
// pack) — inline after the next matmul round when the reader found the strip landed (cb_cmd = 1), else after the
// rounds.
//
// Port / final core: add_strip per (step >= 1, half column) — compute_kernel_lib::add of own partial + landed partial sum,
// accumulated in fp32 DEST (fp32_dest_acc_en) and packed bf16: every cross-device addition is fp32.
// L1 landing (Perf 2): cb_landed_strip and cb_sum_strip are two views of the same landing slots (strip k of each is
// slot k): the sum is packed in place over the landed strip. Safe: each DEST window's tiles are unpacked before the
// packer writes them, and later windows read later tiles.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
#ifndef MRS_PORT
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#endif
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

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
    constexpr uint32_t cb_mm_interm = get_compile_time_arg_val(3);
    constexpr uint32_t m_band = get_compile_time_arg_val(4);
    constexpr uint32_t col_unit = get_compile_time_arg_val(5);
    constexpr uint32_t KB = get_compile_time_arg_val(6);
    constexpr uint32_t Kt = get_compile_time_arg_val(7);
    constexpr uint32_t cb_own_unit = get_compile_time_arg_val(8);
    constexpr uint32_t cb_landed_unit = get_compile_time_arg_val(9);
    constexpr uint32_t cb_sum_unit = get_compile_time_arg_val(10);
    constexpr uint32_t cb_cmd = get_compile_time_arg_val(11);
    constexpr uint32_t num_kblocks = Kt / KB;
    const uint32_t rounds = get_arg_val<uint32_t>(0);
    const uint32_t n_own = get_arg_val<uint32_t>(1);  // own-block units (my last n_own rounds)

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_band, cb_weight_block, cb_partial_out);
    CircularBuffer band(cb_act_band), weight(cb_weight_block), out(cb_partial_out);
    // The rounds before the own block (and the first own round) are batch slices of one helper call: the matmul init
    // and data-format reconfig run once for them. Each later own round is its own call, so the previous own unit's add
    // can run between rounds (one matmul re-init + one add init per own round). The band is re-pushed per round by the
    // reader and each round's output is pushed as its own slice.
    namespace ckl = compute_kernel_lib;
    DataflowBuffer own(cb_own_unit), landed(cb_landed_unit), sum(cb_sum_unit);
    // `n` rounds of the matmul (batch slices of one helper call: one init per call)
    auto mm_rounds = [&](uint32_t n) {
        const auto shape = compute_kernel_lib::MatmulBlockShape::of(1, 1, m_band, col_unit, KB, num_kblocks, n);
#if defined(MRS_ABL_MM)  // ablation stub (MRS_ABLATE, measurement only): CB protocol only
        (void)shape;
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t b = 0; b < num_kblocks; ++b) {
                cb_wait_front(cb_act_band, m_band * KB);
                cb_wait_front(cb_weight_block, KB * col_unit);
                cb_pop_front(cb_act_band, m_band * KB);
                cb_pop_front(cb_weight_block, KB * col_unit);
            }
            cb_reserve_back(cb_partial_out, m_band * col_unit);
            cb_push_back(cb_partial_out, m_band * col_unit);
        }
#else
        if constexpr (num_kblocks == 1) {
            // Whole K in DEST: no spill; out doubles as the (unused) interm placeholder.
            compute_kernel_lib::matmul_block<>(band, weight, out, out, shape);
        } else {
            CircularBuffer interm(cb_mm_interm);
            compute_kernel_lib::matmul_block<false, true>(band, weight, out, interm, shape);
        }
#endif
    };
    // own + landed partial sum of `n` own units (fp32 DEST, packed bf16: the add the final cores did per strip, own
    // in srcA, landed in srcB). The chain re-inits unpack / math for the eltwise add and reconfigures the formats;
    // the next matmul_block call re-inits and reconfigures for the matmul.
    auto add_units = [&](uint32_t n) {
        MaybeDeviceZoneScope("MM-OWN-ADD");
        ckl::add<ckl::input(cb_own_unit), ckl::input(cb_landed_unit), ckl::output(cb_sum_unit)>(
            ckl::IterationShape::tiles(n * m_band * col_unit), own, landed, sum);
    };
    // the reader's decision for the next own unit: 1 = landed, add it now; 0 = deferred to after the rounds
    auto take_cmd = [&]() {
        cb_wait_front(cb_cmd, 1);
        const uint32_t v = read_tile_value(cb_cmd, 0, 0);
        cb_pop_front(cb_cmd, 1);
        return v;
    };
    // Rounds before the own block and the first own round in one call; then per own round: its matmul, then the
    // previous own unit's add if it had landed when it was signalled.
    const uint32_t first = n_own > 0 ? rounds - n_own + 1 : rounds;
    uint32_t added = 0;
    {
        MaybeDeviceZoneScope("MM-ROUNDS");
        mm_rounds(first);
        for (uint32_t r = first; r < rounds; ++r) {
            mm_rounds(1);
            if (take_cmd()) {
                add_units(1);
                ++added;
            }
        }
    }
    if (n_own > 0) {
        if (take_cmd()) {
            add_units(1);
            ++added;
        }
        if (added < n_own) {
            add_units(n_own - added);  // the deferred units, streamed as the reader pushes them
        }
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

    compute_kernel_hw_startup(cb_own_strip, cb_landed_strip, cb_sum_strip);
    DataflowBuffer own(cb_own_strip), landed(cb_landed_strip), sum(cb_sum_strip);
    constexpr auto own_in =
        ckl::input(cb_own_strip, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
    constexpr auto landed_in =
        ckl::input(cb_landed_strip, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
    constexpr auto sum_out = ckl::output(cb_sum_strip, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd);
    for (uint32_t s = 0; s < num_strips; ++s) {
        {
            // inputs landed (TRISC0) / output space free (TRISC2): split from the add so PORT-ADD is the work alone
            MaybeDeviceZoneScope("PORT-ADD-WAIT");
            cb_wait_front(cb_own_strip, strip_tiles);
            cb_wait_front(cb_landed_strip, strip_tiles);
            cb_reserve_back(cb_sum_strip, strip_tiles);
        }
        MaybeDeviceZoneScope("PORT-ADD");
        // DEST_AUTO_LIMIT tiles per DEST window (4 in fp32 half-sync): one acquire / commit / pack batch per 4 tiles.
        // (No ablation stub here: a CB-only stub lets the packer push sums before the inputs land, the writer then
        // finishes and re-arms the arrival counter before the reader has waited on it: a stub-only hang.)
        ckl::add<own_in, landed_in, sum_out>(
            ckl::IterationShape::tiles(strip_tiles).block_size(compute_kernel_lib::DEST_AUTO_LIMIT), own, landed, sum);
    }
}

#endif  // MRS_PORT
