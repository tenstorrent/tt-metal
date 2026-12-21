// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute (TRISCs). Two roles, selected by the MRS_PORT define.
//
// Matmul core: matmul_unit per round — compute_kernel_lib::matmul_block over the resident band of A (m_band x Kt)
// and the round's W column (Kt x COL_UNIT, K blocks of KB), fp32 DEST (HiFi2 by default), one bf16 pack of the
// m_band x COL_UNIT output into cb_partial_out. All rounds are batch slices of one helper call (one init). With
// KB < Kt the K blocks accumulate in L1 (packer L1 acc, fp32 cb_mm_interm); with KB = Kt the whole K stays in DEST.
//
// Port / final core: add_strip per (step >= 1, half column) — compute_kernel_lib::add of own partial + landed partial sum,
// accumulated in fp32 DEST (fp32_dest_acc_en) and packed bf16: every cross-device addition is fp32.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/debug/kernel_profiler.hpp"
// Ablation (perf breakdown only): ABL_NO_MM stubs the matmul LLK call (sync kept). There is no add ablation: the
// eltwise skip-compute knob lets the pack thread push sums before unpack waited on the inputs, the port writer then
// finishes and its rearm zeroes the progress flags under the waiting reader (hang, measured).
#if defined(ABL_NO_MM) && !defined(MRS_PORT)
#define SKIP_COMPUTE
#endif
#ifndef MRS_PORT
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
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
    constexpr uint32_t cb_mm_interm = get_compile_time_arg_val(3);
    constexpr uint32_t m_band = get_compile_time_arg_val(4);
    constexpr uint32_t col_unit = get_compile_time_arg_val(5);
    constexpr uint32_t KB = get_compile_time_arg_val(6);
    constexpr uint32_t Kt = get_compile_time_arg_val(7);
    constexpr uint32_t num_kblocks = Kt / KB;
    const uint32_t rounds = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_band, cb_weight_block, cb_partial_out);
    CircularBuffer band(cb_act_band), weight(cb_weight_block), out(cb_partial_out);
    // Every round is one batch slice of one helper call: the matmul init and data-format reconfig run once, not per
    // round. The band is re-pushed per round by the reader and each round's output is pushed as its own slice.
    MaybeDeviceZoneScope("MM-ALL-ROUNDS");
    const auto shape = compute_kernel_lib::MatmulBlockShape::of(1, 1, m_band, col_unit, KB, num_kblocks, rounds);
    if constexpr (num_kblocks == 1) {
        // Whole K in DEST: no spill; out doubles as the (unused) interm placeholder.
        compute_kernel_lib::matmul_block<>(band, weight, out, out, shape);
    } else {
        CircularBuffer interm(cb_mm_interm);
        compute_kernel_lib::matmul_block<false, true>(band, weight, out, interm, shape);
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
#ifdef MRS_FINAL
    // Final cores (the op's tail): wait, pop, reserve and push per DEST window, so the add starts on the first landed
    // packet and the store follows the add window by window.
    constexpr auto own_in = ckl::input(
        cb_own_strip, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    constexpr auto landed_in = ckl::input(
        cb_landed_strip, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block);
    constexpr auto sum_out = ckl::output(cb_sum_strip, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize);
#else
    constexpr auto own_in =
        ckl::input(cb_own_strip, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
    constexpr auto landed_in =
        ckl::input(cb_landed_strip, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
    constexpr auto sum_out = ckl::output(cb_sum_strip, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd);
#endif
    for (uint32_t s = 0; s < num_strips; ++s) {
        MaybeDeviceZoneScope("PORT-ADD");
        // DEST_AUTO_LIMIT tiles per DEST window (4 in fp32 half-sync): one acquire / commit / pack batch per 4 tiles.
        ckl::add<own_in, landed_in, sum_out>(
            ckl::IterationShape::tiles(strip_tiles).block_size(compute_kernel_lib::DEST_AUTO_LIMIT), own, landed, sum);
    }
}

#endif  // MRS_PORT
