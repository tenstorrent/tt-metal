// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul core compute.
//
// Per col-pair item (rh x cw = 2 x 2 output tiles, full K): for a relay / own-block item, the bf16 partial sum that
// landed from the upstream chip is first copied into DEST (fp32, exact), then the K-rounds accumulate A x W on top
// of it in DEST; the fp32 result is packed to bf16 into cb_partial_out. So every cross-chip addition is an fp32
// accumulation in DEST, and the chain-start items simply start from a zeroed DEST.
//
// HELPER LIMITATION (why the matmul is raw LLK, not compute_kernel_lib::matmul_block):
//   * the helper fronts in0 per K-block and pops it (ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl:265 waits
//     in0_block_num_tiles per K-block, :540 pops them), and refuses to leave in0 unpopped while in1 streams
//     (matmul_block_helpers.inl:117-118: static_assert(in0_policy != InputPolicy::NoWaitNoPop)). Here A must stay
//     resident in cb_a_resident for all of this core's col-pairs while W streams per K-round;
//   * the helper has no way to start an output block from a tile loaded into DEST (the arrival), it zeroes or
//     reloads from its own interm buffer;
//   * the helper has no row_mop option (Blackhole one-MOP-per-row matmul): measured compute alone 121.1 us with the
//     per-tile MOP vs 112.8 us with the row MOP (perf round 1, glm53_o_proj), see INNER LOOP below.
//   The raw path is the helper's own inner call (matmul_block_k, tt_metal/hw/inc/api/compute/matmul.h:339) with A's
//   chunks indexed in place.
//
// INNER LOOP (perf round 1): A lands in chunks of kc K tiles (layout [chunk][row][k in chunk], writer.cpp), so a
// K-round runs as kb / kc matmul_block_k calls of kc K steps. W lands chunk by chunk in every round (perf round 2,
// reader.cpp), so every call waits only for its own W chunk (and, during the first item, its A chunk): measured
// ~1.1 us faster than waiting for whole rounds after the first item. Every call uses the Blackhole row MOP (matmul_block_init /
// matmul_block_k<row_mop = true>, tt-llk llk_math_matmul.h): one MOP per reuse row instead of a per-tile MOP plus a
// DEST-offset write per tile, which measured ~33.5 cycles per tile-matmul against HiFi2's 32 (compute alone
// 121.1 -> 112.8 us at kc = kb; whole op with the start-up chunks: 141.7 -> 136.3 us, fastest chip). Every output
// tile still accumulates k = 0 .. Kt-1 in order into fp32 DEST: the result is bit-identical to the per-tile MOP.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"

// Stage zones: compiled in only for a per-stage breakdown (host define MRS_STAGE_ZONES, env TT_MRS_STAGE_ZONES=1).
// Always on, the per-round zones overflow the device profiler's buffer under eval/ccl_perf.py's 600-call protocol.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

void kernel_main() {
    constexpr uint32_t cb_a_resident = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_block = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(2);
    constexpr uint32_t cb_partial_out = get_compile_time_arg_val(3);
    constexpr uint32_t kb = get_compile_time_arg_val(4);
    constexpr uint32_t num_kb = get_compile_time_arg_val(5);
    constexpr uint32_t rh = get_compile_time_arg_val(6);
    constexpr uint32_t cw = get_compile_time_arg_val(7);
    constexpr uint32_t C = get_compile_time_arg_val(8);
    constexpr uint32_t Q = get_compile_time_arg_val(9);
    constexpr uint32_t n_items_total = get_compile_time_arg_val(10);
    constexpr uint32_t kc = get_compile_time_arg_val(11);  // K tiles per chunk (divides kb)
    constexpr uint32_t item_tiles = rh * cw;
    constexpr uint32_t a_chunk_tiles = rh * kc;  // A layout in cb_a_resident: [chunk][row][k in chunk]
    constexpr uint32_t w_chunk_tiles = kc * cw;  // W layout in cb_w_block: [k in round][col], chunk c at c * kc * cw
    constexpr uint32_t w_round_tiles = kb * cw;
    constexpr uint32_t chunks_per_round = kb / kc;
    static_assert(kb % kc == 0, "chunks must tile the K-round");

    const uint32_t g = get_arg_val<uint32_t>(0);
#ifdef ARCH_BLACKHOLE
    constexpr bool row_mop = true;
#else
    constexpr bool row_mop = false;  // the row MOP is Blackhole's; elsewhere the same calls run the per-tile MOP
#endif

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_resident, cb_w_block, cb_partial_out);
    matmul_block_init<row_mop>(cb_a_resident, cb_w_block, /*transpose=*/0, cw, /*rt_dim=*/rh, kc);

    bool first = true;
    for (uint32_t i = g; i < n_items_total; i += C) {
        tile_regs_acquire();
        if (i >= Q) {
            // relay / own block: start DEST from the partial sum that arrived from upstream
            {
                MaybeDeviceZoneScope("arrival_wait");
                cb_wait_front(cb_arrival, item_tiles);
            }
            MaybeDeviceZoneScope("arrival_copy");
            reconfig_data_format_srca(cb_w_block, cb_arrival);
            copy_init(cb_arrival);
            for (uint32_t j = 0; j < item_tiles; ++j) {
#ifndef MRS_ABL_COPY
                copy_tile(cb_arrival, j, j);
#endif
            }
            cb_pop_front(cb_arrival, item_tiles);
            reconfig_data_format_srca(cb_arrival, cb_w_block);
            matmul_block_init<row_mop>(cb_a_resident, cb_w_block, /*transpose=*/0, cw, /*rt_dim=*/rh, kc);
        }
        for (uint32_t b = 0; b < num_kb; ++b) {
            // W lands chunk by chunk in every round (the reader multicasts each chunk as its reads land); A only
            // during the first item (start-up), resident after that.
            {
                MaybeDeviceZoneScope("w_wait");
                if (first) {
                    cb_wait_front(cb_a_resident, (b * chunks_per_round + 1) * a_chunk_tiles);
                }
                cb_wait_front(cb_w_block, w_chunk_tiles);
            }
            MaybeDeviceZoneScope("matmul");
            for (uint32_t c = 0; c < chunks_per_round; ++c) {
                const uint32_t j = b * chunks_per_round + c;
                if (c > 0) {
                    MaybeDeviceZoneScope("chunk_wait");
                    if (first) {
                        cb_wait_front(cb_a_resident, (j + 1) * a_chunk_tiles);
                    }
                    cb_wait_front(cb_w_block, (c + 1) * w_chunk_tiles);
                }
#ifndef MRS_ABL_MM
                matmul_block_k<row_mop>(
                    cb_a_resident,
                    cb_w_block,
                    /*in0_tile_index=*/j * a_chunk_tiles,
                    /*in1_tile_index=*/c * w_chunk_tiles,
                    /*idst=*/0,
                    /*transpose=*/0,
                    cw,
                    rh,
                    /*kt_dim=*/kc,
                    /*k_steps=*/kc,
                    /*in1_k_stride=*/cw);
#endif
            }
            cb_pop_front(cb_w_block, w_round_tiles);
        }
        first = false;
        tile_regs_commit();
        {
            MaybeDeviceZoneScope("pack_reserve");
            cb_reserve_back(cb_partial_out, item_tiles);
        }
        {
            MaybeDeviceZoneScope("pack");
            tile_regs_wait();
            for (uint32_t j = 0; j < item_tiles; ++j) {
                pack_tile(j, cb_partial_out);
            }
            tile_regs_release();
            cb_push_back(cb_partial_out, item_tiles);
        }
    }
}
