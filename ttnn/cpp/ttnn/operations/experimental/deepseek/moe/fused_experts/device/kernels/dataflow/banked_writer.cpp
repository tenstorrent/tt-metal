// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "../persistent.h"

// Banked expert path (FE_BANKED), writer; see banked_reader.cpp for the layout.
//
// Bank core b: each expert's 8 gate/up K-partial tiles (cb_part, pair i = [gate_i | up_i]) go to the expert slot's
// helper i, set e % kFeHelperSets, at bank slot b of wave e / kFeHelperSets in its cb_hin (+1 on its wave's word each);
// the helpers' activation tiles land straight in this core's cb_act (counted on sem_act), which it then publishes to
// the compute; the compute's 16 output tiles (D columns [16b, 16b + 16)) go to their place in the link sender's staging
// (link b / banks_per_link, (rows x 32) tiles in column order, in the iteration's half) and bump the sender's ready
// count, as the fold's do. Helper (set, I-tile i): each of its expert slots' activation tile (cb_hout) to every bank
// core's cb_act at tile 4e + i. With several cores a bank, core h has slice h of the pairs and of the output columns.
//
// Compile-time args: 0 cb_part, 1 cb_act, 2 sem_act, 3 cb_out (bank: output; helper: activation), 4 cb_hin,
// 5 batch (token rows), 6 sem_ar_ready, 7 num_routed (the most hits), 8 half_bytes (a staging half), 9 num_banks, 10
// banks_per_link, 11 part tile bytes (fp32), 12 out tile bytes (bf16). Runtime args: role (0 idle, 1 bank, 2 helper),
// then
//   bank:   b + num_banks * h (its slice h of the bank's columns: kFeBankSplit), staging address, then per link its
//   sender's NoC x and y, then the 4 kFeHelperSets helpers' NoC
//           (x << 16 | y), set-major (set s, I-tile i at 4s + i);
//   helper: set * 4 + i, then the bank cores' NoC (x << 16 | y), bank order.

namespace {
constexpr uint32_t cb_part = get_compile_time_arg_val(0);
constexpr uint32_t cb_act = get_compile_time_arg_val(1);
constexpr uint32_t sem_act = get_compile_time_arg_val(2);
constexpr uint32_t cb_out = get_compile_time_arg_val(3);
constexpr uint32_t cb_hin = get_compile_time_arg_val(4);
constexpr uint32_t batch = get_compile_time_arg_val(5);
constexpr uint32_t sem_ar_ready = get_compile_time_arg_val(6);
constexpr uint32_t num_routed = get_compile_time_arg_val(7);
constexpr uint32_t half_bytes = get_compile_time_arg_val(8);
constexpr uint32_t num_banks = get_compile_time_arg_val(9);
constexpr uint32_t banks_per_link = get_compile_time_arg_val(10);
constexpr uint32_t part_tile_bytes = get_compile_time_arg_val(11);
constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(12);
constexpr uint32_t kITiles = 4;
constexpr uint32_t kPairs = kITiles / kFeBankSplit;  // a bank core's [gate_i | up_i] pairs, from i = h * kPairs
constexpr uint32_t kGuCols = 2 * kPairs;
constexpr uint32_t kOutCols = 16 / kFeBankSplit;
constexpr uint32_t kBankCores = num_banks * kFeBankSplit;
constexpr uint32_t kNumLinks = num_banks / banks_per_link;
}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t arg1 = get_arg_val<uint32_t>(1);
    const uint32_t noc = noc_index;
    uint32_t act_target = 0;  // activation tiles landed so far, over the iterations (the hits vary)

    for (uint32_t iter = 0; fe_wait_go(iter); ++iter) {
        fe_rewind_cbs();
        if (role == 1u) {
            const uint32_t b = arg1 % num_banks;
            const uint32_t h = arg1 / num_banks;
            const uint32_t staging = get_arg_val<uint32_t>(2);
            constexpr uint32_t kHelperArg = 3u + 2u * kNumLinks;
            // The helpers write from cb_act's start (the CB is empty and rewound at the top of an iteration).
            // cb_hin sits at the same address on every core; this core's never moves.
            const uint32_t hin_base = get_write_ptr(cb_hin);
            uint32_t hits = num_routed;
            for (uint32_t e = 0; e <= hits; ++e) {
                if (e == 1u) {
                    hits = fe_banked_hits<batch>(iter, num_routed);
                }
                const uint32_t wave = e / kFeHelperSets;
                const uint32_t helper_arg = kHelperArg + kITiles * (e % kFeHelperSets) + h * kPairs;
                const uint32_t dst = hin_base + 2u * (wave * num_banks + b) * part_tile_bytes;
                DeviceZoneScopedN("FE_B_PART_SEND");
                cb_wait_front(cb_part, kGuCols);
                const uint32_t src = get_read_ptr(cb_part);
                for (uint32_t i = 0; i < kPairs; ++i) {
                    const uint32_t xy = get_arg_val<uint32_t>(helper_arg + i);
                    noc_async_write(
                        src + 2u * i * part_tile_bytes,
                        get_noc_addr(xy >> 16, xy & 0xFFFFu, dst, noc),
                        2u * part_tile_bytes,
                        noc);
                }
                noc_async_write_barrier(noc);
                for (uint32_t i = 0; i < kPairs; ++i) {
                    const uint32_t xy = get_arg_val<uint32_t>(helper_arg + i);
                    noc_semaphore_inc(
                        get_noc_addr(xy >> 16, xy & 0xFFFFu, FE_HDR_ADDR + (kFeHelperWaveWord + wave) * 4u, noc),
                        1,
                        noc);
                }
                cb_pop_front(cb_part, kGuCols);
            }
            const uint32_t act_tiles = (hits + 1u) * kITiles;
            act_target += act_tiles;
            cb_reserve_back(cb_act, act_tiles);
            {
                DeviceZoneScopedN("FE_B_ACT_IN");
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_act)), act_target);
            }
            cb_push_back(cb_act, act_tiles);
            {
                DeviceZoneScopedN("FE_B_OUT");
                cb_wait_front(cb_out, kOutCols);
                const uint32_t link = b / banks_per_link;
                const uint32_t sx = get_arg_val<uint32_t>(3u + 2u * link);
                const uint32_t sy = get_arg_val<uint32_t>(4u + 2u * link);
                const uint32_t col = ((b % banks_per_link) * kFeBankSplit + h) * kOutCols;
                noc_async_write(
                    get_read_ptr(cb_out),
                    get_noc_addr(sx, sy, staging + (iter & 1u) * half_bytes + col * out_tile_bytes, noc),
                    kOutCols * out_tile_bytes,
                    noc);
                noc_async_write_barrier(noc);
                noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(sem_ar_ready), noc), 1, noc);
                noc_async_atomic_barrier(noc);
                cb_pop_front(cb_out, kOutCols);
            }
        } else if (role == 2u) {
            const uint32_t set = arg1 / kITiles;
            const uint32_t i_tile = arg1 % kITiles;
            const uint32_t act_base = get_write_ptr(cb_act);
            for (uint32_t wave = 0; fe_helper_has_slot<batch>(iter, num_routed, set, wave); ++wave) {
                const uint32_t slot = (wave * kFeHelperSets + set) * kITiles + i_tile;
                cb_wait_front(cb_out, 1);
                const uint32_t src = get_read_ptr(cb_out);
                for (uint32_t b = 0; b < kBankCores; ++b) {
                    const uint32_t xy = get_arg_val<uint32_t>(2u + b);
                    noc_async_write(
                        src,
                        get_noc_addr(xy >> 16, xy & 0xFFFFu, act_base + slot * out_tile_bytes, noc),
                        out_tile_bytes,
                        noc);
                }
                noc_async_write_barrier(noc);
                for (uint32_t b = 0; b < kBankCores; ++b) {
                    const uint32_t xy = get_arg_val<uint32_t>(2u + b);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, get_semaphore(sem_act), noc), 1, noc);
                }
                noc_async_atomic_barrier(noc);
                cb_pop_front(cb_out, 1);
            }
        }
        fe_writer_done(iter);
    }
}
