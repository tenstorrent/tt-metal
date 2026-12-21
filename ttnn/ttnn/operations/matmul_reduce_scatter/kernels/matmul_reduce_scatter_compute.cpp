// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul core compute.
//
// Per col-pair item (rh x cw = 2 x 2 output tiles, full K): the K-rounds accumulate A x W in DEST; for a relay /
// own-block item the bf16 partial sum that landed from the upstream chip is then added into DEST (fp32) as one more
// K-step of the same matmul (DEST SEEDING below); the fp32 result is packed to bf16 into cb_partial_out. So every
// cross-chip addition is an fp32 accumulation in DEST, and the chain-start items simply have no arrival term.
//
// DEST SEEDING (Perf 2, perf_experiments/dest_seed): the arrival (bf16, 2x2 tiles) enters DEST as one extra K-step of
// the item's own row-MOP matmul, AFTER the K loop: DEST(r, c) += I x arrival(r, c), with I a bf8b 32x32 identity tile
// (cb_ident, filled once by the writer; in0 -> srcB, same format as A, so srcB is not reconfigured) and the arrival as
// in1 (-> srcA, the operand HiFi2 consumes in full: both fidelity phases take srcA's two mantissa halves against
// srcB's high half, and I's 1.0 / 0 are exact there). Only srcA's format changes (bf8b W <-> bf16 arrival; the
// skip_int8 reconfig: never an int boundary), so the row MOP, replay buffer and address mods stay programmed: no
// copy_init / matmul_block_init per relay item (was 0.35 us of idle FPU per item). After the K loop, an item waits for
// its arrival only at its end, so a late arrival no longer stalls the item's start. DEST = sum + arrival: bit-identical
// to the old copy-first order on the SUPPORTED cell (bf8b x bf8b partial sums are exact in fp32 at this scale);
// deterministic in general. Measured: compute alone 130.42 -> 129.81 us, the per-arrival overhead 0.274 -> 0.18 us
// (0.095 us of it the term's own 4 tile-matmuls). The K-split's final piece adds its arrival the same way (after its
// K-piece) instead of ELWADD against a zero tile.
// LoFi: one fidelity phase takes only srcA's high mantissa bits, so the term would truncate the bf16 arrival
// (measured rel RMS 0.048 -> 0.068-0.075): under MATH_FIDELITY == LoFi the arrival is added with ELWADD acc_to_dest
// against cb_zero + a matmul re-init instead (exact; the writer then fills cb_zero). HiFi2/3/4 bit-identical.
//
// HELPER LIMITATION (why the matmul is raw LLK, not compute_kernel_lib::matmul_block):
//   * the helper fronts in0 per K-block and pops it (ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl:265 waits
//     in0_block_num_tiles per K-block, :540 pops them), and refuses to leave in0 unpopped while in1 streams
//     (matmul_block_helpers.inl:117-118: static_assert(in0_policy != InputPolicy::NoWaitNoPop)). Here A must stay
//     resident in cb_a_resident for all of this core's ~11 col-pairs while W streams per K-round;
//   * the helper has no way to start an output block from a tile loaded into DEST (the arrival), it zeroes or
//     reloads from its own interm buffer.
//   The raw path is the helper's own inner call (matmul_block_k, tt_metal/hw/inc/api/compute/matmul.h:339) with A's
//   K-round blocks indexed in place.
//
// perf_experiments/startup_feed: W and A arrive in chunks of kc K-rows (see the reader / writer heads). Each K-round
// runs as nsub = kb / kc matmul_block_k calls of kc steps, each waiting only for its own W chunk (and, in the first
// item, its own A chunk), so the matmul starts on the first chunk of a round. A is stored chunk-major
// ([chunk][row][k in chunk]): in0 row stride kt_dim = kc. The K order of the accumulation is unchanged (k = 0 .. Kt-1
// into the same DEST), so the result is bit-identical to the round-at-a-time loop.
//
// MATH MOP (perf_experiments/matmul_inner): each chunk of the 2x2 item runs as rh single-row calls,
// matmul_block_k<row_mop=true> with rt_dim 1 (row r of A x the chunk's W into DEST r*cw .. r*cw+cw-1). Blackhole's
// row MOP issues a reuse row's cw tile-matmuls x fidelity phases as one MOP of back-to-back MVMULs (the per-tile
// MOP's SrcA/SrcB clears and DEST steps are folded into the MVMULs' address mods), and with a single reuse row the
// DEST offset is written once per call instead of per tile per K step. The per-tile MOP spent ~2 non-MVMUL math
// instructions per tile-matmul. Same MVMULs, same order into each DEST tile: bit-identical (llk_math_matmul.h
// _llk_math_matmul_init_ ROW_MOP). Measured: compute alone 147.06 -> 136.91 us, whole op 159.4 -> 155.8 us.
//
// Balanced split (perf_experiments/balance_split; work units from the runtime args, balance_schedule in the program
// descriptor): a leftover col-pair is K-split into pieces over several columns, chained through an fp32 partial:
//   * piece with UNIT_CHAIN_IN: DEST starts from the fp32 partial in cb_chain_in, copied with UnpackToDestFp32
//     (the unpacker writes DEST in fp32: exact). Without it (the chain's first piece) DEST starts at zero.
//   * UNIT_FINAL (the col-pair's last piece, on its own column, where the whole item used to run): the K-piece
//     accumulates on the chain partial, then the arrival term is added (as for a whole item), pack bf16 as before.
//   * UNIT_CHAIN_OUT: pack fp32 (exact) into cb_chain_out for the next piece core.
// So the only bf16 rounding stays the item's final pack; the cross-core partials are fp32 end to end.
// HELPER BYPASS (piece path, arrival term): no compute_kernel_lib helper seeds DEST from an fp32 partial and continues
// a matmul over a K-piece, or adds a tile into a DEST that already holds a partial (as an extra matmul term from a
// second operand pair, or an ELWADD); these use the compute API's own calls (copy_tile with the CB tagged
// UnpackToDestFp32, matmul_block_k against the identity tile, add_init(acc_to_dest=true) + add_tiles at LoFi).


#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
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
    constexpr uint32_t kc = get_compile_time_arg_val(11);  // K tiles per feed chunk (divides kb and kr)
    constexpr uint32_t cb_chain_in = get_compile_time_arg_val(12);
    constexpr uint32_t cb_chain_out = get_compile_time_arg_val(13);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(14);
    constexpr uint32_t kq = get_compile_time_arg_val(15);  // K tiles per piece of a K-split col-pair
    constexpr uint32_t kr = get_compile_time_arg_val(16);  // K tiles per piece round
    constexpr uint32_t cb_ident = get_compile_time_arg_val(17);  // bf8b identity tile: in0 of the arrival term
    constexpr uint32_t item_tiles = rh * cw;
    constexpr uint32_t nsub = kb / kc;
    constexpr uint32_t a_chunk_tiles = rh * kc;  // A layout in cb_a_resident: [chunk][row][k in chunk]
    constexpr uint32_t w_chunk_tiles = kc * cw;  // W layout in cb_w_block: [k in round][col], chunk j = rows j*kc ..
    constexpr uint32_t w_round_tiles = kb * cw;
    constexpr uint32_t UNIT_CHAIN_IN = 1u << 24;
    constexpr uint32_t UNIT_CHAIN_OUT = 1u << 25;
    constexpr uint32_t UNIT_FINAL = 1u << 26;
    static_assert(kr % kc == 0 && kq % kr == 0, "a piece round is whole feed chunks; a piece is whole rounds");
    (void)C;
    (void)n_items_total;

    const uint32_t n_units = get_arg_val<uint32_t>(1);
    constexpr uint32_t unit_arg0 = 2;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_resident, cb_w_block, cb_partial_out);
    matmul_block_init</*row_mop=*/true>(cb_a_resident, cb_w_block, /*transpose=*/0, cw, /*rt_dim=*/1, kc);

    bool first = true;
    // One W round: nfc feed chunks of K tiles k0 .. k0 + nfc*kc (one cb_w_block slot; a piece round leaves the rest
    // of the slot unused), each waited for on its own, each as rh row-MOP calls.
    auto w_round = [&](uint32_t k0, uint32_t nfc) {
        for (uint32_t j = 0; j < nfc; ++j) {
            const uint32_t chunk = k0 / kc + j;  // A chunk (chunk-major cb_a_resident)
            if (first) {
                MaybeDeviceZoneScope("a_wait");
                cb_wait_front(cb_a_resident, (chunk + 1) * a_chunk_tiles);  // A lands chunk by chunk, once
            }
            if (j == 0) {
                MaybeDeviceZoneScope("w_wait");
                cb_wait_front(cb_w_block, w_chunk_tiles);
            } else {
                cb_wait_front(cb_w_block, (j + 1) * w_chunk_tiles);
            }
#ifndef MRS_ABL_MM
            for (uint32_t r = 0; r < rh; ++r) {
                // output row r: A row r of this chunk ([chunk][row][k]) x W chunk j -> DEST r*cw ..
                matmul_block_k</*row_mop=*/true>(
                    cb_a_resident,
                    cb_w_block,
                    /*in0_tile_index=*/chunk * a_chunk_tiles + r * kc,
                    /*in1_tile_index=*/j * w_chunk_tiles,
                    /*idst=*/r * cw,
                    /*transpose=*/0,
                    cw,
                    /*rt_dim=*/1,
                    /*kt_dim=*/kc,
                    /*k_steps=*/kc,
                    /*in1_k_stride=*/cw);
            }
#endif
        }
        // Pop only what has been waited for: a piece round's padding is pushed by the reader with (or after) its
        // last data chunk, so a pop of the whole slot ahead of that push would leave tiles_acked > tiles_received
        // and the next cb_wait_front would pass on the wrapped 16-bit difference (Perf 2: the race that corrupted
        // the first chunk of the item after a K-split piece on the piece round's sender).
        if (nfc < nsub) {
            cb_wait_front(cb_w_block, w_round_tiles);
        }
        cb_pop_front(cb_w_block, w_round_tiles);
    };

    // DEST(r*cw + c) += I x arrival(r, c) for the item's rh x cw tiles: one K-step of the programmed row MOP per output
    // row, the arrival as in1 (srcA, bf16) and the identity as in0 (srcB, bf8b like A). See DEST SEEDING above.
    bool ident_ready = false;
    auto arrival_term = [&]() {
        if constexpr (MATH_FIDELITY == ckernel::MathFidelity::LoFi) {
            // LoFi multiplies only srcA's high mantissa bits: the term would truncate the bf16 arrival. Exact fp32 add
            // instead: ELWADD acc_to_dest against a zero tile (DEST += arrival + 0), then re-init the row-MOP matmul.
            cb_wait_front(cb_zero, 1);
            cb_wait_front(cb_arrival, item_tiles);
            reconfig_data_format(cb_w_block, cb_arrival, cb_a_resident, cb_zero);
            add_init(cb_arrival, cb_zero, /*acc_to_dest=*/true);
            for (uint32_t j = 0; j < item_tiles; ++j) {
                add_tiles(cb_arrival, cb_zero, j, 0, j);
            }
            cb_pop_front(cb_arrival, item_tiles);
            reconfig_data_format(cb_arrival, cb_w_block, cb_zero, cb_a_resident);
            matmul_block_init</*row_mop=*/true>(cb_a_resident, cb_w_block, /*transpose=*/0, cw, /*rt_dim=*/1, kc);
            return;
        }
        if (!ident_ready) {
            cb_wait_front(cb_ident, 1);  // filled once by the writer, never popped
            ident_ready = true;
        }
        cb_wait_front(cb_arrival, item_tiles);
        reconfig_data_format_srca_skip_int8(cb_w_block, cb_arrival);
        for (uint32_t r = 0; r < rh; ++r) {
            matmul_block_k</*row_mop=*/true>(
                cb_ident, cb_arrival, /*in0_tile_index=*/0, /*in1_tile_index=*/r * cw, /*idst=*/r * cw,
                /*transpose=*/0, cw, /*rt_dim=*/1, /*kt_dim=*/1, /*k_steps=*/1, /*in1_k_stride=*/cw);
        }
        cb_pop_front(cb_arrival, item_tiles);
        reconfig_data_format_srca_skip_int8(cb_arrival, cb_w_block);
    };

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t unit = get_arg_val<uint32_t>(unit_arg0 + u);
        const uint32_t i = unit & 0xFFFF;
        const uint32_t piece = (unit >> 16) & 0xFF;
        const bool whole = piece == 0xFF;
        tile_regs_acquire();
        if (whole) {
            {
                MaybeDeviceZoneScope("matmul");
                for (uint32_t b = 0; b < num_kb; ++b) {
                    w_round(b * kb, nsub);
                }
            }
            if (i >= Q) {
                // relay / own block: DEST += the partial sum that arrived from upstream
                MaybeDeviceZoneScope("arrival_term");
                arrival_term();
            }
        } else {
            MaybeDeviceZoneScope("piece");
            if (unit & UNIT_CHAIN_IN) {
                {
                    // the previous piece's fp32 partial, unpacked straight into DEST (exact)
                    MaybeDeviceZoneScope("chain_wait");
                    cb_wait_front(cb_chain_in, item_tiles);
                    reconfig_data_format_srca(cb_w_block, cb_chain_in);
                    copy_init(cb_chain_in);
                    for (uint32_t j = 0; j < item_tiles; ++j) {
                        copy_tile(cb_chain_in, j, j);
                    }
                    cb_pop_front(cb_chain_in, item_tiles);
                    reconfig_data_format_srca(cb_chain_in, cb_w_block);
                }
                matmul_block_init</*row_mop=*/true>(cb_a_resident, cb_w_block, /*transpose=*/0, cw, /*rt_dim=*/1, kc);
            }
            for (uint32_t b = 0; b < kq / kr; ++b) {
                w_round(piece * kq + b * kr, kr / kc);
            }
            if (unit & UNIT_FINAL) {
                // DEST = chain partial + K-piece + the arrival
                MaybeDeviceZoneScope("final_arrival_term");
                arrival_term();
            }
        }
        first = false;
        tile_regs_commit();
        {
            MaybeDeviceZoneScope("pack");
            if (unit & UNIT_CHAIN_OUT) {
                // the fp32 partial for the next piece core (exact: DEST is fp32)
                pack_reconfig_data_format(cb_partial_out, cb_chain_out);
                cb_reserve_back(cb_chain_out, item_tiles);
                tile_regs_wait();
                for (uint32_t j = 0; j < item_tiles; ++j) {
                    pack_tile(j, cb_chain_out);
                }
                tile_regs_release();
                cb_push_back(cb_chain_out, item_tiles);
                pack_reconfig_data_format(cb_chain_out, cb_partial_out);
            } else {
                cb_reserve_back(cb_partial_out, item_tiles);
                tile_regs_wait();
                for (uint32_t j = 0; j < item_tiles; ++j) {
                    pack_tile(j, cb_partial_out);
                }
                tile_regs_release();
                cb_push_back(cb_partial_out, item_tiles);
            }
        }
    }
}
