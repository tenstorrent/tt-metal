// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul core reader (NCRISC, NoC0): the W feed.
//
// Grid column g computes the col-pairs i = g, g + C, g + 2C, ... (< n_items_total), each a 2-column stripe of the
// output over the full K. Every col-pair streams its W columns in K-rounds of kb x cw tiles. The column's cores take
// turns as the round's sender (rotating Mcast channel "w"): the sender reads the round's W tiles from DRAM into its
// own cb_w_block slot and multicasts them to the same slot of the other cores of the column.
//
// A round travels in nsub = kb / kc CHUNKS of kc K-rows (chunk j = tiles [j*kc*cw, (j+1)*kc*cw) of the round slot,
// layout [k in round][col] unchanged):
//   * the sender tags each chunk's DRAM reads with its own transaction id (`ahead` chunks in flight), waits for chunk
//     j alone (async_read_barrier_with_trid), pushes it to its own compute and multicasts it while the next chunks are
//     still being read; receivers push each chunk as it lands, and compute waits per chunk. So the matmul starts on
//     the first kc K-rows of a round instead of the whole round. All chunks of a round carry the round's index in the
//     Mcast channel: same sender, one handshake per chunk (Flag protocol, strict send/receive alternation).
//   * look-ahead: the core that sends round k+1 issues that round's first `ahead` chunks while it is still RECEIVING
//     round k (before chunk la_j of round k; before chunk la_j0 while k is round 0, so round 0 has the DRAM to itself
//     at start-up), as soon as the slot of round k+1 is free (cb_pages_reservable_at_back, non-blocking). Without it a
//     round's DRAM read starts only after the previous round's multicast has landed on its sender: the column's
//     rounds were a serial read -> multicast -> read chain (6.4 us a round, the compute's 6.46).
//     (Perf 2, perf_experiments/feed_issue) The look-ahead is SPREAD: one chunk's reads before each receive from chunk
//     la_j on (whatever remains before the round's last chunk), not all of them before receive(la_j). receive() acks
//     the sender first, so reads issued before it delay this core's ack and with it the whole column's multicast of
//     that chunk (~2 us per round for 64 read issues at ~41 cycles each); one chunk (32 reads) per receive halves the
//     stall and spreads it. Measured: whole op fastest chip 139.36 -> 137.02 us; the W round 6.44 -> ~5.9 us.
//     (Splitting receive() into ack + wait around the reads measured a further -0.7 us, but needs a Mcast helper API
//     that does not exist: the helper is shared, outside this op.)
//   * reads: a W column's K-rows sit in ONE DRAM bank, Nt / NUM_DRAM_BANKS bank pages apart (the interleaved
//     TensorAccessor's contiguity rule: page ids NUM_DRAM_BANKS apart are consecutive pages of a bank; Nt is a
//     multiple of NUM_DRAM_BANKS). So a chunk looks up each column's bank address once and steps it, instead of a
//     TensorAccessor bank lookup per page; the issue order (k-major, the column pair alternating between its two
//     banks) is the original one. Fewer NCRISC cycles per read matter on the look-ahead path: the reads are issued
//     between two of the core's own chunk acknowledgements.
//
// Balanced split (perf_experiments/balance_split): the column runs a list of work units (runtime args), each a whole
// col-pair (num_kb rounds of nsub chunks) or one K-piece of a leftover col-pair (kq / kr rounds of kr / kc chunks,
// K rows piece * kq ..). A piece round fills only kr x cw tiles of its round-sized cb_w_block slot (the slot stays
// round-sized so the ring never wraps mid-round): its chunks are read, pushed and multicast as usual and the rest of
// the slot is pushed as padding, which compute pops with the round. The look-ahead reads the next round's (n0, k0,
// chunks) from the unit list.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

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

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_w_block = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);           // K tiles per round
    constexpr uint32_t num_kb = get_compile_time_arg_val(2);       // rounds per col-pair
    constexpr uint32_t Nt = get_compile_time_arg_val(3);           // W width in tiles (row stride of W pages)
    constexpr uint32_t cw = get_compile_time_arg_val(4);           // col-pair width in tiles
    constexpr uint32_t C = get_compile_time_arg_val(5);            // matmul grid columns
    constexpr uint32_t Q = get_compile_time_arg_val(6);            // col-pairs per ring step
    constexpr uint32_t n_items_total = get_compile_time_arg_val(7);  // col-pairs over all steps
    constexpr uint32_t G = get_compile_time_arg_val(8);            // ring size
    constexpr uint32_t Bw = get_compile_time_arg_val(9);           // a chip's block width in tiles (Nt / G)
    constexpr uint32_t half_w = get_compile_time_arg_val(10);      // East half width (West = Bw - half_w)
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t kc = get_compile_time_arg_val(12);          // K tiles per multicast chunk (divides kb)
    constexpr uint32_t ahead = get_compile_time_arg_val(13);       // chunks in flight on the sender (trids 1..ahead)
    constexpr uint32_t la_j = get_compile_time_arg_val(14);        // look-ahead from chunk la_j of the current round
    constexpr uint32_t la_j0 = get_compile_time_arg_val(15);       // ... from chunk la_j0 while that round is round 0
    constexpr uint32_t w_depth = get_compile_time_arg_val(16);     // rounds in cb_w_block
    constexpr uint32_t kq = get_compile_time_arg_val(17);          // K tiles per piece of a K-split col-pair
    constexpr uint32_t kr = get_compile_time_arg_val(18);          // K tiles per piece round
    constexpr auto w_args = TensorAccessorArgs<19>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("w_ct_offset"),
        get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t round_tiles = kb * cw;
    constexpr uint32_t round_bytes = round_tiles * w_tile_bytes;
    constexpr uint32_t nsub = kb / kc;
    constexpr uint32_t chunk_tiles = kc * cw;
    constexpr uint32_t chunk_bytes = chunk_tiles * w_tile_bytes;
    constexpr bool same_bank_k = (Nt % NUM_DRAM_BANKS) == 0;   // W pages Nt apart share a DRAM bank
    constexpr uint32_t k_stride_bytes = (Nt / NUM_DRAM_BANKS) * w_tile_bytes;
    static_assert(kb % kc == 0, "kc must divide kb");
    static_assert(ahead >= 1 && ahead <= NOC_MAX_TRANSACTION_ID, "ahead must fit the NoC transaction ids");
    static_assert(chunk_tiles <= NOC_MAX_TRANSACTION_ID_COUNT, "a chunk exceeds the per-id pending-read counter");
    static_assert(kr % kc == 0 && kq % kr == 0, "a piece round is whole chunks; a piece is whole rounds");
    (void)C;
    (void)n_items_total;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t s = get_arg_val<uint32_t>(1);  // ring position of this chip
    const uint32_t g = get_arg_val<uint32_t>(2);  // grid column
    const uint32_t n_units = get_arg_val<uint32_t>(3);
    constexpr uint32_t unit_arg0 = 4;
    (void)g;

    const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
    Noc noc;
    auto sender = mc.sender(noc);
    auto receiver = mc.receiver(noc);

    // Item i: ring step t, direction d (0 = East, 1 = West), col-pair c in the half block of its owner -> first W column.
    auto n0_of = [&](uint32_t i) -> uint32_t {
        const uint32_t t = i / Q;
        const uint32_t q = i - t * Q;
        const uint32_t d = q & 1;
        const uint32_t c = q >> 1;
        const uint32_t owner = d == 0 ? (s + 4 * G - 1 - t) % G : (s + 1 + t) % G;
        return owner * Bw + d * half_w + c * cw;
    };

    // A W round of the unit list: its first W column n0, first K row k0 and feed chunks nfc.
    struct Round {
        uint32_t n0, k0, nfc;
    };
    auto unit_at = [&](uint32_t u) { return get_arg_val<uint32_t>(unit_arg0 + u); };
    auto rounds_of = [&](uint32_t unit) -> uint32_t { return ((unit >> 16) & 0xFF) == 0xFF ? num_kb : kq / kr; };
    auto round_of = [&](uint32_t unit, uint32_t b) -> Round {
        const uint32_t piece = (unit >> 16) & 0xFF;
        const uint32_t n0 = n0_of(unit & 0xFFFF);
        if (piece == 0xFF) {
            return {n0, b * kb, nsub};
        }
        return {n0, piece * kq + b * kr, kr / kc};
    };

    // Issue chunk j of a round (K rows k0r + j*kc ..) into the round slot at wp, tagged with its transaction id.
    auto issue_chunk = [&](uint32_t wp, uint32_t n0, uint32_t k0r, uint32_t j) {
        set_read_trid(noc, (j % ahead) + 1);
#ifndef MRS_ABL_WREAD
        const uint32_t k0 = k0r + j * kc;
        uint32_t dst = wp + j * chunk_bytes;
        if constexpr (same_bank_k) {
            uint64_t src[cw];
            for (uint32_t cc = 0; cc < cw; ++cc) {
                src[cc] = w.get_noc_addr(k0 * Nt + n0 + cc);
            }
            for (uint32_t kk = 0; kk < kc; ++kk) {
                for (uint32_t cc = 0; cc < cw; ++cc) {
                    noc_async_read<NOC_MAX_BURST_SIZE>(src[cc], dst, w_tile_bytes);
                    src[cc] += k_stride_bytes;  // page + Nt: the same bank, Nt / NUM_DRAM_BANKS bank pages on
                    dst += w_tile_bytes;
                }
            }
        } else {
            for (uint32_t kk = 0; kk < kc; ++kk) {
                const uint32_t row = (k0 + kk) * Nt + n0;
                for (uint32_t cc = 0; cc < cw; ++cc) {
                    noc_async_read(w.get_noc_addr(row + cc), dst, w_tile_bytes);
                    dst += w_tile_bytes;
                }
            }
        }
#endif
    };

    const uint32_t cb_base = get_write_ptr(cb_w_block);  // round n lands at cb_base + (n % w_depth) * round_bytes
    uint32_t total_rounds = 0;
    for (uint32_t u = 0; u < n_units; ++u) {
        total_rounds += rounds_of(unit_at(u));
    }
    uint32_t pre = 0;  // chunks of my next sending round already issued (look-ahead)
    uint32_t round = 0;
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t unit = unit_at(u);
        const uint32_t n_rounds = rounds_of(unit);
        for (uint32_t b = 0; b < n_rounds; ++b, ++round) {
            const Round rd = round_of(unit, b);
            const uint32_t n_first = ahead < rd.nfc ? ahead : rd.nfc;  // chunks a sender issues before its first wait
            cb_reserve_back(cb_w_block, round_tiles);
            const uint32_t wp = get_write_ptr(cb_w_block);
            if (mc.should_send(round)) {
                MaybeDeviceZoneScope("w_read");
                ASSERT(pre == 0 || wp == cb_base + (round % w_depth) * round_bytes);
                for (uint32_t j = pre; j < n_first; ++j) {
                    issue_chunk(wp, rd.n0, rd.k0, j);
                }
                pre = 0;
                for (uint32_t j = 0; j < rd.nfc; ++j) {
                    async_read_barrier_with_trid(noc, (j % ahead) + 1);
                    // my own compute starts on it now; a piece round's padding goes with its last chunk, before the
                    // multicast (which can block on the receivers) so compute never waits on the padding
                    cb_push_back(cb_w_block, chunk_tiles + (j + 1 == rd.nfc ? (nsub - rd.nfc) * chunk_tiles : 0));
#ifndef MRS_ABL_WMCAST
                    sender.send(wp + j * chunk_bytes, wp + j * chunk_bytes, chunk_bytes);
#endif
                    if (j + ahead < rd.nfc) {
                        issue_chunk(wp, rd.n0, rd.k0, j + ahead);  // reuses the id just retired
                    }
                }
            } else {
                MaybeDeviceZoneScope("w_recv");
                const uint32_t nxt = round + 1;
                const bool la_mine = nxt < total_rounds && mc.should_send(nxt);
                uint32_t la_from_j = round == 0 ? la_j0 : la_j;
                la_from_j = la_from_j < rd.nfc ? la_from_j : rd.nfc - 1;
                uint32_t la_n = 0;  // look-ahead chunks to issue (0 until the next round's slot is free)
                Round nr{0, 0, 0};
                uint32_t nwp = 0;
                for (uint32_t j = 0; j < rd.nfc; ++j) {
                    uint32_t upto = pre;  // issue look-ahead chunks pre .. upto-1 before this receive
                    if (la_mine && j >= la_from_j) {
                        if (la_n == 0 && pre == 0) {
                            // the rest of this round + the whole next round must be free before I write the next one
                            invalidate_l1_cache();
                            if (cb_pages_reservable_at_back(cb_w_block, (nsub - j) * chunk_tiles + round_tiles)) {
                                nr = b + 1 < n_rounds ? round_of(unit, b + 1) : round_of(unit_at(u + 1), 0);
                                la_n = ahead < nr.nfc ? ahead : nr.nfc;
                                nwp = cb_base + (nxt % w_depth) * round_bytes;
                            }
                        }
                        // spread: one chunk per receive, whatever remains before the round's last chunk
                        upto = (j + 1 == rd.nfc || pre + 1 > la_n) ? la_n : pre + 1;
                    }
                    if (pre < upto) {
                        MaybeDeviceZoneScope("w_la_issue");
                        for (; pre < upto; ++pre) {
                            issue_chunk(nwp, nr.n0, nr.k0, pre);
                        }
                    }
#ifndef MRS_ABL_WMCAST
                    receiver.receive(round);
#endif
                    // a piece round fills only rd.nfc chunks of its slot: the rest is pushed as padding with the last
                    cb_push_back(cb_w_block, chunk_tiles + (j + 1 == rd.nfc ? (nsub - rd.nfc) * chunk_tiles : 0));
                }
            }
        }
    }
    set_read_trid(noc, 0);  // restore untagged reads, as the firmware expects
}
