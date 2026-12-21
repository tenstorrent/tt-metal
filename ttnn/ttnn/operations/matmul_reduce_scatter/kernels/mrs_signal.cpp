// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — signal core of one (direction, link) (RISCV_0, NoC0), on an idle core at the same logical
// place on every chip.
//
// The upstream chip's port sends a piece's data straight into this link's matmul cores' landing slots. Piece q has
// wpp mask words here (global semaphores, 0 between calls; word w holds the piece's fabric packets 16 w .. 16 w + 15,
// packet pk = matmul cores cpk pk .. +cpk-1 of the link). The port's flushed increments add to word w the bitmask of
// the word's packets that have landed since its previous increment (the receiving router issues a flushed increment
// only after every earlier write of its channel is acknowledged); every bit is added exactly once per call (no
// carries). This kernel polls the words and, for every newly set bit, increments that packet's cores' arrival
// semaphores at once (one unicast atomic increment per core): a core's arrival no longer waits for the rest of the
// piece, so the ring hops pipeline (perf_experiments/hop_pipeline_signals). The matmul writers wait for and re-arm
// their arrival semaphore exactly as before. Pieces are handled in order (the upstream port sends them piece-major).
// At the end every word holds all its bits; they are re-armed to 0 by an atomic decrement (the next call's increments
// come only after the ready fence, i.e. after this program has ended on this chip). Per-core header-only increments
// over the fabric instead cost ~250 ns each (perf_experiments/transport_scatter_signal: +5.5 us).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

void kernel_main() {
    constexpr uint32_t n_pieces = get_compile_time_arg_val(0);
    constexpr uint32_t ncores = get_compile_time_arg_val(1);  // matmul cores of this (direction, link)
    constexpr uint32_t cpk = get_compile_time_arg_val(2);     // matmul cores per fabric packet
    constexpr uint32_t npkts = ncores / cpk;
    constexpr uint32_t wpp = (npkts + 15) / 16;  // mask words per piece
    static_assert(ncores % cpk == 0 && npkts <= 32, "whole packets per piece, <= 32 per link");
    constexpr uint32_t cores_idx = 1 + n_pieces * wpp;

    const uint32_t sig_addr = get_arg_val<uint32_t>(0);  // the matmul cores' arrival semaphore (global)
    // args 1 .. n_pieces wpp: mask word (q, w); then 2 ncores args: NoC (x, y) of each matmul core of the link
    auto word_full = [](uint32_t w) { return (w + 1) * 16 <= npkts ? 0xFFFFu : ((1u << (npkts - w * 16)) - 1u); };
    for (uint32_t q = 0; q < n_pieces; ++q) {
        MaybeDeviceZoneScope("SIG-WAIT");  // piece q: first poll .. last packet fanned out
        uint32_t seen[wpp];
        for (uint32_t w = 0; w < wpp; ++w) {
            seen[w] = 0;
        }
        uint32_t left = wpp;  // words of the piece not yet complete
        while (left != 0) {
            invalidate_l1_cache();
            for (uint32_t w = 0; w < wpp; ++w) {
                volatile tt_l1_ptr uint32_t* mask =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1 + q * wpp + w));
                const uint32_t fresh = *mask & ~seen[w];
                if (fresh == 0) {
                    continue;
                }
                seen[w] |= fresh;
                if (seen[w] == word_full(w)) {
                    --left;
                }
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((fresh >> b) & 1u) {
                        const uint32_t pk = w * 16 + b;
                        for (uint32_t c = pk * cpk; c < (pk + 1) * cpk; ++c) {
                            const uint32_t x = get_arg_val<uint32_t>(cores_idx + 2 * c);
                            const uint32_t y = get_arg_val<uint32_t>(cores_idx + 2 * c + 1);
                            noc_semaphore_inc(get_noc_addr(x, y, sig_addr), 1);
                        }
                    }
                }
            }
        }
    }
    noc_async_atomic_barrier();
    // every packet of every piece has landed (each word full): re-arm the words for the next call
    for (uint32_t q = 0; q < n_pieces; ++q) {
        for (uint32_t w = 0; w < wpp; ++w) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(1 + q * wpp + w)), 0u - word_full(w));
        }
    }
    noc_async_atomic_barrier();
}
