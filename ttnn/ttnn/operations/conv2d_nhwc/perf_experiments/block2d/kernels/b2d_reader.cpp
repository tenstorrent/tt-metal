// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// block2d bench — A side (NCRISC). Core (r, c) of the BLOCK shard grid assembles the full-K A panel of
// its shard row's M-tiles: row-major [mr][kt] tiles in cb_a (one K-block).
//   a_mcast = 0: gather — read each peer shard's (row i, K-slice c') run of sk tiles (no sync: the input
//                is immutable during the op). Peers are visited starting at the own column (spread).
//   a_mcast = 1: row multicast — every core multicasts its own shard rows into the matching slots of every
//                row peer's cb_a (loopback includes self), then bumps every peer's semaphore once.
//                Single-shot into a CB that is free at program start, so no receiver-ready handshake.
// Raw NoC calls (no dataflow helper): the strided multi-sender row multicast into disjoint slots has no
// helper; the Mcast helper is one-sender-per-group with a per-step handshake.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
    constexpr uint32_t sm = get_named_compile_time_arg_val("sm");
    constexpr uint32_t nx = get_named_compile_time_arg_val("nx");
    constexpr uint32_t tb = get_named_compile_time_arg_val("in_tile_bytes");
    constexpr uint32_t a_mcast = get_named_compile_time_arg_val("a_mcast");
    constexpr uint32_t sem_a_id = get_named_compile_time_arg_val("sem_a");
    // a_staged: cb_a holds the peers' shards back to back ([c'][i][kl], mr x sk each), so every peer is one
    // transfer (read or multicast); compute indexes in0 accordingly (raw LLK loop).
    constexpr uint32_t a_staged = get_named_compile_time_arg_val("a_staged");
    constexpr uint32_t a_split = get_named_compile_time_arg_val("a_split");  // half the peers via the writer RISC
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t out_on_reader = get_named_compile_time_arg_val("out_on_reader");
    constexpr uint32_t a_direct_addr = get_named_compile_time_arg_val("a_direct_addr");  // peer coords in RT args

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t r = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t mr = get_arg_val<uint32_t>(3);      // valid M-tiles of this shard row
    const uint32_t need_a = get_arg_val<uint32_t>(4);  // this core computes (has an N-slice)
    uint32_t mx0 = get_arg_val<uint32_t>(5);           // row rectangle (virtual coords)
    uint32_t my0 = get_arg_val<uint32_t>(6);
    uint32_t mx1 = get_arg_val<uint32_t>(7);
    uint32_t my1 = get_arg_val<uint32_t>(8);

    // row-group split: this core's M-rows are [m_lo, m_lo + mr) of its shard row (m_lo = 0 for the pure N split)
    const uint32_t m_lo = get_arg_val<uint32_t>(12 + 2 * nx);
    const uint32_t a_pages = a_staged ? mr * sk * nx : mr * kt;
    constexpr auto in_args = TensorAccessorArgs<0>();
    const auto in_acc = TensorAccessor(in_args, in_addr, tb);

    auto sk_of = [](uint32_t col) -> uint32_t {
        const uint32_t k0 = col * sk;
        return (k0 + sk <= kt) ? sk : (k0 < kt ? kt - k0 : 0);
    };

    MaybeDeviceZoneScope("b2d_a");
    if constexpr (a_mcast == 0) {
        if (!need_a) {
            return;
        }
        cb_reserve_back(cb_a, a_pages);
        const uint32_t base = get_write_ptr(cb_a);
        for (uint32_t j = 0; j < nx; ++j) {
            const uint32_t cc = (c + j) % nx;
            const uint32_t n = sk_of(cc);
            if constexpr (a_staged) {  // staged layout [c'][i][kl]: one read of the peer's whole shard
                if (a_split && cc != c && (noc_index == 0 ? cc > c : cc < c)) {
                    continue;  // read by the writer RISC on the other NoC (shorter direction)
                }
                noc_async_read(
                    get_noc_addr(
                        get_arg_val<uint32_t>(9 + 2 * cc),
                        get_arg_val<uint32_t>(10 + 2 * cc),
                        in_addr + m_lo * sk * tb),
                    base + cc * mr * sk * tb,
                    mr * sk * tb);
                continue;
            }
            for (uint32_t i = 0; i < mr && n; ++i) {
                const uint32_t tr = r * sm + m_lo + i;
                if constexpr (a_direct_addr) {
                    noc_async_read(
                        get_noc_addr(
                            get_arg_val<uint32_t>(9 + 2 * cc),
                            get_arg_val<uint32_t>(10 + 2 * cc),
                            in_addr + (m_lo + i) * sk * tb),
                        base + (i * kt + cc * sk) * tb,
                        n * tb);
                } else {
                    noc_async_read(in_acc.get_noc_addr(tr * kt + cc * sk), base + (i * kt + cc * sk) * tb, n * tb);
                }
            }
        }
        noc_async_read_barrier();
        if constexpr (a_split) {
            cb_wait_front(cb_tok, 1);
            cb_pop_front(cb_tok, 1);
        }
        cb_push_back(cb_a, a_pages);
        if constexpr (out_on_reader) {
            // Output drain on this RISC (idle after the gather): DRAM writes on its NoC, one tile-row at a time.
            MaybeDeviceZoneScope("b2d_out_r");
            constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
            constexpr uint32_t otb = get_named_compile_time_arg_val("out_tile_bytes");
            constexpr uint32_t out_ct = get_named_compile_time_arg_val("out_ct");
            constexpr auto o_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
            const uint32_t o_addr = get_arg_val<uint32_t>(9 + 2 * nx);
            const uint32_t n0 = get_arg_val<uint32_t>(10 + 2 * nx);
            const uint32_t nbc = get_arg_val<uint32_t>(11 + 2 * nx);
            const auto o_acc = TensorAccessor(o_args, o_addr, otb);
            for (uint32_t i = 0; i < mr; ++i) {
                cb_wait_front(cb_out, nbc);
                const uint32_t l1 = get_read_ptr(cb_out);
                const uint32_t mt = r * sm + m_lo + i;
                for (uint32_t q = 0; q < nbc; ++q) {
                    noc_async_write(l1 + q * otb, o_acc.get_noc_addr(mt * out_ct + n0 + q), otb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, nbc);
            }
            noc_async_write_barrier();
        }
    } else {
        if (noc_index == 1) {
            uint32_t t = mx0;
            mx0 = mx1;
            mx1 = t;
            t = my0;
            my0 = my1;
            my1 = t;
        }
        if (need_a) {
            cb_reserve_back(cb_a, a_pages);
        }
        const uint32_t base = get_write_ptr(cb_a);  // identical on every core (same CB layout)
        const uint32_t n = sk_of(c);
        if constexpr (a_staged) {
            const uint64_t dst = get_noc_multicast_addr(mx0, my0, mx1, my1, base + c * mr * sk * tb);
            noc_async_write_multicast_loopback_src(in_addr, dst, mr * sk * tb, nx);
        } else {
            for (uint32_t i = 0; i < mr && n; ++i) {
                const uint64_t dst = get_noc_multicast_addr(mx0, my0, mx1, my1, base + (i * kt + c * sk) * tb);
                noc_async_write_multicast_loopback_src(in_addr + i * sk * tb, dst, n * tb, nx);
            }
        }
        {
            MaybeDeviceZoneScope("b2d_a_send_barrier");
            noc_async_write_barrier();
        }
        const uint32_t sem_addr = get_semaphore(sem_a_id);
        if constexpr (nx > 1) {
            noc_semaphore_inc_multicast(get_noc_multicast_addr(mx0, my0, mx1, my1, sem_addr), 1, nx - 1);
        }
        if (need_a) {
            MaybeDeviceZoneScope("b2d_a_recv_wait");
            if constexpr (nx > 1) {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr), nx - 1);
            }
            cb_push_back(cb_a, a_pages);
        }
        noc_async_atomic_barrier();
    }
}
