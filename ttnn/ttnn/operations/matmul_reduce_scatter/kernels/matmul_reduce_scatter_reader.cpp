// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (NCRISC, NoC0). Two roles, chosen by the MRS_PORT define:
//
// Matmul core (default): the activation feed of the matmul, per ring step t and K-block b: the activation K-window
//   A[m0 .. m0+m_c, b kb .. +kb]: the row's sender (grid column y mod Gc, staggered) reads it from DRAM and multicasts
//   it across its grid row (ttnn.Mcast row-major channel "a", NoC0); every other core of the row receives it.
//   The weight feed runs on the matmul writer (BRISC, NoC1) since Perf 2 (perf_experiments/w_feed_brisc), so the A
//   row chains and the W column chains no longer serialize on this RISC.
//   Output tail (Perf 2, perf_experiments/output_tail_v2): after its last K-window this RISC writes the final block's
//   rows in nc_rows (host `_nc_rows`; the writer the others) over NoC0, each as soon as it is packed
//   (matmul_reduce_scatter_tail.hpp).
//
// Port core (MRS_PORT): gather. Per step t = 0 .. G-2 it waits until all its source matmul cores signalled that
//   their cb_send holds the step block (SEM_SRC_READY reaches n_src (t+1)), then per source core NoC-reads its mr
//   real rows (w_c tiles each, + 1 strip tile on rows er0 .. er0+erh-1; row stride n_c) into cb_port_chunks, pushes
//   one block, and acks the source
//   (SEM_CONSUMED +1) so it may reuse cb_send. cb_send sits at the same address on every core (it is the first CB).
//   Raw NoC reads + semaphores: a pull from many producers with per-producer acks; no kernel_lib helper expresses it.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "matmul_reduce_scatter_tail.hpp"
#endif

// Stage zones (permanent): compiled in when the host sets MRS_STAGE_ZONES (env TT_MRS_ZONES=1). Off by default:
// with them every call logs ~10 zones per RISC and the 600-call perf protocol overflows the profiler buffer.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif
// Per-step accounting of the feed (Perf 2): per-K-block zones would exhaust the 250-marker budget (132 K-blocks per
// call), so each part's cycles are summed over a step and emitted once per step as timestamped data:
// RD-RSV-A  cb_reserve_back (back-pressure: compute has not freed the slot)
// RD-ISS-A  DRAM read issue (senders), RD-BAR-A the read barrier (senders)
// RD-MC-A   the multicast round: sender = receivers' ready handshake + multicast + barrier; receiver = waiting for the
//           sender's data (feed latency). The weight feed's twins (WR-*-W) are on the writer.
#if defined(MRS_STAGE_ZONES)
#define MRS_CLK() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define MRS_TIMED(acc, stmt)               \
    {                                      \
        const uint32_t mrs_t0_ = MRS_CLK(); \
        stmt;                              \
        acc += MRS_CLK() - mrs_t0_;        \
    }
#define MRS_EMIT(name, value) DeviceTimestampedData(name, static_cast<uint64_t>(value))
#else
#define MRS_TIMED(acc, stmt) stmt
#define MRS_EMIT(name, value)
#endif

#ifdef MRS_PORT

void kernel_main() {
    constexpr uint32_t cb_send = get_compile_time_arg_val(0);
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(1);
    constexpr uint32_t m_c = get_compile_time_arg_val(2);
    constexpr uint32_t n_c = get_compile_time_arg_val(3);
    constexpr uint32_t steps = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t sem_src_ready = get_compile_time_arg_val(6);
    constexpr uint32_t sem_consumed = get_compile_time_arg_val(7);
    constexpr uint32_t block = m_c * n_c;
    constexpr uint32_t row_bytes = n_c * tile_bytes;

    const uint32_t n_src = get_arg_val<uint32_t>(0);
    const uint32_t send_base = get_write_ptr(cb_send);  // cb_send of every source core sits here
    volatile tt_l1_ptr uint32_t* src_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_src_ready));
    const uint32_t consumed_addr = get_semaphore(sem_consumed);

    for (uint32_t t = 0; t + 1 < steps; ++t) {
        {
            MaybeDeviceZoneScope("PR-WAIT-SRC");
            noc_semaphore_wait_min(src_ready, n_src * (t + 1));
        }
        MaybeDeviceZoneScope("PR-GATHER");
        for (uint32_t i = 0; i < n_src; ++i) {
            const uint32_t word = get_arg_val<uint32_t>(1 + 2 * i);
            const uint32_t x = word & 0xFF, y = (word >> 8) & 0xFF;
            const uint32_t mr = (word >> 16) & 0xFF, wc = word >> 24;
            const uint32_t sword = get_arg_val<uint32_t>(2 + 2 * i);
            const uint32_t er0 = sword & 0xFF, er1 = er0 + (sword >> 8);
            cb_reserve_back(cb_port_chunks, block);
            const uint32_t wptr = get_write_ptr(cb_port_chunks);
            for (uint32_t r = 0; r < mr; ++r) {
                const uint32_t tiles = wc + (r >= er0 && r < er1 ? 1 : 0);
                if (tiles == 0) {
                    continue;
                }
#ifdef MRS_ABL_FABRIC
                noc_async_read(get_noc_addr(x, y, send_base + r * row_bytes), wptr + r * row_bytes, 16);
#else
                noc_async_read(get_noc_addr(x, y, send_base + r * row_bytes), wptr + r * row_bytes, tiles * tile_bytes);
#endif
            }
            noc_async_read_barrier();
            cb_push_back(cb_port_chunks, block);
            noc_semaphore_inc(get_noc_addr(x, y, consumed_addr), 1);
        }
    }
    noc_async_atomic_barrier();
}

#else

using namespace dataflow_kernel_lib;

// One multicast round of a K-window: the line's sender multicasts its (already read) window, a receiver waits for it.
// A template so only the role's branch is instantiated (sender and receiver pipes are different types).
template <bool SENDS, typename Pipe>
FORCE_INLINE void mcast_window(Pipe& pipe, uint32_t l1_addr, uint32_t bytes) {
    if constexpr (SENDS) {
#ifdef MRS_ABL_MCAST
        bytes = 16;
#endif
        pipe.send(l1_addr, l1_addr, bytes);
    } else {
        pipe.receive();
    }
}

void kernel_main() {
    constexpr uint32_t A_SENDS = get_compile_time_arg_val(0);
    constexpr uint32_t cb_act_kwin = get_compile_time_arg_val(1);
    constexpr uint32_t m_c = get_compile_time_arg_val(2);
    constexpr uint32_t kb = get_compile_time_arg_val(3);
    constexpr uint32_t nkb = get_compile_time_arg_val(4);
    constexpr uint32_t steps = get_compile_time_arg_val(5);
    constexpr uint32_t Kt = get_compile_time_arg_val(6);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(7);
    constexpr auto a_args = TensorAccessorArgs<8>();
    // output tail (the final block's rows in nc_rows, over NoC0 once the activation feed is done)
    constexpr uint32_t OB = a_args.next_compile_time_args_offset();
    constexpr uint32_t cb_send = get_compile_time_arg_val(OB + 0);
    constexpr uint32_t n_c = get_compile_time_arg_val(OB + 1);
    constexpr uint32_t o_tile_bytes = get_compile_time_arg_val(OB + 2);
    constexpr auto o_args = TensorAccessorArgs<OB + 3>();
    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t a_block = m_c * kb;

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t m0 = get_arg_val<uint32_t>(1);
    const uint32_t mr = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const auto a = TensorAccessor(a_args, a_addr, a_tile_bytes);

    Noc noc;
    auto a_pipe = [&]() {
        if constexpr (A_SENDS) {
            return mc_a.sender(noc);
        } else {
            return mc_a.receiver(noc);
        }
    }();

    for (uint32_t t = 0; t < steps; ++t) {
        MaybeDeviceZoneScope("RD-STEP");
        [[maybe_unused]] uint32_t rsv_a = 0, iss_a = 0, bar_a = 0, mc_a_c = 0;
        for (uint32_t b = 0; b < nkb; ++b) {
            MRS_TIMED(rsv_a, cb_reserve_back(cb_act_kwin, a_block));
            const uint32_t a_dst = get_write_ptr(cb_act_kwin);
            if constexpr (A_SENDS) {
                uint32_t page = m0 * Kt + b * kb;
#ifndef MRS_ABL_READ
                MRS_TIMED(iss_a, {
                    for (uint32_t i = 0; i < mr; ++i, page += Kt) {
                        for (uint32_t k = 0; k < kb; ++k) {
                            noc_async_read(a.get_noc_addr(page + k), a_dst + (i * kb + k) * a_tile_bytes, a_tile_bytes);
                        }
                    }
                });
#endif
                MRS_TIMED(bar_a, noc_async_read_barrier());
            }
            MRS_TIMED(mc_a_c, mcast_window<A_SENDS>(a_pipe, a_dst, a_block * a_tile_bytes));
            cb_push_back(cb_act_kwin, a_block);
        }
        MRS_EMIT("RD-RSV-A", rsv_a);
        MRS_EMIT("RD-ISS-A", iss_a);
        MRS_EMIT("RD-BAR-A", bar_a);
        MRS_EMIT("RD-MC-A", mc_a_c);
    }

    // Output tail: after its last K-window this RISC is idle, so it writes the final block's rows in nc_rows (the
    // writer, BRISC / NoC1, the others) over NoC0, each as soon as it is packed. It never consumes cb_send (the writer
    // pops it): it polls the CB's tiles-received counter (reset at every launch) for the last step's tiles,
    // (G-1) block + n, and reads the block at the CB base (cb_send holds exactly one block; this RISC never moved its
    // read pointer).
    const TailGeo geo{m0, mr, get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5),
                      get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8),
                      get_arg_val<uint32_t>(9)};
    if (tail_first_row(geo, true) < mr) {
        MaybeDeviceZoneScope("RD-OUTPUT");
        constexpr uint32_t block = m_c * n_c;
        const auto out = TensorAccessor(o_args, get_arg_val<uint32_t>(10), o_tile_bytes);
        const uintptr_t recv = reinterpret_cast<uintptr_t>(get_cb_tiles_received_ptr(cb_send));
        [[maybe_unused]] uint32_t wait_cyc = 0, iss_cyc = 0;
        tail_write<n_c>(
            out, get_read_ptr(cb_send), o_tile_bytes, geo, true,
            [recv](uint32_t n) {
                const uint16_t need = static_cast<uint16_t>((steps - 1) * block + n);
                while (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(recv)) - need) & 0x8000u) {
                }
            },
            wait_cyc, iss_cyc);
        {
            MaybeDeviceZoneScope("RD-OUT-BAR");
            noc_async_write_barrier();
        }
        MRS_EMIT("RD-OUT-WAIT", wait_cyc);
        MRS_EMIT("RD-OUT-ISS", iss_cyc);
    }
}

#endif
