// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (NCRISC; NoC1 on the matmul cores, NoC0 on the port cores). Two roles, selected per kernel descriptor:
//
//   matmul core (default): the activation feed. Per ring step t the core's band works on row block blk[t]; the
//     band row's sender (A_SENDER) reads the core's m_core tile rows of that block from DRAM, K-block by K-block
//     (m_core x kb tiles), and multicasts each K-block along its band row (kernel_lib mcast, handshake per round);
//     receivers reserve the slot and wait for it. The block order IS the transport order (farthest destination
//     first, own block last). MERGED W WINDOW (Perf 1): steps 0 and 1 feed as one
//     operand of 2 m_core rows (blk[0]'s rows, then blk[1]'s) in K-blocks of kb_w (one weight round).
//     Perf 2: FAST START — window round 0 is read and multicast in K sub-rounds (host _heads: kb_w / 4, kb_w / 4,
//     kb_w / 2), each sent as soon as its own reads land (one transaction id per sub-round), so the compute starts on
//     the first 2 K tiles; A PACING (host window_a_pace: compute-bound windows only) — the sender reads window round
//     b once weight round b - 1 has landed on its core (a read-only look at cb_w), so the A reads leave the DRAM to
//     the weight feed at the start. OUTPUT ROUTING — once the A feed is done this RISC writes the last subblock of
//     the core's output piece (cb_out2) on NoC1, beside the writer's part on NoC0.
//
//   port core (MRS_PORT): pulls finished pieces for its (direction, link). PER-CORE WAKE (Perf 1): every matmul core it serves owns a flag word in the port's `flags` L1 shard (flag c at
//     flags + 16 c), bumped once per packed piece. Per sent step t (0 .. G-2) the port pulls each core's piece t
//     (m_core x n_c bf16 tiles, at the core's `finished` slot t) as soon as THAT core's flag reaches t + 1, in
//     readiness order, into cb_port in batches that never wrap the CB (a batch ends at the next multiple of `group`
//     chunks); the core index of every chunk goes to the sender through order[pos mod 2 group] (flags + ORDER_OFF).
//     The flags are reset to 0 when the call's last piece is pulled (no increment can follow within the call).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#endif

// Stage zones (permanent; see op_design.md "Perf lamps"). Compiled in when the host sets MRS_STAGE_ZONES (env var
// MRS_STAGE_ZONES=1): the per-step zones overflow the device profiler's buffer in the 600-call perf protocol
// (eval/ccl_perf.py), so whole-op measurements run without them and per-stage breakdowns with them.
#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

#ifdef MRS_PORT

void kernel_main() {
    constexpr uint32_t cb_port = get_compile_time_arg_val(0);
    constexpr uint32_t piece_max = get_compile_time_arg_val(1);  // tiles reserved per chunk (a piece + its stamp tile)
    constexpr uint32_t group = get_compile_time_arg_val(2);      // chunks per batch; cb_port holds 2 batches
    constexpr uint32_t steps_sent = get_compile_time_arg_val(3);  // G - 1
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t order_off = get_compile_time_arg_val(6);  // byte offset of order[] in the flags shard
    constexpr uint32_t chunk_bytes = piece_max * tile_bytes;

    size_t a = 0;
    const uint32_t fin_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flags_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ncores = get_arg_val<uint32_t>(a++);  // <= 64
    const uint32_t cores_idx = a;                        // per core: noc x, noc y, piece tiles

    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_addr);
    volatile tt_l1_ptr uint32_t* order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_addr + order_off);
    uint32_t pos = 0;  // chunks pushed so far (batch alignment)
    for (uint32_t t = 0; t < steps_sent; ++t) {
        MaybeDeviceZoneScope("PORT-PULL");
        uint64_t pulled = 0;
        uint32_t left = ncores;
        while (left) {
            const uint32_t room = group - pos % group;
            cb_reserve_back(cb_port, piece_max * room);
            const uint32_t w = get_write_ptr(cb_port);
            uint32_t n = 0;
            while (n == 0) {
                invalidate_l1_cache();  // the flags are bumped by remote NoC atomics
                for (uint32_t c = 0; c < ncores && n < room; ++c) {
                    if (((pulled >> c) & 1) == 0 && flags[4 * c] > t) {
                        const uint32_t base = cores_idx + 3 * c;
                        const uint32_t x = get_arg_val<uint32_t>(base);
                        const uint32_t y = get_arg_val<uint32_t>(base + 1);
                        const uint32_t tiles = get_arg_val<uint32_t>(base + 2);
                        const uint64_t src = get_noc_addr(x, y, fin_addr + t * tiles * tile_bytes);
                        noc_async_read(src, w + n * chunk_bytes, tiles * tile_bytes);
                        order[4 * ((pos + n) % (2 * group))] = c;
                        pulled |= (uint64_t)1 << c;
                        ++n;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_port, piece_max * n);
            pos += n;
            left -= n;
        }
    }
    for (uint32_t c = 0; c < ncores; ++c) {
        flags[4 * c] = 0;
    }
}

#else  // matmul core

using namespace dataflow_kernel_lib;

constexpr uint32_t a_head[] = {MRS_A_HEAD};  // FAST START: K tiles of window round 0's sub-rounds (host: _heads)
constexpr uint32_t head_sum(const uint32_t* a, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; ++i) {
        s += a[i];
    }
    return s;
}

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);
    constexpr uint32_t nkb = get_compile_time_arg_val(2);
    constexpr uint32_t m_core = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr bool a_sender = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t cb_out2 = get_compile_time_arg_val(7);  // output routing: this RISC's part of the last piece
    constexpr uint32_t Nt = get_compile_time_arg_val(8);
    constexpr auto a_args = TensorAccessorArgs<9>();
    constexpr auto out_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("act_ct_offset"),
        get_named_compile_time_arg_val("act_rt_offset")>();
    constexpr uint32_t block_tiles = m_core * kb;
    constexpr uint32_t kb_w = MRS_KB_WIN;  // window K-block (define): window rounds carry 2 m_core x kb_w tiles
    constexpr uint32_t win_tiles = 2 * m_core * kb_w;
    constexpr uint32_t n_ah = sizeof(a_head) / sizeof(a_head[0]);
    static_assert(head_sum(a_head, n_ah) == kb_w && n_ah + 2 <= 15, "fast start: the A head splits window round 0");
    constexpr uint32_t a_pace = MRS_A_PACE;  // host window_a_pace: cb_w tiles per weight round, 0 = no pacing

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_in_block = get_arg_val<uint32_t>(1);  // first tile row of this core inside a row block
    const uint32_t Mb = get_arg_val<uint32_t>(2);            // tile rows per row block (M / G / 32)
    constexpr uint32_t blk_idx = 3;                          // G block indices, in transport order
    const uint32_t out_addr = get_arg_val<uint32_t>(blk_idx + G);
    const uint32_t n0 = get_arg_val<uint32_t>(blk_idx + G + 1);     // first output column of this core
    const uint32_t n_c = get_arg_val<uint32_t>(blk_idx + G + 2);    // output columns of this core
    const uint32_t w_out = get_arg_val<uint32_t>(blk_idx + G + 3);  // piece tiles the writer writes: [0, w_out)

    const uint32_t tile_bytes = get_tile_size(cb_act);
    const auto a = TensorAccessor(a_args, a_addr, tile_bytes);
    Noc noc;

    // Merged W window: ring steps 0 and 1 feed as ONE 2 m_core-row operand per K-block (rows of blk[0], then rows
    // of blk[1]); steps 2 .. G-1 feed m_core rows as before.
    if constexpr (a_sender) {
        auto pipe = mc.sender(noc);
        {
            MaybeDeviceZoneScope("A-FEED-WINDOW");
            const uint32_t row0a = get_arg_val<uint32_t>(blk_idx + 0) * Mb + row_in_block;
            const uint32_t row0b = get_arg_val<uint32_t>(blk_idx + 1) * Mb + row_in_block;
            auto rd_rows = [&](uint32_t w, uint32_t k0, uint32_t kn) {  // 2 m_core rows x kn tiles from K tile k0
                for (uint32_t r = 0; r < 2 * m_core; ++r) {
                    const uint32_t row = r < m_core ? row0a + r : row0b + (r - m_core);
                    const uint32_t page0 = row * Kt + k0;
                    for (uint32_t k = 0; k < kn; ++k) {
                        noc_async_read(a.get_noc_addr(page0 + k), w + (r * kn + k) * tile_bytes, tile_bytes);
                    }
                }
            };
            // MRS_WIN_RESERVE (host: window_a_reserve): one round, or — where the window is W-bound — ring - (base
            // depth - 1) rounds, so at most the merged op's ring depth of window rounds are in flight and the A reads
            // do not race ahead into the weight feed's DRAM time; the steps' feed then runs ahead over the whole
            // (DEST-resident K) ring.
            cb_reserve_back(cb_act, MRS_WIN_RESERVE);
            {
                // FAST START (Perf 2): round 0 in K sub-rounds (host: MRS_A_HEAD, e.g. 2, 2, 4 tiles), sub-round i =
                // 2 m_core rows x a_head[i] tiles row-major at tile 2 m_core off_i of the round, each multicast (and
                // pushed) as soon as ITS reads are done: one transaction id per sub-round, sub-round i + 2's reads
                // issued right after sub-round i's multicast, so the DRAM keeps the next sub-round queued.
                const uint32_t w = get_write_ptr(cb_act);
                uint32_t off[n_ah];
                uint32_t o = 0;
                for (uint32_t i = 0; i < n_ah; ++i) {
                    off[i] = o;
                    o += a_head[i];
                }
                for (uint32_t i = 0; i < n_ah && i < 2; ++i) {
                    set_read_trid(noc, i + 1);
                    rd_rows(w + 2 * m_core * off[i] * tile_bytes, off[i], a_head[i]);
                }
                for (uint32_t i = 0; i < n_ah; ++i) {
                    const uint32_t sa = w + 2 * m_core * off[i] * tile_bytes;
                    const uint32_t n = 2 * m_core * a_head[i];
                    {
                        MaybeDeviceZoneScope("AW-RD");
                        async_read_barrier_with_trid(noc, i + 1);
                    }
                    {
                        MaybeDeviceZoneScope("AW-MC");
                        pipe.send(sa, sa, n * tile_bytes);
                    }
                    cb_push_back(cb_act, n);
                    if (i + 2 < n_ah) {
                        set_read_trid(noc, i + 3);
                        rd_rows(w + 2 * m_core * off[i + 2] * tile_bytes, off[i + 2], a_head[i + 2]);
                    }
                }
                set_read_trid(noc, 0);
            }
            for (uint32_t b = 1; b < Kt / kb_w; ++b) {
                cb_reserve_back(cb_act, MRS_WIN_RESERVE);
                const uint32_t w = get_write_ptr(cb_act);
                if constexpr (a_pace > 0) {
                    // A PACING (Perf 2; host window_a_pace: compute-bound windows only): window round b's A is read
                    // only once weight round b - 1 has landed on this core (cb_w is resident and never popped in the
                    // window, so its received count is the weight feed's progress; a read-only observation, this
                    // RISC never pops it). The A feed then runs one weight round ahead instead of the whole cb_act
                    // ring, and leaves the DRAM to the weight feed at the start, where the window is weight-bound.
                    cb_wait_front(MRS_W_CB, b * a_pace);
                }
                rd_rows(w, b * kb_w, kb_w);
                noc_async_read_barrier();
                pipe.send(w, w, win_tiles * tile_bytes);
                cb_push_back(cb_act, win_tiles);
            }
        }
        for (uint32_t t = 2; t < G; ++t) {
            MaybeDeviceZoneScope("A-FEED-STEP");
            const uint32_t row0 = get_arg_val<uint32_t>(blk_idx + t) * Mb + row_in_block;
            for (uint32_t b = 0; b < nkb; ++b) {
                cb_reserve_back(cb_act, block_tiles);
                const uint32_t w = get_write_ptr(cb_act);
                {
                    MaybeDeviceZoneScope("A-RD");  // the K-block's DRAM read (A feed rate, the compute's gate)
                    for (uint32_t r = 0; r < m_core; ++r) {
                        const uint32_t page0 = (row0 + r) * Kt + b * kb;
                        for (uint32_t k = 0; k < kb; ++k) {
                            noc_async_read(a.get_noc_addr(page0 + k), w + (r * kb + k) * tile_bytes, tile_bytes);
                        }
                    }
                    noc_async_read_barrier();
                }
                {
                    MaybeDeviceZoneScope("A-MC");  // its band-row multicast (incl. the receivers' handshake)
                    pipe.send(w, w, block_tiles * tile_bytes);
                }
                cb_push_back(cb_act, block_tiles);
            }
        }
    } else {
        auto pipe = mc.receiver(noc);
        {
            MaybeDeviceZoneScope("A-FEED-WINDOW");
            cb_reserve_back(cb_act, win_tiles);
            for (uint32_t i = 0; i < n_ah; ++i) {  // FAST START: round 0 in K sub-rounds
                {
                    MaybeDeviceZoneScope("AW-RX");
                    pipe.receive();
                }
                cb_push_back(cb_act, 2 * m_core * a_head[i]);
            }
            for (uint32_t b = 1; b < Kt / kb_w; ++b) {
                cb_reserve_back(cb_act, win_tiles);
                pipe.receive();
                cb_push_back(cb_act, win_tiles);
            }
        }
        for (uint32_t t = 2; t < G; ++t) {
            MaybeDeviceZoneScope("A-FEED-STEP");
            for (uint32_t b = 0; b < nkb; ++b) {
                cb_reserve_back(cb_act, block_tiles);
                pipe.receive();
                cb_push_back(cb_act, block_tiles);
            }
        }
    }

    // OUTPUT ROUTING (Perf 2): once the A feed is done this RISC is idle; it writes the piece tiles [w_out, piece)
    // — the last subblock — from cb_out2 on NoC1, beside the writer's tiles on NoC0 (the 110 cores' output tail at
    // the end of the call then uses both NoCs' routes into the DRAM banks; a NoC1 write measured ~1.8x cheaper per
    // tile than a NoC0 one in this burst).
    const uint32_t piece = m_core * n_c;
    if (w_out < piece) {
        const uint32_t r_tiles = piece - w_out;
        const uint32_t o_tile = get_tile_size(cb_out2);
        const auto out = TensorAccessor(out_args, out_addr, o_tile);
        {
            MaybeDeviceZoneScope("OUT2-WAIT");
            cb_wait_front(cb_out2, r_tiles);
        }
        MaybeDeviceZoneScope("OUT2-WRITE");
        const uint32_t r = get_read_ptr(cb_out2);
        uint32_t i = w_out / n_c, j = w_out - i * n_c;  // piece tile p = i * n_c + j
        for (uint32_t p = 0; p < r_tiles; ++p) {
            noc_async_write(r + p * o_tile, out.get_noc_addr((row_in_block + i) * Nt + n0 + j), o_tile);
            if (++j == n_c) {
                j = 0;
                ++i;
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out2, r_tiles);
    }
}

#endif
