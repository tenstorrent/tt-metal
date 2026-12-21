// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (RISCV_1, NoC0). Two roles, selected by the MRS_PORT define.
//
// Matmul core (grid row i, grid column j):
//   load_band   round 0: my band of A (m_band x Kt tiles) arrives K block by K block: one core of my grid row reads
//               each block from DRAM (one read transaction id per band row) and multicasts each band row along the row
//               as soon as it has landed (one linked multicast chain per row); the kernel_lib Mcast channel's counter
//               (fixed sender, no handshake) moves once per K block: every block lands in its own slot of the band.
//   re-push     rounds >= R (R = the round-0 wave's rounds, 1 without it): the band stays resident. cb_act_band holds exactly the band, so pushing a K block again
//               without writing it hands the same tiles to compute (the ring wraps onto the same L1).
//   signal_unit after the round's 4x1 output is packed: write (round + 1) into my progress flag on the port that owns
//               the unit (direction of the column unit, link of my grid row). The port reads the unit from my
//               cb_partial_out slot (an L1 tensor: its address is known on the host) once the flag covers it. My last
//               round may be a row piece of an extra unit (last-round balance): the host gives its transport index and
//               tile count; the gatherers read each piece from its column's slot of that round.
//
// Port core (direction d, link l) — steps 0 .. G-2; final core (d, l) — step G-1 (the own block, MRS_FINAL below):
//   gather_strip       per (step t, half column c of my link: c = l, l + L, ...): the column's unit from every grid row
//                      (10 x 4 tiles) of the grid column that computed it, each once its progress flag covers the round.
//                      Links split the half's columns (not its rows): the four final cores then store four different
//                      output columns, i.e. four different DRAM banks, at a time.
//   landed_strip       steps >= 1: the strip upstream sent at its step t - 1 has landed in my landed CB (the fabric
//                      writes it there: L1 landing, no DRAM); once the arrival counter covers it, push it.
//   Every strip goes to compute through cb_own_strip: step 0 (chain start) is copied to the sender, later steps added.
//
// Raw NoC for the gather: no kernel_lib helper covers a many-to-one gather with per-producer
// readiness (kernel_lib/mcast covers one-to-many only; kernel_lib/ccl/ccl_helpers_dataflow.hpp covers fabric sends).
// Raw NoC for the band's multicast payload (the Mcast channel keeps its counter: send_signal() / receive()): the
// helper's Counter-mode send() issues every 16 KB burst as an unlinked multicast, one path reservation each (an atomic
// cannot end a linked chain), and cannot start a block before all of it has landed. Here each band row is one chain
// (bursts linked, the last one unlinked, then a write barrier before the counter atomic). Measured (Perf 1,
// a_band_fill): the row multicast alone 7.1 -> 4.9 us per 256 KB K block; the op 230.0 -> 226.4 us (fastest chip).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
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

// Ablation switches (measurement only, /perf-measure; MRS_ABLATE in the host environment): each stubs one payload and
// keeps its synchronization (CB pushes, counters, flags, barriers, loop trip counts). The output is garbage.
#if defined(MRS_ABL_A_DRAM)
constexpr bool kAblADram = true;
#else
constexpr bool kAblADram = false;
#endif
#if defined(MRS_ABL_A_MCAST)
constexpr bool kAblAMcast = true;
#else
constexpr bool kAblAMcast = false;
#endif
#if defined(MRS_ABL_GATHER)
constexpr bool kAblGather = true;
#else
constexpr bool kAblGather = false;
#endif

#ifndef MRS_PORT

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_act_band = get_compile_time_arg_val(0);
    constexpr uint32_t cb_partial_out = get_compile_time_arg_val(1);
    constexpr uint32_t m_band = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr uint32_t KB = get_compile_time_arg_val(4);
    constexpr uint32_t final_first_idx = get_compile_time_arg_val(5);  // first transport index of the own block
    constexpr uint32_t unit_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(7);
    constexpr uint32_t Ht = get_compile_time_arg_val(8);
    constexpr uint32_t num_links = get_compile_time_arg_val(9);
    constexpr uint32_t num_banks = get_compile_time_arg_val(10);
    constexpr uint32_t wave = get_compile_time_arg_val(11);  // round-0 wave: rounds 0..R-1 consume the band once
    constexpr auto a_args = TensorAccessorArgs<12>();
    // A K block row's pages p0 .. p0 + KB - 1 (p0 % num_banks == 0) hold, in bank m, the run k = m, m + B, m + 2B, ..
    // at consecutive bank addresses: one read per bank run. Inside each K block, position run * m + q holds
    // k = m + B q, for A here and for W in the writer (the same permutation of K, so the sum is unchanged).
    constexpr uint32_t run = (KB % num_banks == 0 && Kt % num_banks == 0) ? KB / num_banks : 0;
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("act_ct_offset"),
        get_named_compile_time_arg_val("act_rt_offset")>();

    constexpr uint32_t band_tiles = m_band * Kt;
    constexpr uint32_t kblock_tiles = m_band * KB;
    constexpr uint32_t num_kblocks = Kt / KB;
    static_assert(Kt % KB == 0, "K blocks tile K");

    size_t a = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(a++);
    const uint32_t band_row0 = get_arg_val<uint32_t>(a++);  // first tile row of my band
    const uint32_t rounds = get_arg_val<uint32_t>(a++);
    const uint32_t col_j = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_slot = get_arg_val<uint32_t>(a++);
    // my last round: its transport index and output tiles (a row piece of an extra unit, or the plain unit)
    const uint32_t last_idx = get_arg_val<uint32_t>(a++);
    const uint32_t last_tiles = get_arg_val<uint32_t>(a++);
    // flag targets: [0 .. 2L) ports (d * L + l), [2L .. 4L) final cores, each as (x, y)
    uint64_t target[4 * num_links];
    for (uint32_t k = 0; k < 4 * num_links; ++k) {
        const uint32_t x = get_arg_val<uint32_t>(a++);
        const uint32_t y = get_arg_val<uint32_t>(a++);
        target[k] = get_noc_addr(x, y, flag_addr + 4 * flag_slot);
    }
    // my grid row's rectangle (NoC0 routing order) and its receiver count (the sender is inside and excluded)
    const uint32_t mc_sx = get_arg_val<uint32_t>(a++);
    const uint32_t mc_sy = get_arg_val<uint32_t>(a++);
    const uint32_t mc_ex = get_arg_val<uint32_t>(a++);
    const uint32_t mc_ey = get_arg_val<uint32_t>(a++);
    const uint32_t mc_dests = get_arg_val<uint32_t>(a++);

    const uint32_t tile_bytes = get_tile_size(cb_act_band);
    const auto act = TensorAccessor(a_args, a_addr, tile_bytes);
    Noc noc;

    // ---- load_band (round 0) ----
    // The row's sender reads the band K block by K block (layout [K block][row][k]: block b is contiguous, band row r
    // of it too), one read transaction id per band row, and multicasts each band row along the row as soon as it has
    // landed; block b + 1 is issued when the last row of block b has landed. Every block has its own slot in the
    // resident band, so there is no handshake; the counter says how many blocks have landed, in order, and each block
    // is pushed to compute as it lands (round 0 starts after the first block).
    cb_reserve_back(cb_act_band, band_tiles);
    const uint32_t band_l1 = get_write_ptr(cb_act_band);
    if (mc.can_send()) {
        MaybeDeviceZoneScope("MM-A-BAND-SEND");
        auto sender = mc.sender(noc);
        // read transaction ids: one per band row (rows grouped when m_band > 7), two K blocks in flight at most
        constexpr uint32_t row_groups = m_band < 7 ? m_band : 7;
        static_assert(2 * row_groups <= NOC_MAX_TRANSACTION_ID, "two K blocks of row-group transaction ids");
        auto row_trid = [&](uint32_t b, uint32_t r) -> uint32_t {
            return 1 + (b & 1) * row_groups + (r * row_groups) / m_band;
        };
        auto read_kblock = [&](uint32_t b) {
            if constexpr (kAblADram) {
                return;
            }
            const uint32_t dst = band_l1 + b * kblock_tiles * tile_bytes;
            for (uint32_t row = 0; row < m_band; ++row) {
                noc_async_read_set_trid(row_trid(b, row));
                const uint32_t page0 = (band_row0 + row) * Kt + b * KB;
                if constexpr (run > 0) {
                    for (uint32_t m = 0; m < num_banks; ++m) {
                        noc_async_read(act.get_noc_addr(page0 + m), dst + (row * KB + run * m) * tile_bytes, run * tile_bytes);
                    }
                } else {
                    for (uint32_t kk = 0; kk < KB; ++kk) {
                        noc_async_read_page(page0 + kk, act, dst + (row * KB + kk) * tile_bytes);
                    }
                }
            }
            noc_async_read_set_trid(0);  // the read command buffer's id outlives the kernel: leave the default
        };
        // one linked chain: bursts linked, the last one unlinked (it ends the chain before the counter atomic)
        auto mcast_row = [&](uint32_t src, uint32_t size) {
            uint32_t off = 0;
            for (; size - off > NOC_MAX_BURST_SIZE; off += NOC_MAX_BURST_SIZE) {
                noc_async_write_multicast<NOC_MAX_BURST_SIZE>(
                    src + off, get_noc_multicast_addr(mc_sx, mc_sy, mc_ex, mc_ey, src + off), NOC_MAX_BURST_SIZE,
                    mc_dests, /*linked=*/true);
            }
            noc_async_write_multicast<NOC_MAX_BURST_SIZE>(
                src + off, get_noc_multicast_addr(mc_sx, mc_sy, mc_ex, mc_ey, src + off), size - off, mc_dests,
                /*linked=*/false);
        };
        const uint32_t row_bytes = KB * tile_bytes;
        {
            MaybeDeviceZoneScope("MM-A-RD-ISSUE");
            read_kblock(0);
        }
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            const uint32_t src = band_l1 + b * kblock_tiles * tile_bytes;
            for (uint32_t r = 0; r < m_band; ++r) {
                {
                    MaybeDeviceZoneScope("MM-A-RD-BARRIER");
                    noc_async_read_barrier_with_trid(row_trid(b, r));
                }
                if (r + 1 == m_band && b + 1 < num_kblocks) {
                    MaybeDeviceZoneScope("MM-A-RD-ISSUE");
                    read_kblock(b + 1);
                }
                MaybeDeviceZoneScope("MM-A-MCAST");
                mcast_row(src + r * row_bytes, kAblAMcast ? 64u : row_bytes);
            }
            {
                MaybeDeviceZoneScope("MM-A-MCAST");
                noc_async_write_barrier();  // every receiver acked block b
                sender.send_signal();       // counter + 1 on every receiver (waits its acks)
            }
            cb_push_back(cb_act_band, kblock_tiles);
        }
    } else {
        MaybeDeviceZoneScope("MM-A-BAND-RECV");
        auto receiver = mc.receiver(noc);
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            {
                MaybeDeviceZoneScope("MM-A-RECV-WAIT");
                receiver.receive(b);  // counter >= b + 1: K block b has landed
            }
            cb_push_back(cb_act_band, kblock_tiles);
        }
    }

    // ---- rounds: re-push the resident band, signal the previous round's unit ----
    // Relay steps go to the port of the unit's (direction, link), the own block (last step) to that final core.
    auto signal_unit = [&](uint32_t r) {
        const bool last = r + 1 == rounds;
        const uint32_t tiles = last ? last_tiles : unit_tiles;
        {
            MaybeDeviceZoneScope("MM-RD-WAIT-ROUND");  // ends when round r's output is packed
            cb_wait_front(cb_partial_out, tiles);
        }
        const uint32_t idx = last ? last_idx : r * mm_cols + col_j;
        const uint32_t d = idx & 1;  // the column unit's direction (transport list interleaves E, W)
        const uint32_t c = (idx % (2 * Ht)) >> 1;
        const uint32_t k = d * num_links + c % num_links + (idx >= final_first_idx ? 2 * num_links : 0);
        noc_inline_dw_write(target[k], r + 1);
        cb_pop_front(cb_partial_out, tiles);  // capacity holds every round: the data stays until the call ends
    };
    // Round-0 wave (same R as compute): rounds 0..R-1 consume the band once, K-outer, as it lands; the band is
    // re-pushed for rounds R.. only.
    const uint32_t R = (wave > 1 && num_kblocks > 1) ? (rounds < wave ? rounds : wave) : 1;
    for (uint32_t r = 1; r < rounds; ++r) {
        if (r >= R) {
            for (uint32_t b = 0; b < num_kblocks; ++b) {
                cb_reserve_back(cb_act_band, kblock_tiles);
                cb_push_back(cb_act_band, kblock_tiles);
            }
        }
        signal_unit(r - 1);
    }
    signal_unit(rounds - 1);
    noc_async_write_barrier();
}

#elif defined(MRS_FINAL)  // MRS_PORT, final core

// Final core (d, l), step G-1: the port path's strips, flags and arrival counter, reordered for the tail (the last
// round's units land ~8 us before the op ends; the final cores are store-bound in rounds 15-17):
//   landed        the upstream port's fabric writes land every strip of the call in its own slot of my landed CB (all
//                 strips resident, no reuse: the sender needs no credit). Strip cc sits in slot cc: wait for its
//                 arrival increment, push it.
//   stream        each grid row's unit is read under its own transaction id and pushed (4 tiles) as soon as it lands:
//                 the add (PerBlockSize) and the store (chunks) start on the first unit, not on the whole strip.
// Raw NoC transaction ids: no dataflow helper exposes per-transfer completion of a many-to-one gather.
void kernel_main() {
    constexpr uint32_t cb_own_strip = get_compile_time_arg_val(0);
    constexpr uint32_t cb_landed_strip = get_compile_time_arg_val(1);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t unit_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t mm_rows = get_compile_time_arg_val(4);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(5);
    constexpr uint32_t Ht = get_compile_time_arg_val(6);
    constexpr uint32_t inc_every = get_compile_time_arg_val(8);
    constexpr uint32_t num_links = get_compile_time_arg_val(9);
    // Last-round balance: transport indices >= split_first are computed in `pieces` row pieces, piece p of extra unit
    // e = idx - split_first by grid column e + p * split_extra in the unit's round (rows [p m / S, (p + 1) m / S)).
    constexpr uint32_t split_first = get_compile_time_arg_val(10);
    constexpr uint32_t split_extra = get_compile_time_arg_val(11);
    constexpr uint32_t pieces = get_compile_time_arg_val(12);
    constexpr uint32_t m_band = get_compile_time_arg_val(13);
    constexpr uint32_t strips_per_step = Ht / num_links;
    constexpr uint8_t gather_noc = 1;  // L1 -> L1 unit reads arrive along my own row (op_design: shared spare column)
    static_assert(strip_tiles == mm_rows * unit_tiles && Ht % num_links == 0);

    size_t a = 0;
    const uint32_t partial_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t d = get_arg_val<uint32_t>(a++);
    const uint32_t l = get_arg_val<uint32_t>(a++);
    const uint32_t t = get_arg_val<uint32_t>(a++);  // G - 1
    a++;                                             // t_end
    a++;                                             // stream_base
    uint32_t mm_x[mm_cols], mm_y[mm_rows];
    for (uint32_t j = 0; j < mm_cols; ++j) {
        mm_x[j] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t q = 0; q < mm_rows; ++q) {
        mm_y[q] = get_arg_val<uint32_t>(a++);
    }

    const uint32_t tile_bytes = get_tile_size(cb_own_strip);
    const uint32_t unit_bytes = unit_tiles * tile_bytes;
    constexpr uint32_t row_tiles = unit_tiles / m_band;  // tiles per band row of a unit (COL_UNIT)
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);

    for (uint32_t cc = 0; cc < strips_per_step; ++cc) {
        // ---- gather_strip: the whole column, one transaction id per grid row ----
        const uint32_t c = cc * num_links + l;
        const uint32_t idx = 2 * Ht * t + 2 * c + d;
        const uint32_t j = idx % mm_cols;
        const uint32_t r = idx / mm_cols;
        cb_reserve_back(cb_own_strip, strip_tiles);
        const uint32_t own_l1 = get_write_ptr(cb_own_strip);
        {
            MaybeDeviceZoneScope("PORT-RD-WAIT-UNIT");
            for (uint32_t q = 0; q < mm_rows; ++q) {
                noc_async_read_set_trid(1 + q % 15, gather_noc);
                if (idx < split_first) {
                    noc_semaphore_wait_min(flags + q * mm_cols + j, r + 1);
                    if constexpr (!kAblGather) {
                        noc_async_read(
                            get_noc_addr(mm_x[j], mm_y[q], partial_addr + r * unit_bytes, gather_noc),
                            own_l1 + q * unit_bytes,
                            unit_bytes,
                            gather_noc);
                    }
                    continue;
                }
                // a split unit (j = e, r = its round): piece p's rows from column e + p * split_extra, same slot
                for (uint32_t pc = 0; pc < pieces; ++pc) {
                    const uint32_t jp = j + pc * split_extra;
                    const uint32_t t0 = (pc * m_band) / pieces * row_tiles;
                    const uint32_t t1 = ((pc + 1) * m_band) / pieces * row_tiles;
                    noc_semaphore_wait_min(flags + q * mm_cols + jp, r + 1);
                    if constexpr (!kAblGather) {
                        noc_async_read(
                            get_noc_addr(mm_x[jp], mm_y[q], partial_addr + r * unit_bytes, gather_noc),
                            own_l1 + q * unit_bytes + t0 * tile_bytes,
                            (t1 - t0) * tile_bytes,
                            gather_noc);
                    }
                }
            }
        }
        // ---- landed_strip: slot cc of my landed CB (normally long landed); push it before the first unit ----
        {
            MaybeDeviceZoneScope("PORT-RD-WAIT-LANDED");
            noc_semaphore_wait_min(arrived, cc / inc_every + 1);
        }
        cb_reserve_back(cb_landed_strip, strip_tiles);
        cb_push_back(cb_landed_strip, strip_tiles);
        {
            MaybeDeviceZoneScope("PORT-RD-BARRIER");
            for (uint32_t q = 0; q < mm_rows; ++q) {
                noc_async_read_barrier_with_trid(1 + q % 15, gather_noc);
                cb_push_back(cb_own_strip, unit_tiles);
            }
        }
    }
    noc_async_read_set_trid(0, gather_noc);
}

#else  // MRS_PORT, port core

void kernel_main() {
    constexpr uint32_t cb_own_strip = get_compile_time_arg_val(0);
    constexpr uint32_t cb_landed_strip = get_compile_time_arg_val(1);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t unit_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t mm_rows = get_compile_time_arg_val(4);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(5);
    constexpr uint32_t Ht = get_compile_time_arg_val(6);
    constexpr uint32_t inc_every = get_compile_time_arg_val(8);
    constexpr uint32_t num_links = get_compile_time_arg_val(9);
    // Last-round balance (see the final core's path): split units and their row pieces.
    constexpr uint32_t split_first = get_compile_time_arg_val(10);
    constexpr uint32_t split_extra = get_compile_time_arg_val(11);
    constexpr uint32_t pieces = get_compile_time_arg_val(12);
    constexpr uint32_t m_band = get_compile_time_arg_val(13);
    constexpr uint32_t strips_per_step = Ht / num_links;  // link l owns the half columns c = l, l + L, ...
    static_assert(strip_tiles == mm_rows * unit_tiles && Ht % num_links == 0);

    size_t a = 0;
    const uint32_t partial_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t d = get_arg_val<uint32_t>(a++);
    const uint32_t l = get_arg_val<uint32_t>(a++);
    const uint32_t t_first = get_arg_val<uint32_t>(a++);  // ports: steps 0 .. G-2; final cores: step G-1
    const uint32_t t_end = get_arg_val<uint32_t>(a++);
    const uint32_t stream_base = get_arg_val<uint32_t>(a++);  // first landed strip counted on my arrival counter
    uint32_t mm_x[mm_cols], mm_y[mm_rows];
    for (uint32_t j = 0; j < mm_cols; ++j) {
        mm_x[j] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t q = 0; q < mm_rows; ++q) {
        mm_y[q] = get_arg_val<uint32_t>(a++);
    }

    const uint32_t tile_bytes = get_tile_size(cb_own_strip);
    const uint32_t unit_bytes = unit_tiles * tile_bytes;
    constexpr uint32_t row_tiles = unit_tiles / m_band;  // tiles per band row of a unit (COL_UNIT)
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);

    for (uint32_t t = t_first; t < t_end; ++t) {
        for (uint32_t cc = 0; cc < strips_per_step; ++cc) {
            // ---- gather_strip: the whole column (every grid row's unit) ----
            const uint32_t c = cc * num_links + l;
            const uint32_t idx = 2 * Ht * t + 2 * c + d;  // position of (t, c, d) in the transport list
            const uint32_t j = idx % mm_cols;
            const uint32_t r = idx / mm_cols;
            cb_reserve_back(cb_own_strip, strip_tiles);
            const uint32_t own_l1 = get_write_ptr(cb_own_strip);
            {
                MaybeDeviceZoneScope("PORT-RD-WAIT-UNIT");
                for (uint32_t q = 0; q < mm_rows; ++q) {
                    const uint32_t np = idx < split_first ? 1 : pieces;  // a split unit: its row pieces
                    for (uint32_t pc = 0; pc < np; ++pc) {
                        const uint32_t jp = j + pc * split_extra;
                        const uint32_t t0 = (pc * m_band) / np * row_tiles;
                        const uint32_t t1 = ((pc + 1) * m_band) / np * row_tiles;
                        noc_semaphore_wait_min(flags + q * mm_cols + jp, r + 1);
                        if constexpr (!kAblGather) {
                            noc_async_read(
                                get_noc_addr(mm_x[jp], mm_y[q], partial_addr + r * unit_bytes),
                                own_l1 + q * unit_bytes + t0 * tile_bytes,
                                (t1 - t0) * tile_bytes);
                        }
                    }
                }
            }
            // ---- landed_strip: already in the next slot of my landed ring (the sender waited for its credit) ----
            if (t > 0) {
                const uint32_t g = (t - 1) * strips_per_step + cc;
                {
                    MaybeDeviceZoneScope("PORT-RD-WAIT-LANDED");
                    noc_semaphore_wait_min(arrived, (g - stream_base) / inc_every + 1);
                }
                cb_reserve_back(cb_landed_strip, strip_tiles);
            }
            {
                MaybeDeviceZoneScope("PORT-RD-BARRIER");
                noc_async_read_barrier();
            }
            cb_push_back(cb_own_strip, strip_tiles);
            if (t > 0) {
                cb_push_back(cb_landed_strip, strip_tiles);
            }
        }
    }
}

#endif  // MRS_PORT
