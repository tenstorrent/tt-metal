// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (RISCV_1, NoC0). Two roles, selected by the MRS_PORT define.
//
// Matmul core (grid row i, grid column j):
//   load_band   round 0: my band of A (m_band x Kt tiles) arrives K block by K block: the first core of my grid row
//               reads each block from DRAM and multicasts it along the row (kernel_lib Mcast, fixed sender, flag
//               signal carrying the count of blocks sent, no handshake: every block lands in its own slot of the
//               resident band).
//   re-push     rounds >= 1: the band stays resident. cb_act_band holds exactly the band, so pushing a K block again
//               without writing it hands the same tiles to compute (the ring wraps onto the same L1).
//   signal_unit after the round's 4x1 output is packed: write (round + 1) into my progress flag on the port that owns
//               the unit (direction of the column unit, link of my grid row). The port reads the unit from my
//               cb_partial_out slot (an the first circular buffer of these cores, so at the ports' first buffer's
//               address) once the flag covers it.
//
// Port core (direction d, link l) — steps 0 .. G-2; final core (d, l) — step G-1 (the own block), same code:
//   gather_strip       per (step t, half column c of my link: c = l, l + L, ...): the column's unit from every grid row
//                      (10 x 4 tiles) of the grid column that computed it, each once its progress flag covers the
//                      round. Links split the half's columns (not its rows): the four final cores then store four
//                      different output columns, i.e. four different DRAM banks, at a time.
//   load_landed_strip  steps >= 1: the strip upstream sent at its step t - 1, once the arrival counter covers it. L1
//                      landing (MRS_L1_LAND): cb_landed_strip holds every landed strip of the call and the upstream
//                      port wrote the strip at its write slot (landed strip g of the call at slot g), so this is a
//                      reserve + push, no copy. DRAM landing: read from my landing pages into cb_landed_strip. With the
//                      L1 landing the own-block stream (final core, step G-1) is counted per packet: the own strip is
//                      pushed first, then each landed packet as it arrives, so the final add starts on the first
//                      packet.
//   Step 0 (chain start) goes straight to the sender (cb_pass_strip); later steps go to compute (add).
//   rearm              after my last flag and arrival wait (every write into my flags and counter of this call has
//                      landed): decrement my arrival counter by what it received, zero my progress flags. Done here,
//                      not by the writer, so a final core's rearm is off the store tail.
//
// Raw NoC for the gather and the landed reads: no kernel_lib helper covers a many-to-one gather with per-producer
// readiness (kernel_lib/mcast covers one-to-many only; kernel_lib/ccl/ccl_helpers_dataflow.hpp covers fabric sends).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_args.hpp"

namespace mrs_args = matmul_reduce_scatter;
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
    constexpr auto a_args = TensorAccessorArgs<11>();
    // A K block row's pages p0 + s, p0 + s + B, p0 + s + 2B, .. (B = num_banks, any p0) sit in one bank at consecutive
    // addresses: one read per bank run s = 0 .. min(B, KB) - 1, of KB / B tiles (+1 for s < KB % B). Inside each K
    // block, run s lands at position prefix(s) + q and holds k = s + B q, for A here and for W in the writer (the same
    // permutation of K, so the sum is unchanged). Measured on deepseek_v3_q_a_proj (KB 28: runs of 4 / 3 tiles instead
    // of 28 one-tile reads per row): the band lands ~1 us earlier and the op is 0.9 us faster — the A reads hold the
    // DRAM banks shorter while the W column reads share them.
    constexpr uint32_t run_full = KB / num_banks;
    constexpr uint32_t run_rem = KB % num_banks;
    constexpr uint32_t num_runs = KB < num_banks ? KB : num_banks;
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();

    constexpr uint32_t band_tiles = m_band * Kt;
    constexpr uint32_t kblock_tiles = m_band * KB;
    constexpr uint32_t num_kblocks = Kt / KB;
    static_assert(Kt % KB == 0, "K blocks tile K");

    const uint32_t a_addr = get_common_arg_val<uint32_t>(mrs_args::strip_mm_reader_common::A_ADDR);
    const uint32_t flag_addr = get_common_arg_val<uint32_t>(mrs_args::strip_mm_reader_common::FLAG_ADDR);
    const uint32_t band_word = get_arg_val<uint32_t>(mrs_args::strip_mm_reader_rt::BAND);
    const uint32_t band_row0 = band_word & 0xFFFF;  // first tile row of my band
    const uint32_t rounds = band_word >> 16;
    const uint32_t col_word = get_arg_val<uint32_t>(mrs_args::strip_mm_reader_rt::COL);
    const uint32_t col_j = col_word & 0xFFFF;
    const uint32_t flag_slot = col_word >> 16;
    size_t a = mrs_args::strip_mm_reader_common::TARGETS;
    // flag targets: [0 .. 2L) ports (d * L + l), [2L .. 4L) final cores, each as (x, y)
    uint64_t target[4 * num_links];
    for (uint32_t k = 0; k < 4 * num_links; ++k) {
        const uint32_t x = get_common_arg_val<uint32_t>(a++);
        const uint32_t y = get_common_arg_val<uint32_t>(a++);
        target[k] = get_noc_addr(x, y, flag_addr + 4 * flag_slot);
    }

    const uint32_t tile_bytes = get_tile_size(cb_act_band);
    const auto act = TensorAccessor(a_args, a_addr, tile_bytes);
    Noc noc;

    // ---- load_band (round 0) ----
    // The row's first core reads the band K block by K block (layout [K block][row][k]: block b is contiguous) and
    // multicasts each block along the row as soon as it is read, reading block b + 1 while block b goes out. Every
    // block has its own slot in the resident band, so there is no handshake; the flag says how many blocks have
    // landed, in order, and each block is pushed to compute as it lands (round 0 starts after the first block).
    // Flag readiness makes each block ONE linked multicast: its 16 KB bursts share one path reservation and the flag
    // write (value b + 1) closes the sequence on the same path, so it lands after the payload; no write barrier and no
    // atomic per block. Measured on deepseek_v3_q_a_proj: a block's row multicast ~4 / 3.4 us unlinked (Counter) ->
    // ~1.9 / 1.5 us, the band lands ~2.3 us earlier, the op is ~1.4 us faster. Receivers wait flag >= b + 1 without
    // clearing it (the semaphore is re-initialized at every launch). No unicast may be submitted on this NoC while a
    // linked sequence is open: block b + 1's reads are issued after block b - 1's writes have flushed and before
    // block b's multicast, and every block's writes flush before the next NoC command.
    cb_reserve_back(cb_act_band, band_tiles);
    const uint32_t band_l1 = get_write_ptr(cb_act_band);
    auto read_kblock = [&](uint32_t b) {
#ifdef ABL_NO_A_READ
        return;
#endif
        const uint32_t dst = band_l1 + b * kblock_tiles * tile_bytes;
        for (uint32_t row = 0; row < m_band; ++row) {
            const uint32_t page0 = (band_row0 + row) * Kt + b * KB;
            for (uint32_t s = 0; s < num_runs; ++s) {
                const uint32_t pos = s * run_full + (s < run_rem ? s : run_rem);  // prefix(s)
                const uint32_t n = run_full + (s < run_rem ? 1 : 0);
                noc_async_read(act.get_noc_addr(page0 + s), dst + (row * KB + pos) * tile_bytes, n * tile_bytes);
            }
        }
    };
    if (mc.can_send()) {
        MaybeDeviceZoneScope("MM-A-BAND-SEND");
        auto sender = mc.sender(noc);
        read_kblock(0);
        noc_async_read_barrier();
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            if (b + 1 < num_kblocks) {
                read_kblock(b + 1);
            }
            const uint32_t src = band_l1 + b * kblock_tiles * tile_bytes;
            // CallerManaged: the band's slots are never rewritten, and the flush below keeps the flag cell (the flag
            // write's source) until the NoC has read it.
#ifdef ABL_NO_A_MCAST
            sender.send<SourceL1Guard::CallerManaged>(src, src, 32, b + 1);
#else
            sender.send<SourceL1Guard::CallerManaged>(src, src, kblock_tiles * tile_bytes, b + 1);
#endif
            cb_push_back(cb_act_band, kblock_tiles);
            // Block b's linked sequence has left L1: reads, the next flag and any later unicast (signal_unit) may
            // follow.
            noc_async_writes_flushed();
            if (b + 1 < num_kblocks) {
                noc_async_read_barrier();
            }
        }
    } else {
        MaybeDeviceZoneScope("MM-A-BAND-RECV");
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            mc.observe_signal(b + 1);  // flag >= b + 1: K block b has landed
            cb_push_back(cb_act_band, kblock_tiles);
        }
    }

    // ---- rounds: re-push the resident band, signal the previous round's unit ----
    // Relay steps go to the port of the unit's (direction, link), the own block (last step) to that final core.
    auto signal_unit = [&](uint32_t r) {
        cb_wait_front(cb_partial_out, unit_tiles);
        const uint32_t idx = r * mm_cols + col_j;
        const uint32_t d = idx & 1;  // the column unit's direction (transport list interleaves E, W)
        const uint32_t c = (idx % (2 * Ht)) >> 1;
        const uint32_t k = d * num_links + c % num_links + (idx >= final_first_idx ? 2 * num_links : 0);
        noc_inline_dw_write(target[k], r + 1);
        cb_pop_front(cb_partial_out, unit_tiles);  // capacity holds every round: the data stays until the call ends
    };
    for (uint32_t r = 1; r < rounds; ++r) {
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            cb_reserve_back(cb_act_band, kblock_tiles);
            cb_push_back(cb_act_band, kblock_tiles);
        }
        signal_unit(r - 1);
    }
    signal_unit(rounds - 1);
    noc_async_write_barrier();
}

#else  // MRS_PORT

void kernel_main() {
    constexpr uint32_t cb_own_strip = get_compile_time_arg_val(0);
    constexpr uint32_t cb_landed_strip = get_compile_time_arg_val(1);
    constexpr uint32_t cb_pass_strip = get_compile_time_arg_val(2);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t unit_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t mm_rows = get_compile_time_arg_val(5);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(6);
    constexpr uint32_t Ht = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t packets_per_strip = get_compile_time_arg_val(9);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(10);
    constexpr uint32_t inc_every = get_compile_time_arg_val(11);
    constexpr uint32_t land_page_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t num_links = get_compile_time_arg_val(13);
    constexpr uint32_t num_flags = get_compile_time_arg_val(14);
    constexpr uint32_t strips_per_step = Ht / num_links;  // link l owns the half columns c = l, l + L, ...
    static_assert(strip_tiles == mm_rows * unit_tiles && Ht % num_links == 0);

    // cb_partial_out on the matmul cores and cb_landed_strip here are each their cores' first circular buffer, so both
    // start at the same L1 address (nothing pushed yet: the write pointer is the buffer's start).
    const uint32_t partial_addr = get_write_ptr(cb_landed_strip);
    const uint32_t flag_addr = get_common_arg_val<uint32_t>(mrs_args::strip_port_reader_common::FLAG_ADDR);
    const uint32_t arrival_addr = get_common_arg_val<uint32_t>(mrs_args::strip_port_reader_common::ARRIVAL_ADDR);
    size_t a = mrs_args::strip_port_reader_rt::LAND_BASE;
    const uint32_t land_base = get_arg_val<uint32_t>(a++);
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
#ifndef MRS_L1_LAND
    constexpr auto land_args = TensorAccessorArgs<15>();
    const uint32_t landing_addr = get_common_arg_val<uint32_t>(mrs_args::strip_port_reader_common::LANDING_ADDR);
    const auto landing = TensorAccessor(land_args, landing_addr, land_page_bytes);
#else
    (void)land_base;
#endif
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);

    for (uint32_t t = t_first; t < t_end; ++t) {
        const uint32_t cb_own = t == 0 ? cb_pass_strip : cb_own_strip;
        for (uint32_t cc = 0; cc < strips_per_step; ++cc) {
            // ---- gather_strip: the whole column (every grid row's unit) ----
            const uint32_t c = cc * num_links + l;
            const uint32_t idx = 2 * Ht * t + 2 * c + d;  // position of (t, c, d) in the transport list
            const uint32_t j = idx % mm_cols;
            const uint32_t r = idx / mm_cols;
            cb_reserve_back(cb_own, strip_tiles);
            const uint32_t own_l1 = get_write_ptr(cb_own);
            {
                MaybeDeviceZoneScope("PORT-RD-WAIT-UNIT");
                for (uint32_t q = 0; q < mm_rows; ++q) {
                    noc_semaphore_wait_min(flags + q * mm_cols + j, r + 1);
#ifdef ABL_NO_GATHER
                    continue;
#endif
                    noc_async_read(
                        get_noc_addr(mm_x[j], mm_y[q], partial_addr + r * unit_bytes),
                        own_l1 + q * unit_bytes,
                        unit_bytes);
                }
            }
            // ---- load_landed_strip ----
#ifdef MRS_L1_LAND
            if (t == G - 1) {  // own-block stream: one arrival per packet
                const uint32_t gl = (t - 1) * strips_per_step + cc - stream_base;
                noc_async_read_barrier();
                cb_push_back(cb_own, strip_tiles);
                for (uint32_t q = 0; q < packets_per_strip; ++q) {
                    const uint32_t first = q * packet_tiles;
                    const uint32_t n = strip_tiles - first < packet_tiles ? strip_tiles - first : packet_tiles;
#ifndef ABL_NO_FABRIC
                    {
                        MaybeDeviceZoneScope("PORT-RD-WAIT-LANDED");
                        noc_semaphore_wait_min(arrived, gl * packets_per_strip + q + 1);
                    }
#endif
                    cb_reserve_back(cb_landed_strip, n);
                    cb_push_back(cb_landed_strip, n);
                }
                continue;
            }
#endif
            if (t > 0) {
                const uint32_t g = (t - 1) * strips_per_step + cc;
#ifndef ABL_NO_FABRIC
                {
                    MaybeDeviceZoneScope("PORT-RD-WAIT-LANDED");
                    noc_semaphore_wait_min(arrived, (g - stream_base) / inc_every + 1);
                }
#endif
                cb_reserve_back(cb_landed_strip, strip_tiles);
#ifndef MRS_L1_LAND
                const uint32_t land_l1 = get_write_ptr(cb_landed_strip);
#ifdef ABL_NO_FABRIC
                if (false)
#endif
                    for (uint32_t q = 0; q < packets_per_strip; ++q) {
                        const uint32_t first = q * packet_tiles;
                        const uint32_t n = strip_tiles - first < packet_tiles ? strip_tiles - first : packet_tiles;
                        noc_async_read(
                            landing.get_noc_addr(land_base + g * packets_per_strip + q),
                            land_l1 + first * tile_bytes,
                            n * tile_bytes);
                    }
#endif
            }
            noc_async_read_barrier();
            cb_push_back(cb_own, strip_tiles);
            if (t > 0) {
                cb_push_back(cb_landed_strip, strip_tiles);
            }
        }
    }

    // ---- rearm: every flag and arrival of this call was waited for above ----
    {
        MaybeDeviceZoneScope("PORT-RD-REARM");
#ifndef ABL_NO_FABRIC
        const uint32_t landed_strips = (t_end - (t_first > 0 ? t_first : 1)) * strips_per_step;
#ifdef MRS_L1_LAND
        const uint32_t total_incs =
            t_first == G - 1 ? landed_strips * packets_per_strip : (landed_strips + inc_every - 1) / inc_every;
#else
        const uint32_t total_incs = (landed_strips + inc_every - 1) / inc_every;
#endif
        if (total_incs > 0) {
            noc_semaphore_wait_min(arrived, total_incs);
            noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - total_incs);
            noc_async_atomic_barrier();
        }
#endif
        for (uint32_t i = 0; i < num_flags; ++i) {
            flags[i] = 0;
        }
    }
}

#endif  // MRS_PORT
