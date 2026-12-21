// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (RISCV_1, NoC0). Two roles, selected by the MRS_PORT define.
//
// Matmul core (grid row i, grid column j):
//   load_band   round 0: my band of A (m_band x Kt tiles) arrives one part (one row of one K block) at a time: one
//               core of my grid row reads each part from DRAM and multicasts it along the row (kernel_lib Mcast, fixed
//               sender, flag signal carrying the part count, no handshake: every part lands in its own slot of the
//               resident band).
//   re-push     rounds >= 1: the band stays resident. cb_act_band holds exactly the band, so pushing a K block again
//               without writing it hands the same tiles to compute (the ring wraps onto the same L1).
//   signal_unit after the round's 4x1 output is packed: write (round + 1) into my progress flag on the port that owns
//               the unit (direction of the column unit, link of my grid row). The port reads the unit from my
//               cb_partial_out slot (an L1 tensor: its address is known on the host) once the flag covers it.
//   own_units   my own-block units (the last n_own rounds, step G-1). When an own round is packed and the final core
//               of its strip has already set my landed flag for that round: copy the unit to cb_own_unit, read its
//               landed partial sum (unit_tiles tiles of the strip: L1 landing, from the final core's L1, the flag's
//               value being the strip's address there; DRAM landing, from the landing pages) to cb_landed_unit, and tell
//               compute (cb_cmd = 1) to add it after its next matmul round; otherwise cb_cmd = 0 and the unit is read
//               after the rounds, in round order, as each lands. The writer stores each sum: the own block's add +
//               store is spread over the matmul cores and over the own rounds, not chained on 4 final cores.
//
// Port core (direction d, link l) — steps 0 .. G-2; final core (d, l) — step G-1 (the own block), same code:
//   gather_strip       per (step t, half column c of my link: c = l, l + L, ...): the column's unit from every grid row
//                      (10 x 4 tiles) of the grid column that computed it, each once its progress flag covers the round.
//                      Links split the half's columns (not its rows): the four final cores then store four different
//                      output columns, i.e. four different DRAM banks, at a time.
//   landed_strip       steps >= 1: the strip upstream sent at its step t - 1, once the arrival counter covers it.
//                      L1 landing (MRS_L1_LANDING): the upstream port wrote it straight into its slot of my
//                      cb_landed_strip; nothing to read, it is pushed to compute. DRAM landing (the carve-out for
//                      geometries whose whole-call L1 slots do not fit): read back from my landing pages.
//   Step 0 (chain start) goes straight to the sender (cb_pass_strip); later steps go to compute (add).
//   Read-ahead: strip k's reads carry the read transaction id 1 + k % 2 and strip k + 1 is issued before strip k's
//   (per-trid) barrier, whenever its slots, progress flags and arrival count are already there: one strip's read
//   latency overlaps the next strip's issue and transfer (step 1 strip period 2.1-2.3 -> 1.6 us, below the link's).
//
// Raw NoC for the gather and the landed reads: no kernel_lib helper covers a many-to-one gather with per-producer
// readiness (kernel_lib/mcast covers one-to-many only; kernel_lib/ccl/ccl_helpers_dataflow.hpp covers fabric sends).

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
    constexpr uint32_t cb_own_unit = get_compile_time_arg_val(11);
    constexpr uint32_t cb_landed_unit = get_compile_time_arg_val(12);
    constexpr uint32_t G = get_compile_time_arg_val(13);
    constexpr uint32_t packets_per_strip = get_compile_time_arg_val(14);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(15);
    constexpr uint32_t land_page_bytes = get_compile_time_arg_val(16);
    constexpr uint32_t land_pages_per_port = get_compile_time_arg_val(17);
    constexpr uint32_t cb_cmd = get_compile_time_arg_val(18);
    constexpr uint32_t order_off = get_compile_time_arg_val(19);  // order[slot] words in my landed-flag shard
    constexpr uint32_t own_max = get_compile_time_arg_val(20);  // most own-block units on one matmul core
    static_assert(own_max <= 32, "own units are tracked in 32-bit masks");
    constexpr auto a_args = TensorAccessorArgs<21>();
#if !defined(MRS_L1_LANDING)
    constexpr auto land_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
#endif
    constexpr uint32_t strips_per_step = Ht / num_links;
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
    const uint32_t landing_addr = get_arg_val<uint32_t>(a++);  // DRAM landing only (0 with L1 landing)
    const uint32_t lflag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t grid_row = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);  // my own-block units: rounds [rounds - n_own, rounds)
    // flag targets: [0 .. 2L) ports (d * L + l), [2L .. 4L) final cores, each as (x, y)
    uint64_t target[4 * num_links];
    uint32_t fin_x[2 * num_links], fin_y[2 * num_links];  // final core (d, l) at index d * L + l (its L1 landing)
    for (uint32_t k = 0; k < 4 * num_links; ++k) {
        const uint32_t x = get_arg_val<uint32_t>(a++);
        const uint32_t y = get_arg_val<uint32_t>(a++);
        target[k] = get_noc_addr(x, y, flag_addr + 4 * flag_slot);
        if (k >= 2 * num_links) {
            fin_x[k - 2 * num_links] = x;
            fin_y[k - 2 * num_links] = y;
        }
    }

    const uint32_t tile_bytes = get_tile_size(cb_act_band);
    const auto act = TensorAccessor(a_args, a_addr, tile_bytes);
    Noc noc;

    // ---- load_band (round 0) ----
    // The row's sender reads the band one part at a time (part p = row p % m_band of K block p / m_band; layout
    // [K block][row][k]: part p is the contiguous tiles [p KB, (p + 1) KB)) and multicasts each part along the row as
    // soon as it is read, reading part p + 1 while part p goes out. Every part has its own slot in the resident band,
    // so there is no handshake. Flag signal: the payload goes out as one linked multicast (the path stays reserved
    // across its 16 KB packets) followed by the flag, which carries VALID + p; the sender never waits for acks (a
    // Counter send waits for every payload ack before its atomic increment: measured 3.45 us per 112 KB K block vs 1.8
    // with the flag). Receivers observe the flag without clearing it and push K block b once its last part landed
    // (round 0 starts after the first block). The flag starts at its initial value on every launch (program semaphore).
    cb_reserve_back(cb_act_band, band_tiles);
    const uint32_t band_l1 = get_write_ptr(cb_act_band);
    constexpr uint32_t num_parts = num_kblocks * m_band;
    auto read_part = [&](uint32_t p) {
        const uint32_t dst = band_l1 + p * KB * tile_bytes;
        const uint32_t page0 = (band_row0 + p % m_band) * Kt + (p / m_band) * KB;
        if constexpr (run > 0) {
            for (uint32_t m = 0; m < num_banks; ++m) {
                noc_async_read(act.get_noc_addr(page0 + m), dst + run * m * tile_bytes, run * tile_bytes);
            }
        } else {
            for (uint32_t kk = 0; kk < KB; ++kk) {
                noc_async_read_page(page0 + kk, act, dst + kk * tile_bytes);
            }
        }
    };
#if defined(MRS_ABL_ABAND)  // ablation stub (MRS_ABLATE, measurement only)
    (void)read_part;
    for (uint32_t b = 0; b < num_kblocks; ++b) {
        cb_push_back(cb_act_band, kblock_tiles);
    }
    if (false) {
#else
    if (mc.can_send()) {
#endif
        MaybeDeviceZoneScope("MM-A-BAND-SEND");
        auto sender = mc.sender(noc);
        read_part(0);
        noc_async_read_barrier();
        for (uint32_t p = 0; p < num_parts; ++p) {
            if (p + 1 < num_parts) {
                read_part(p + 1);
            }
            const uint32_t src = band_l1 + p * KB * tile_bytes;
            // DM_DYNAMIC_NOC on the matmul cores (the W writer reads over both NoCs): the kernel_lib Guard fence is a
            // trid flush, which dynamic mode rejects. CallerManaged is safe: every part has its own resident slot, the
            // source is never rewritten.
            sender.template send<SourceL1Guard::CallerManaged>(src, src, KB * tile_bytes, VALID + p);
            if ((p + 1) % m_band == 0) {
                cb_push_back(cb_act_band, kblock_tiles);
            }
            if (p + 1 < num_parts) {
                noc_async_read_barrier();
            }
        }
    }
#if !defined(MRS_ABL_ABAND)  // ablation stub (MRS_ABLATE, measurement only)
    else {
        MaybeDeviceZoneScope("MM-A-BAND-RECV");
        for (uint32_t b = 0; b < num_kblocks; ++b) {
            mc.observe_signal(VALID + (b + 1) * m_band - 1);  // flag >= K block b's last part: the block has landed
            cb_push_back(cb_act_band, kblock_tiles);
        }
    }
#endif

    // ---- own units (final_tail mm-final v3) ----
    // At signal time of an own round: if its landed flag is already set, copy the unit + read its landed partial into
    // the next slot and tell compute (cb_cmd = 1) to add it right after its next matmul round (inline: the stores
    // spread over the own rounds); else cb_cmd = 0 and the unit is deferred until after the rounds (streamed in round
    // order as each lands). Slots are taken in push order; order[slot] = the unit's round tells the writer its column.
#if !defined(MRS_L1_LANDING)
    const auto landing = TensorAccessor(land_args, landing_addr, land_page_bytes);
#else
    (void)landing_addr;
#endif
    volatile tt_l1_ptr uint32_t* lflags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lflag_addr);
    volatile tt_l1_ptr uint32_t* order = lflags + order_off;
    const uint32_t own_r0 = rounds - n_own;
    const uint32_t unit_bytes = unit_tiles * tile_bytes;
    uint32_t own_l1 = 0, landed_l1 = 0;
    if (n_own > 0) {
        cb_reserve_back(cb_own_unit, n_own * unit_tiles);
        cb_reserve_back(cb_landed_unit, n_own * unit_tiles);
        own_l1 = get_write_ptr(cb_own_unit);
        landed_l1 = get_write_ptr(cb_landed_unit);
    }
    uint32_t own_src[own_max];  // L1 address of each own unit in cb_partial_out (stays until the call ends)
    uint32_t next_slot = 0, deferred = 0;
    auto issue_unit = [&](uint32_t r, uint32_t slot) {
        noc_async_read(get_noc_addr(own_src[r - own_r0]), own_l1 + slot * unit_bytes, unit_bytes);
        const uint32_t idx = r * mm_cols + col_j;
        const uint32_t rem = idx - final_first_idx;
        const uint32_t c = rem >> 1, d = rem & 1;
        const uint32_t dst = landed_l1 + slot * unit_bytes;
#if defined(MRS_L1_LANDING)
        // The strip sits in the L1 of final core (d, c % L); its landed flag holds the strip's address there (set once it
        // landed). My unit_tiles tiles (grid_row * unit_tiles ..) are one contiguous read.
        const uint32_t f = d * num_links + c % num_links;
#if !defined(MRS_ABL_SEND)  // ablation stub (MRS_ABLATE, measurement only): nothing landed, nothing to read
        noc_async_read(get_noc_addr(fin_x[f], fin_y[f], lflags[r] + grid_row * unit_bytes), dst, unit_bytes);
#else
        (void)f;
        (void)dst;
#endif
#else
        (void)fin_x;
        (void)fin_y;
        const uint32_t g = (G - 2) * strips_per_step + c / num_links;  // the upstream port's strip counter
        const uint32_t page0 = (d * num_links + c % num_links) * land_pages_per_port + g * packets_per_strip;
        uint32_t k = grid_row * unit_tiles;  // my tiles of the strip: k .. k + unit_tiles - 1
        uint32_t done = 0;
        while (done < unit_tiles) {
            const uint32_t q = k / packet_tiles, off = k % packet_tiles;
            const uint32_t n = (packet_tiles - off) < (unit_tiles - done) ? (packet_tiles - off) : (unit_tiles - done);
#if !defined(MRS_ABL_SEND)  // ablation stub (MRS_ABLATE, measurement only): nothing landed, nothing to read
            noc_async_read(landing.get_noc_addr(page0 + q, off * tile_bytes), dst + done * tile_bytes, n * tile_bytes);
#else
            (void)q; (void)off; (void)dst; (void)page0;
#endif
            done += n;
            k += n;
        }
#endif
        order[slot] = r;
    };

    // ---- rounds: re-push the resident band, signal the previous round's unit ----
    // Relay steps go to the port of the unit's (direction, link); the own block (last step) stays here.
    auto signal_unit = [&](uint32_t r) {
        {
            MaybeDeviceZoneScope("MM-RD-WAIT-OUT");  // ends when round r's output is packed
            cb_wait_front(cb_partial_out, unit_tiles);
        }
        const uint32_t idx = r * mm_cols + col_j;
        if (idx < final_first_idx) {
            const uint32_t d = idx & 1;  // the column unit's direction (transport list interleaves E, W)
            const uint32_t c = (idx % (2 * Ht)) >> 1;
            const uint32_t k = d * num_links + c % num_links;
            noc_inline_dw_write(target[k], r + 1);
        } else {
            const uint32_t u = r - own_r0;
            own_src[u] = get_read_ptr(cb_partial_out);
            invalidate_l1_cache();
            const uint32_t ready = lflags[r] != 0 ? 1u : 0u;
            cb_reserve_back(cb_cmd, 1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cmd))[0] = ready;
            cb_push_back(cb_cmd, 1);
            if (ready) {
                issue_unit(r, next_slot++);
                noc_async_read_barrier();
                cb_push_back(cb_own_unit, unit_tiles);
                cb_push_back(cb_landed_unit, unit_tiles);
                lflags[r] = 0;  // re-arm for the next call (the final core sets each once per call)
            } else {
                deferred |= 1u << u;
            }
        }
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
    if (deferred) {
        // Deferred units, in round order (slots after the inline ones), each pushed as soon as it has landed; every
        // unit that has landed by the time one is waited for is issued under the same barrier.
        MaybeDeviceZoneScope("MM-OWN-LANDED");
        uint32_t slot_of[own_max];
        for (uint32_t u = 0, sl = next_slot; u < n_own; ++u) {
            if (deferred & (1u << u)) {
                slot_of[u] = sl++;
            }
        }
        uint32_t issued = 0;
        for (uint32_t r = own_r0; r < rounds; ++r) {
            const uint32_t u = r - own_r0;
            if (!(deferred & (1u << u))) {
                continue;
            }
            if (!(issued & (1u << u))) {
                invalidate_l1_cache();
                for (uint32_t r2 = r; r2 < rounds; ++r2) {
                    const uint32_t u2 = r2 - own_r0;
                    if ((deferred & (1u << u2)) && !(issued & (1u << u2)) && lflags[r2] != 0) {
                        issue_unit(r2, slot_of[u2]);
                        issued |= 1u << u2;
                    }
                }
                if (!(issued & (1u << u))) {
                    noc_semaphore_wait_min(lflags + r, 1);
                    issue_unit(r, slot_of[u]);
                    issued |= 1u << u;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_own_unit, unit_tiles);
            cb_push_back(cb_landed_unit, unit_tiles);
        }
        for (uint32_t r = own_r0; r < rounds; ++r) {
            if (deferred & (1u << (r - own_r0))) {
                lflags[r] = 0;  // re-arm for the next call
            }
        }
    }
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
    constexpr uint32_t inc_relay = get_compile_time_arg_val(11);  // strips per arrival increment: relay stream
    constexpr uint32_t land_page_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t num_links = get_compile_time_arg_val(13);
    constexpr uint32_t inc_final = get_compile_time_arg_val(14);  // ... final stream (the downstream's own block)
    constexpr uint32_t strip_depth = get_compile_time_arg_val(15);  // strip slots per CB (host STRIP_DEPTH)
#if !defined(MRS_L1_LANDING)
    constexpr auto land_args = TensorAccessorArgs<16>();
#endif
    constexpr uint32_t strips_per_step = Ht / num_links;  // link l owns the half columns c = l, l + L, ...
    static_assert(strip_tiles == mm_rows * unit_tiles && Ht % num_links == 0);

    size_t a = 0;
    const uint32_t partial_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t landing_addr = get_arg_val<uint32_t>(a++);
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
#if !defined(MRS_L1_LANDING)
    const auto landing = TensorAccessor(land_args, landing_addr, land_page_bytes);
#else
    (void)landing_addr;
    (void)land_base;
#endif
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    // Ports consume the upstream's relay stream, final cores its final stream: each stream has its own interval.
    const uint32_t inc_every = t_first == G - 1 ? inc_final : inc_relay;

    // ---- read-ahead ----
    // Strip k's reads (its gather and, in steps >= 1, its landed pages) carry the read transaction id 1 + k % NT; the
    // strips k + 1 .. k + LA are issued before strip k's barrier (a per-trid barrier waits for strip k's reads only).
    // A strip is issued ahead only when its CB slots, progress flags and arrival count are already there, so the
    // look-ahead never delays strip k's push; otherwise it is issued after the push, as one strip at a time would.
    // Measured on kimi_k27_dflash_fc (perf_experiments/port_reader_readahead): LA 1 with 3 slots per CB 98.2 us vs
    // 101.2 (fastest chip); LA 2 98.6, 2 slots 99.0; landed reads 2 strips ahead flat; blocking look-ahead flat.
    // Read trids under DM_DYNAMIC_NOC: the tag is sticky on this RISC's read command buffer (cmd buf 3, also its atomic
    // buffer: nothing else here issues on it) and is cleared at the end (firmware asserts it is 0 at the next launch).
#if defined(MRS_RA_LA)  // measurement only (MRS_RA_LA=<n> in the host env)
    constexpr uint32_t LA = MRS_RA_LA;
#else
    constexpr uint32_t LA = 1;
#endif
    constexpr uint32_t NT = LA + 1;  // strips with reads in flight at once: k .. k + LA
    static_assert(LA + 1 <= strip_depth, "LA + 1 strips are reserved at once on a CB");
    static_assert(NT <= NOC_MAX_TRANSACTION_ID, "one read trid per strip in flight (trid 0 left to the rest)");
    const uint32_t strip_bytes = strip_tiles * tile_bytes;
    const uint32_t n_strips = (t_end - t_first) * strips_per_step;
    // per CB (0 pass, 1 own, 2 landed): first slot address, next slot, strips reserved and not yet pushed
    const uint32_t cbs[3] = {cb_pass_strip, cb_own_strip, cb_landed_strip};
    uint32_t base[3], slot[3] = {0, 0, 0}, pend[3] = {0, 0, 0};
    for (uint32_t i = 0; i < 3; ++i) {
        base[i] = get_write_ptr(cbs[i]);
    }
    struct Cursor {
        uint32_t k, t, cc;  // strip k = step t, half column index cc
    };
    auto advance = [&](Cursor& u) {
        ++u.k;
        if (++u.cc == strips_per_step) {
            u.cc = 0;
            ++u.t;
        }
    };
    auto take = [&](uint32_t i) {  // reserve the next slot of CB i (behind the pending ones), return its address
        cb_reserve_back(cbs[i], (pend[i] + 1) * strip_tiles);
        const uint32_t addr = base[i] + slot[i] * strip_bytes;
        slot[i] = slot[i] + 1 == strip_depth ? 0 : slot[i] + 1;
        ++pend[i];
        return addr;
    };
    auto unit_of = [&](const Cursor& u, uint32_t& j, uint32_t& r) {
        const uint32_t c = u.cc * num_links + l;
        const uint32_t idx = 2 * Ht * u.t + 2 * c + d;  // position of (t, c, d) in the transport list
        j = idx % mm_cols;
        r = idx / mm_cols;
    };
    auto landed_need = [&](const Cursor& u) {
        const uint32_t g = (u.t - 1) * strips_per_step + u.cc;
        return (g - stream_base) / inc_every + 1;
    };
    auto gather_ready = [&](const Cursor& u) {
        const uint32_t i = u.t == 0 ? 0 : 1;
        invalidate_l1_cache();
        if (!cb_pages_reservable_at_back(cbs[i], (pend[i] + 1) * strip_tiles)) {
            return false;
        }
        uint32_t j, r;
        unit_of(u, j, r);
        for (uint32_t q = 0; q < mm_rows; ++q) {
            if (flags[q * mm_cols + j] < r + 1) {
                return false;
            }
        }
        return true;
    };
    auto landed_ready = [&](const Cursor& u) {
        invalidate_l1_cache();
        return cb_pages_reservable_at_back(cb_landed_strip, (pend[2] + 1) * strip_tiles) && *arrived >= landed_need(u);
    };
    // ---- gather_strip: the whole column (every grid row's unit) ----
    auto issue_gather = [&](const Cursor& u) {
        const uint32_t own_l1 = take(u.t == 0 ? 0 : 1);
        uint32_t j, r;
        unit_of(u, j, r);
        noc_async_read_set_trid(1 + u.k % NT);
        MaybeDeviceZoneScope("PORT-RD-WAIT-UNIT");
        for (uint32_t q = 0; q < mm_rows; ++q) {
            noc_semaphore_wait_min(flags + q * mm_cols + j, r + 1);
#if !defined(MRS_ABL_GATHER)  // ablation stub (MRS_ABLATE, measurement only)
            noc_async_read(
                get_noc_addr(mm_x[j], mm_y[q], partial_addr + r * unit_bytes), own_l1 + q * unit_bytes, unit_bytes);
#else
            (void)own_l1;
#endif
        }
    };
    // ---- load_landed_strip ----
    auto issue_landed = [&](const Cursor& u) {
        const uint32_t g = (u.t - 1) * strips_per_step + u.cc;
        {
            MaybeDeviceZoneScope("PORT-RD-WAIT-LANDED");
            noc_semaphore_wait_min(arrived, landed_need(u));
        }
        const uint32_t land_l1 = take(2);
#if defined(MRS_L1_LANDING)
        // L1 landing: the upstream port wrote strip g into this slot of cb_landed_strip (the counter's fused increment
        // follows the write): nothing to read, the slot is pushed to compute with strip k.
        (void)land_l1;
        (void)g;
#else
        noc_async_read_set_trid(1 + u.k % NT);
#if !defined(MRS_ABL_SEND) && !defined(MRS_ABL_LANDED)  // ablation stubs (MRS_ABLATE, measurement only)
        for (uint32_t q = 0; q < packets_per_strip; ++q) {
            const uint32_t first = q * packet_tiles;
            const uint32_t n = strip_tiles - first < packet_tiles ? strip_tiles - first : packet_tiles;
            noc_async_read(
                landing.get_noc_addr(land_base + g * packets_per_strip + q), land_l1 + first * tile_bytes,
                n * tile_bytes);
        }
#else
        (void)land_l1;
        (void)g;
#endif
#endif
    };
    Cursor ug{0, t_first, 0}, ul{0, t_first, 0}, uc{0, t_first, 0};  // gather / landed issue cursors, completion
    for (; uc.k < n_strips; advance(uc)) {
        // strip k itself (blocking), unless already issued ahead
        if (ug.k == uc.k) {
            issue_gather(ug);
            advance(ug);
        }
        if (ul.k == uc.k) {
            if (ul.t > 0) {
                issue_landed(ul);
            }
            advance(ul);
        }
        // read-ahead: landed pages (DRAM, the longer latency) first, then the gathers
        while (ul.k < n_strips && ul.k <= uc.k + LA) {
            if (ul.t > 0) {
                if (!landed_ready(ul)) {
                    break;
                }
                issue_landed(ul);
            }
            advance(ul);
        }
        while (ug.k < n_strips && ug.k <= uc.k + LA && gather_ready(ug)) {
            issue_gather(ug);
            advance(ug);
        }
        {
            MaybeDeviceZoneScope("PORT-RD-BARRIER");  // strip k's gather + landed reads complete
            noc_async_read_barrier_with_trid(1 + uc.k % NT);
        }
        const uint32_t i = uc.t == 0 ? 0 : 1;
        cb_push_back(cbs[i], strip_tiles);
        --pend[i];
        if (uc.t > 0) {
            cb_push_back(cb_landed_strip, strip_tiles);
            --pend[2];
        }
    }
    noc_async_read_set_trid(0);
}

#endif  // MRS_PORT
