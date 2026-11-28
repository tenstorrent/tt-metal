// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm port reader (NCRISC / NoC0), one per (direction, link). gather_normalized_slices, read side
// (TRANSPORT; fabric_all_gather's port reader, adapted):
//   own entry (k = 0)   waits until every active worker announced its normalized block written (own_ready), then
//                       reads each bank run back from this chip's own destination pages (own_from_dst, default: one
//                       read per run) or pulls the pages one by one from the workers' cb_out_block (L1).
//   relay entry k >= 1  waits the arrival counter for the chunk (upstream's increment every inc_every chunks and on
//                       each entry's last; threshold A + (B + c) / inc_every, A / B host-computed), then reads the run
//                       from the local destination (output pages / R_U staging), contiguous in one bank.
//   end                 waits every expected arrival; R_U: announces "landed" to every active worker (after own_ready,
//                       so the own staging slot is complete too); re-arms the arrival counter (trace-safe).
// The bulk is bound by per-packet work on the port core, so this reader is the only one that walks the packets: each
// packet's runs go to the sender in cb_desc (one page per chunk slot). Reads are pipelined per packet (read_depth
// packets in flight, one NoC transaction id each) and each packet is pushed as soon as its own reads landed.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "agrn_port_common.hpp"

using namespace agrn_port;

constexpr bool own_from_dst = own_from_dst_ct != 0;

#if OH_PKT
// own_handoff per-packet readiness. State in globals and the helpers out of line, so the port reader's hot per-packet
// loop (the bulk is port-CPU bound) keeps its register allocation: measured +0.3 us on the 640x384 RMS case with the
// state as kernel_main locals.
namespace {
uint32_t g_oh_need = 0;         // per field (direct packet group 0, 1, 2, >= 3): distinct writers, 8 bits each
uint32_t g_oh_waited = 0;       // fields already waited
uint32_t g_oh_f = 0xFFFFFFFFu;  // OH_PORT_PREP: the field of the direct packet just issued (waited after issue)

// the number of distinct workers with a page in each field's packets of my own entry
__attribute__((noinline, cold)) void oh_prepass(
    uint32_t q, uint32_t part, uint32_t first_bank, uint32_t bank_stride, uint32_t st_dpk) {
    constexpr uint32_t MAXW = 160;  // active workers (bitmask words below)
    constexpr uint32_t rows_lo_div = rows_hi > 1 ? rows_hi - 1 : 1;
    uint32_t seen[agrn::OH_NF][MAXW / 32] = {};
    uint32_t need = 0, c = 0;
    for_each_packet(q, part, first_bank, bank_stride, [&](const Packet& pk) {
        if (c < st_dpk) {
            const uint32_t f = agrn::oh_field(c);
            for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                for (uint32_t t = 0; t < pk.n[ri]; ++t) {
                    const uint32_t fl = pk.jj[ri] + t * run_stride;
                    const uint32_t r = flat_slot ? fl / Wlt : pk.rr[ri];
                    const uint32_t j = flat_slot ? fl - r * Wlt : fl;
                    const uint32_t g = r < big * rows_hi ? r / rows_hi : big + (r - big * rows_hi) / rows_lo_div;
                    const uint32_t wi = (g < n_groups ? g : n_groups - 1) * K + j / cw_nom;
                    if (!((seen[f][wi >> 5] >> (wi & 31)) & 1u)) {
                        seen[f][wi >> 5] |= 1u << (wi & 31);
                        need += 1u << (8 * f);
                    }
                }
            }
        }
        ++c;
    });
    g_oh_need = need;
}

// wait until field f of sem_direct reaches its writer count (once per field)
__attribute__((noinline, cold)) void oh_wait_field(uint32_t f) {
    if (!((g_oh_waited >> f) & 1u)) {
        AGRN_ZONE("pr_direct_wait");
        volatile tt_l1_ptr uint32_t* sd =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_direct));
        const uint32_t need = (g_oh_need >> (8 * f)) & 0xFF;
        do {
            invalidate_l1_cache();
        } while (((*sd >> (8 * f)) & 0xFF) < need);
        g_oh_waited |= 1u << f;
    }
}
}  // namespace
#endif

void kernel_main() {
    constexpr auto dst_args = TensorAccessorArgs<PORT_CT_ARGS>();

    size_t a = 0;
    const uint32_t dst_addr = get_arg_val<uint32_t>(a++);
    const uint32_t first_bank = get_arg_val<uint32_t>(a++);
    const uint32_t bank_stride = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
#if defined(AGRN_ABL_NO_BULK)
    const uint32_t expect_in = 0 * get_arg_val<uint32_t>(a++);  // ablation: bulk stubbed
#else
    const uint32_t expect_in = get_arg_val<uint32_t>(a++);
#endif
    const uint32_t n_active = get_arg_val<uint32_t>(a++);
    const uint32_t notify_landed = get_arg_val<uint32_t>(a++);
    const uint32_t n_entries_args = get_arg_val<uint32_t>(a++);
#if defined(AGRN_ABL_NO_BULK)
    const uint32_t n_entries = 0;  // ablation: bulk stubbed (output garbage; perf ablation only)
#else
    const uint32_t n_entries = n_entries_args;
#endif
    const uint32_t entries_idx = a;
    a += 3 * n_entries_args;
    const uint32_t workers_idx = a;  // n_active worker NoC coords (x | y << 16), ordered worker index
    a += n_active;
    const uint32_t hub_sem = get_arg_val<uint32_t>(a++);   // 0: not a hub; else 1 + the stats-ready semaphore id
    const uint32_t mc_start = get_arg_val<uint32_t>(a++);  // program grid rectangle (NoC0 coords x | y << 16)
    const uint32_t mc_end = get_arg_val<uint32_t>(a++);
    const uint32_t mc_dests = get_arg_val<uint32_t>(a++);  // cores in the rectangle, excluding this one
    // hubs: stats-table multicast (OVERLAP, Refinement 3) — every slot this hub holds is pushed into the same table
    // address of every core of the program grid as soon as it is complete, so the workers gather from local L1
    const uint32_t stats_arrived_addr = get_arg_val<uint32_t>(a++);
    const uint32_t stats_far_addr = get_arg_val<uint32_t>(a++);  // STATS_DIRECT_FAR: the far slot's own counter
    const uint32_t slot_bytes = get_arg_val<uint32_t>(a++);
    const uint32_t mc_own_slot = get_arg_val<uint32_t>(a++);  // 0xFFFF: not this hub's; else the own slot index
    const uint32_t n_rec_writers = get_arg_val<uint32_t>(a++);
    // slots landing in my table, in arrival order: q | 1 << 16 for the far slot (its own counter, STATS_DIRECT_FAR)
    const uint32_t n_recv = get_arg_val<uint32_t>(a++);
    const uint32_t recv_idx = a;
    a += n_recv;
    // own_bands > 1: per band the announcements it needs (k per row-group), its end tile-row, its counter address
    const uint32_t band_need_idx = a;
    const uint32_t band_end_idx = a + own_bands;
    const uint32_t band_addr_idx = a + 2 * own_bands;
    a += 3 * own_bands;
    // own-entry staging (Perf 1, OVERLAP): my lane's own walk lies in run_pages chunks in cb_stage of the active
    // workers (chunk g = lane * nch + c, home: agrn_worker_args.hpp stage_chunk_home); every worker increments my
    // readiness counter (st_ctr, this core's L1) once its pages landed there. Every port re-arms it, staged or not.
    const bool st_on = get_arg_val<uint32_t>(a++) != 0;
    uint32_t st_pages = 0, st_ctr = 0, st_nact = 1, st_nch = 0, st_lane = 0, st_L = 1, st_cp = 1;
    // direct own-entry staging: the workers wrote my first st_dpk own packets straight into my cb_chunks slots (no
    // reads); st_dwriters of them increment sem_direct once those pages landed
    uint32_t st_dpk = 0, st_dwriters = 0;
    bool st_all_direct = false;  // every worker's own pages are direct: st_ctr is never incremented (no re-arm)
    if (st_on) {
        st_pages = get_arg_val<uint32_t>(a++);  // staged pages of my lane walk (a prefix)
        st_ctr = get_arg_val<uint32_t>(a++);
        st_nact = get_arg_val<uint32_t>(a++);
        st_nch = get_arg_val<uint32_t>(a++);
        st_lane = get_arg_val<uint32_t>(a++);
        st_L = get_arg_val<uint32_t>(a++);
        st_cp = get_arg_val<uint32_t>(a++);
        st_dpk = get_arg_val<uint32_t>(a++);
        st_dwriters = get_arg_val<uint32_t>(a++);
        st_all_direct = get_arg_val<uint32_t>(a++) != 0;
    }
    const uint32_t st_tbl = workers_idx;  // the staging cores are the active workers (same NoC coord list)

    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    // NoC address of every destination bank's first page and the bank page pitch: a run's read address is then
    // base + offset (no accessor lookup per run; interleaved DRAM destination)
    constexpr bool fast_banks = shard_w == 0 && nb <= 16;
    uint64_t bank_base[fast_banks ? nb : 1];
    uint32_t bank_pitch = 0;
    if constexpr (fast_banks) {
        for (uint32_t b = 0; b < nb; ++b) {
            bank_base[b] = dst.get_noc_addr(b);
        }
        bank_pitch = static_cast<uint32_t>(dst.get_noc_addr(nb) - dst.get_noc_addr(0));
    }
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    volatile tt_l1_ptr uint32_t* own_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_own_ready));
    // cb_out_block is declared on every core of the program with one descriptor: same base address everywhere.
    const uint32_t out_block_base = get_write_ptr(agrn::cb_out_block);

    constexpr uint32_t rows_lo_div = rows_hi > 1 ? rows_hi - 1 : 1;
    // announce_stats_ready (OVERLAP): each slot of my table is multicast over the whole program grid as soon as it is
    // complete (the own slot once every record writer wrote it — fwd hub only — and each upstream slot on its
    // arrival), so every worker's own cb_stats_table holds the slots and the gather reads local L1 instead of 80+
    // workers converging on the two hubs. Once the sender saw the table complete: ONE multicast semaphore set (this
    // core included in the rectangle, not written: non-loopback).
    if (hub_sem > 0) {
        AGRN_ZONE("pr_stats_mcast");
        const uint32_t table = get_write_ptr(agrn::cb_stats_table);  // same address on every core
        auto mcast_slot = [&](uint32_t q, bool linked) {
            const uint32_t src = table + q * slot_bytes;
            noc_async_write_multicast(
                src,
                get_noc_multicast_addr(mc_start & 0xFFFF, mc_start >> 16, mc_end & 0xFFFF, mc_end >> 16, src),
                slot_bytes,
                mc_dests,
                linked);
        };
        // every slot but the last is multicast as soon as it is complete; the last one goes out linked to the
        // stats-ready flag (kernel_lib mcast pipe's Flag protocol: a linked payload terminated by an unlinked
        // semaphore set lands before it, no ack round trip in between)
        const bool has_own = mc_own_slot != 0xFFFF;
        const uint32_t n_mc = (has_own ? 1u : 0u) + n_recv;
        auto recv_word = [&](uint32_t i) { return get_arg_val<uint32_t>(recv_idx + i - (has_own ? 1u : 0u)); };
        auto slot_of = [&](uint32_t i) { return (has_own && i == 0) ? mc_own_slot : recv_word(i) & 0xFFFF; };
        volatile tt_l1_ptr uint32_t* st_arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_arrived_addr);
        volatile tt_l1_ptr uint32_t* st_far = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_far_addr);
        uint32_t n_near = 0, n_far = 0;  // arrivals per counter up to the slot waited for
        auto wait_complete = [&](uint32_t i) {
            if (has_own && i == 0) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_records_local)),
                    n_rec_writers);
            } else if (recv_word(i) >> 16) {
                noc_semaphore_wait_min(st_far, ++n_far);  // the far chip's slot landed
            } else {
                noc_semaphore_wait_min(st_arrived, ++n_near);  // upstream's slot landed
            }
        };
        for (uint32_t i = 0; i + 1 < n_mc; ++i) {
            wait_complete(i);
            mcast_slot(slot_of(i), false);
        }
        if (n_mc > 0) {
            AGRN_ZONE("pr_last_wait");
            wait_complete(n_mc - 1);
        }
        volatile tt_l1_ptr uint32_t* done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_stats_done));
        {
            AGRN_ZONE("pr_done_wait");
            noc_semaphore_wait_min(done, 1);  // the sender is past its last wait on stats_arrived
            noc_async_write_barrier();        // the earlier slots (long since landed)
        }
        {
            AGRN_ZONE("pr_last_mc");
            if (n_mc > 0) {
                mcast_slot(slot_of(n_mc - 1), true);
            }
            const uint32_t sem = get_semaphore(hub_sem - 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 1;
            noc_semaphore_set_multicast(
                sem,
                get_noc_multicast_addr(mc_start & 0xFFFF, mc_start >> 16, mc_end & 0xFFFF, mc_end >> 16, sem),
                mc_dests);
            noc_async_write_barrier();
        }
        if (n_near > 0) {
            noc_semaphore_inc(get_noc_addr(stats_arrived_addr), 0u - n_near);  // re-arm (trace-safe)
        }
        if (n_far > 0) {
            noc_semaphore_inc(get_noc_addr(stats_far_addr), 0u - n_far);
        }
        if (n_recv > 0) {
            noc_async_atomic_barrier();
        }
    }
    // Pipelined reads: packet i is read into chunk slot (pushed + inflight) of the 2-group CB under NoC transaction id
    // 1 + i % read_depth; once read_depth packets are in flight the oldest is waited (its trid only) and pushed, so
    // the sender starts on a packet as soon as its own reads landed and reads of later packets keep the NoC busy.
    constexpr uint32_t n_slots = 2 * group;
    const uint32_t chunks_base = get_write_ptr(cb_chunks);  // nothing pushed yet: the CB's first slot
    const uint32_t desc_base = get_write_ptr(cb_desc);
    uint32_t pushed = 0, inflight = 0, issued = 0;
    // own-ready bands: a band, once seen complete, is never polled again; after the first few packets all are
    constexpr uint32_t all_bands = own_bands >= 32 ? 0xFFFFFFFFu : (1u << own_bands) - 1u;
    uint32_t bands_ready = 0;
    const uint32_t stage_base = stage_on ? get_write_ptr(cb_stage) : 0u;  // same address on every core
    bool st_ready = false, own_waited = false;
    auto wait_bands = [&](const Packet& pk) {
        for (uint32_t ri = 0; ri < pk.nr; ++ri) {
            const uint32_t r = flat_slot ? 0u : pk.rr[ri];
            uint32_t b = 0;
            while (b + 1 < own_bands && get_arg_val<uint32_t>(band_end_idx + b) <= r) {
                ++b;
            }
            if (!((bands_ready >> b) & 1u)) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(band_addr_idx + b)),
                    get_arg_val<uint32_t>(band_need_idx + b));
                bands_ready |= 1u << b;
            }
        }
    };
    auto retire_oldest = [&]() {
#if defined(AGRN_PROFILE_ZONES)
        if (pushed == 0) {
            AGRN_ZONE("pr_push0");
            noc_async_read_barrier_with_trid(1 + (issued - inflight) % read_depth);
        }
#endif
        noc_async_read_barrier_with_trid(1 + (issued - inflight) % read_depth);
        cb_push_back(cb_chunks, run_pages);
        ++pushed;
        --inflight;
    };
#if OH_PKT
    if (stage_on && st_dpk > 0 && n_entries > 0) {
        const uint32_t e0 = get_arg_val<uint32_t>(entries_idx);
        oh_prepass(e0 & 0xFFFF, e0 >> 16, first_bank, bank_stride, st_dpk);
    }
#endif
    for (uint32_t k = 0; k < n_entries; ++k) {
        const uint32_t e = get_arg_val<uint32_t>(entries_idx + 3 * k);
        const uint32_t A = get_arg_val<uint32_t>(entries_idx + 3 * k + 1);
        const uint32_t B = get_arg_val<uint32_t>(entries_idx + 3 * k + 2);
        const uint32_t q = e & 0xFFFF, part = e >> 16;
        if (k == 0 && own_bands == 1 && !(stage_on && st_pages > 0)) {
            AGRN_ZONE("pr_wait_own");
#if !defined(AGRN_ABL_NO_OWN_WAIT)  // ablation: the bulk starts without the normalized slice (output garbage)
            noc_semaphore_wait_min(own_ready, n_active);
#endif
        }
        if (k == 0) {
            AGRN_ZONE("pr_own_first");  // marker: own entry starts
        }
        uint32_t c = 0;
        uint32_t s_pages = 0;  // own entry: pages walked so far (staging position)
        for_each_packet(q, part, first_bank, bank_stride, [&](const Packet& pk) {
            bool staged = false, direct = false;
            uint32_t st_s = 0;
            if constexpr (stage_on) {
                if (k == 0 && c < st_dpk) {
                    // a direct packet (always the first ones: slot c = issue index c of this entry)
                    direct = true;
#if OH_PKT
                    // per-packet readiness: wait only for the writers of this packet's group (8-bit field)
                    {
                        // this packet's field of sem_direct reaches its writer count (idempotent re-poll)
                        AGRN_ZONE("pr_direct_wait");
                        const uint32_t sh = 8 * agrn::oh_field(c);
                        const uint32_t need = (g_oh_need >> sh) & 0xFF;
                        volatile tt_l1_ptr uint32_t* sd =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_direct));
                        do {
                            invalidate_l1_cache();
                        } while (((*sd >> sh) & 0xFF) < need);
                    }
#else
                    if (c == 0) {
                        AGRN_ZONE("pr_direct_wait");
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_direct)),
                            st_dwriters);
                    }
#endif
                    s_pages += pk.pages;
                } else if (k == 0) {
                    if (s_pages + pk.pages <= st_pages) {
                        staged = true;
                        st_s = s_pages;
                        if (!st_ready) {
                            AGRN_ZONE("pr_stage_wait");
#if !defined(AGRN_ABL_NO_OWN_WAIT)  // ablation: the bulk starts without the staged slice (output garbage)
                            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_ctr), n_active);
#endif
                            st_ready = true;
                        }
                    } else if (!own_waited) {
                        // past the staged prefix (L1 budget): the DRAM read-back after the own write
#if !defined(AGRN_ABL_NO_OWN_WAIT)
                        noc_semaphore_wait_min(own_ready, n_active);
#endif
                        own_waited = true;
                    }
                    s_pages += pk.pages;
                }
            }
            if constexpr (own_bands > 1) {
                if (k == 0 && bands_ready != all_bands) {
                    wait_bands(pk);
                }
            }
            if (inflight == read_depth) {
                retire_oldest();
            }
            cb_reserve_back(cb_chunks, run_pages * (inflight + 1));
            uint32_t l1 = chunks_base + ((pushed + inflight) % n_slots) * chunk_bytes;
            if (k > 0) {
                const uint32_t need_arrivals = A + (B + c) / inc_every;
                if (*arrived < need_arrivals) {
                    // hand every packet already read to the sender before blocking: the arrivals this waits for
                    // may depend on them (the peers' relays of my earlier packets)
                    while (inflight > 0) {
                        retire_oldest();
                    }
                    noc_semaphore_wait_min(arrived, need_arrivals);
                }
            }
            {
                volatile tt_l1_ptr PacketDesc* dsc =
                    reinterpret_cast<volatile tt_l1_ptr PacketDesc*>(desc_base + (issued % n_slots) * DESC_BYTES);
                dsc->nr = pk.nr;
                dsc->pages = pk.pages;
                for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                    dsc->first[ri] = pk.first[ri];
                    dsc->n[ri] = pk.n[ri];
                }
            }
            noc_async_read_set_trid(1 + issued % read_depth);
            if (staged) {
                // one L1 read per chunk piece (the packet's pages are consecutive in the lane walk: <= 2 pieces)
                uint32_t s0 = st_s;
                const uint32_t s1 = st_s + pk.pages;
                const uint32_t n_ch = st_L * st_nch;
                while (s0 < s1) {
                    const uint32_t c = s0 / st_cp;
                    const uint32_t ce = (c + 1) * st_cp;
                    const uint32_t e = ce < s1 ? ce : s1;
                    const uint32_t g = st_lane * st_nch + c;
                    const uint32_t core = n_ch <= st_nact ? g * st_nact / n_ch : g % st_nact;
                    const uint32_t slot = n_ch <= st_nact ? 0u : g / st_nact;
                    const uint32_t xy = get_arg_val<uint32_t>(st_tbl + core);
                    const uint32_t src = stage_base + (slot * st_cp + (s0 - c * st_cp)) * page_bytes;
                    noc_async_read(get_noc_addr(xy & 0xFFFF, xy >> 16, src), l1, (e - s0) * page_bytes);
                    l1 += (e - s0) * page_bytes;
                    s0 = e;
                }
            }
            for (uint32_t ri = 0; ri < (staged || direct ? 0u : pk.nr); ++ri) {
                const uint32_t n = pk.n[ri];
                if (k == 0 && !own_from_dst) {
                    for (uint32_t t = 0; t < n; ++t) {
                        const uint32_t f = pk.jj[ri] + t * run_stride;
                        const uint32_t r = flat_slot ? f / Wlt : pk.rr[ri];
                        const uint32_t j = flat_slot ? f - r * Wlt : f;
                        uint32_t g, rs;
                        if (r < big * rows_hi) {
                            g = r / rows_hi;
                            rs = g * rows_hi;
                        } else {
                            g = big + (r - big * rows_hi) / rows_lo_div;
                            rs = big * rows_hi + (g - big) * (rows_hi - 1);
                        }
                        const uint32_t m = j / cw_nom;
                        const uint32_t ws = m * cw_nom;
                        const uint32_t wm = (Wlt - ws) < cw_nom ? (Wlt - ws) : cw_nom;
                        const uint32_t xy = get_arg_val<uint32_t>(workers_idx + g * K + m);
                        const uint32_t src = out_block_base + ((r - rs) * wm + (j - ws)) * page_bytes;
                        noc_async_read(get_noc_addr(xy & 0xFFFF, xy >> 16, src), l1 + t * page_bytes, page_bytes);
                    }
                } else if constexpr (fast_banks) {
                    noc_async_read(bank_base[pk.first[ri] % nb] + (pk.first[ri] / nb) * bank_pitch, l1, n * page_bytes);
                } else {
                    noc_async_read(dst.get_noc_addr(pk.first[ri]), l1, n * page_bytes);
                }
                l1 += n * page_bytes;
            }
            ++issued;
            ++inflight;
            ++c;
#if OH_PKT && OH_PORT_PREP
            // the direct packet's slot, descriptor and trid are set up: now wait for its writers, then push it
            if (g_oh_f != 0xFFFFFFFFu) {
                oh_wait_field(g_oh_f);
                g_oh_f = 0xFFFFFFFFu;
            }
#endif
            if constexpr (eager_push) {
                // hand over every packet whose reads already landed (non-blocking check), so the sender starts on
                // the first packet of an entry without waiting for read_depth packets to be issued
                while (inflight > 0 &&
                       ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (issued - inflight) % read_depth)) {
                    retire_oldest();
                }
            }
        });
    }
    while (inflight > 0) {
        retire_oldest();
    }
    noc_async_read_set_trid(0);

    if (expect_in > 0) {
        AGRN_ZONE("pr_wait_all");
        noc_semaphore_wait_min(arrived, expect_in);
    }
    if (notify_landed) {
        noc_semaphore_wait_min(own_ready, n_active);
        const uint32_t sem = get_semaphore(agrn::sem_landed);
        for (uint32_t i = 0; i < n_active; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(workers_idx + i);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
        }
    }
    if (expect_in > 0) {
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - expect_in);
    }
    if (st_on && !st_all_direct) {
        // re-arm the readiness counter (persistent, trace-safe): every worker's increment of this call has landed
        volatile tt_l1_ptr uint32_t* ctr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_ctr);
        noc_semaphore_wait_min(ctr, n_active);
        *ctr = 0;
    }
    if constexpr (own_bands > 1) {
        // re-arm every band counter (persistent, trace-safe) once all its workers announced — also on a port whose
        // walk never touched the band, so a late announcement cannot leak into the next call
        for (uint32_t b = 0; b < own_bands; ++b) {
            const uint32_t addr = get_arg_val<uint32_t>(band_addr_idx + b);
            const uint32_t need = get_arg_val<uint32_t>(band_need_idx + b);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), need);
            noc_semaphore_inc(get_noc_addr(addr), 0u - need);
        }
    }
    noc_async_atomic_barrier();
}
