// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused-program (chunk_gdn_fused) PRODUCER writer: replaces the prep writer's DRAM drain with a
// direct NoC hand-off into the NV RECEIVER cores of each item's head. The items of this producer
// (head and chunk per item) come from the shared producer map (chunk_gdn_fused_map.hpp); the head
// selects the receivers and the credit word. Per item (head h, chunk c):
//   1. wait for the seven compute-pushed intermediates
//        v_beta [C,V], t_inv [C,C], nkd [C,K], intra [C,C], q_decay [C,K], k_dec_t [K,C], dl*I [1 tile]
//   2. wait credit[h][slot] == NV  — every receiver of head h has reserved chunk c's slots
//      credit[h][slot] <- 0
//   3. v_beta: NV V-slice writes (1x1-rectangle multicasts, unlinked), slice v -> receiver v's ring slot
//   4. the six V-independent tensors: LINKED multicasts to the head's receiver rectangle (num_dests NV)
//   5. noc.async_write_barrier()  — waits for ACKS. A flush only proves departure, and the unicast
//      slices are not part of the linked chain, so only the barrier orders every byte before VALID.
//   6. VALID multicast to the rectangle (unlinked: ends the chain)
//   7. pop the seven CBs (the writes have completed, so compute may reuse the slots)
//
// Addressing: the seven hand-off CBs sit at fixed offsets of the hand-off arena, one L1 address on every core, so
// this core's CB base == every receiver's CB base. Six shared CBs: the receiver reserves/pushes n tiles per
// chunk, so its slot for chunk c is base + (c % NBUF)*n*tile. v_beta: the CB is producer-sized
// (cv*NBUF tiles) but a receiver reserves only Ct*Vtl per chunk, so its ring has NV*NBUF slots and its
// slot for chunk c is base + ((c*Ct*Vtl) mod (cv*NBUF))*tile; row r of receiver v's slice is source
// tiles [r*Vt + v*Vtl, +Vtl) of this core's front slot.
//
// Sync words (gdn_handoff::kSync*), in the dl hand-off region behind its NBUF entries, hence the same L1 address on
// every core: BH x NBUF credit words credit[h][slot], then the NBUF VALID flags valid[slot], whose copies here are
// the payload of this kernel's remote sets. This kernel zeroes its credit words and then bumps the SEM_INIT semaphore
// on each receiver of every head it serves; a receiver credits nothing before all its producers have done so.
//
// Receiver coordinates: common runtime args, HEAD_WORDS per head — the multicast rectangle, already
// ORDERED for this kernel's NoC (NOC_1 wants bottom-right -> top-left; coordinates themselves are
// virtual and never flipped on Blackhole), then the NV receivers' coords, two per word.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "hostdevcommon/common_values.hpp"
#include "chunk_gdn_handoff_dm.hpp"
#include "chunk_gdn_fused_map.hpp"
#include "api/debug/assert.h"
#include "api/debug/ring_buffer.h"
#include "api/debug/waypoint.h"
#include "chunk_gdn_handoff.hpp"
#include "experimental/kernel_args.h"

// Runtime checks of the protocol's invariants (chunk_gdn_handoff_protocol.md, "Runtime checks"): compiled only
// where the watcher's ASSERT is, so release kernels are unchanged.
#if defined(WATCHER_ENABLED) && !defined(WATCHER_DISABLE_ASSERT) && !defined(FORCE_WATCHER_OFF)
#define GDN_HANDOFF_WATCHER_CHECKS 1
#else
#define GDN_HANDOFF_WATCHER_CHECKS 0
#endif

void kernel_main() {
    constexpr uint32_t Ct = get_arg(args::Ct);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Vt = get_arg(args::Vt);             // FULL V in tiles: this core's v_beta width
    constexpr uint32_t NBUF = get_arg(args::NBUF);         // hand-off depth (slots), from the factory
    constexpr uint32_t NV = get_arg(args::NV);             // receivers per head
    constexpr bool UNICAST = get_arg(args::unicast) != 0;  // A/B: NV unicast writes instead of multicasts
    constexpr bool POSTED = get_arg(args::posted) != 0;    // A/B (unicast only): posted data, ordered VALID, no barrier
    static_assert(!POSTED || UNICAST, "posted hand-off requires the unicast transport");
    // Derived, not passed: the only way a compile-time check can tell NV from Vtl.
    static_assert(NV >= 1 && Vt % NV == 0, "NV receivers must tile the full V width");
    constexpr uint32_t Vtl = Vt / NV;  // per-receiver V-slice width (tiles)
    static_assert(NBUF >= 1, "the hand-off needs at least one slot");

    const uint32_t p = get_arg(args::p);              // this producer's index in the map
    const uint32_t n_items = get_arg(args::n_items);  // its item count
    const uint32_t BH = get_arg(args::BH);            // heads: credit words to zero, head-table entries
    const uint32_t NC = get_arg(args::NC);
    const GdnFusedMap map{BH, NC, get_arg(args::NPH), get_arg(args::NX), get_arg(args::num), get_arg(args::den)};
    // The heads this producer serves, one bit each.
    const auto head_mask = get_arg(args::head_mask);
    auto serves_head = [&](uint32_t h) { return (head_mask[h / 32] >> (h % 32)) & 1u; };
    // Per head: the rectangle word x0 | y0 << 8 | x1 << 16 | y1 << 24, then the receivers'
    // coords x | y << 8, two per word (receiver v in the low half of word 1 + v/2 when v is even).
    constexpr uint32_t HEAD_WORDS = 1 + (NV + 1) / 2;
    const auto heads = get_arg(args::heads);
    auto rect_word = [&](uint32_t h) { return heads[h * HEAD_WORDS]; };
    auto rcv_word = [&](uint32_t h, uint32_t v) {
        return (heads[h * HEAD_WORDS + 1 + v / 2] >> (16 * (v % 2))) & 0xFFFFu;
    };

    // The seven hand-off buffers, in the hand-off arena (one fp32 tile size).
    DataflowBuffer vbeta(dfb::vbeta), Tinv(dfb::Tinv), nkd(dfb::nkd), intra(dfb::intra);
    DataflowBuffer qdecay(dfb::qdecay), kdec_t(dfb::kdec_t), dl(dfb::dl);

    constexpr uint32_t cc = Ct * Ct;
    constexpr uint32_t ck = Ct * Kt;
    constexpr uint32_t cv = Ct * Vt;
    constexpr uint32_t kc = Kt * Ct;
    constexpr uint32_t cvl = Ct * Vtl;       // a receiver's v_beta tiles per chunk
    constexpr uint32_t VB_RING = cv * NBUF;  // a receiver's v_beta ring, in tiles

    const uint32_t tb = vbeta.get_tile_size();  // all hand-off buffers are fp32 -> same tile size

    Noc noc;
    UnicastEndpoint ucast_dst;  // unicast destination endpoint (VALID flags, unicast transport)
    Semaphore<> init(sem::init);

    // Hand-off buffer base addresses, captured BEFORE any pop (read_ptr starts at the buffer base, and
    // the hand-off arena makes each base identical on every receiver).
    const uint32_t base_vbeta = vbeta.get_read_ptr();
    const uint32_t base_Tinv = Tinv.get_read_ptr();
    const uint32_t base_kd = nkd.get_read_ptr();
    const uint32_t base_intra = intra.get_read_ptr();
    const uint32_t base_qdecay = qdecay.get_read_ptr();
    const uint32_t base_kdec_t = kdec_t.get_read_ptr();
    const uint32_t base_dl = dl.get_read_ptr();
    const uint32_t sync = base_dl + NBUF * tb;  // the sync words behind dl's NBUF entries

    // Per-slot VALID flags valid[s], s = c % NBUF. The remote set (multicast or unicast) sources its 4-byte payload
    // from this core's LOCAL copy of the same word — read asynchronously, when the NIU processes the command. Preset
    // all NBUF to VALID once; any later write to these words must be preceded by a barrier.
    const uint32_t valid_base = sync + gdn_handoff::kSyncFlagTile * tb;
    CoreLocalMem<volatile uint32_t> valid(valid_base);
    for (uint32_t s = 0; s < NBUF; s++) {
        valid[s] = VALID;
    }

    // The current item's receivers: coords of the NV receivers and the multicast rectangle of its head.
    uint32_t rx[NV], ry[NV];
    uint32_t mx0 = 0, my0 = 0, mx1 = 0, my1 = 0;
    auto load_head = [&](uint32_t h) {
        for (uint32_t v = 0; v < NV; v++) {
            const uint32_t w = rcv_word(h, v);
            rx[v] = w & 0xFFu;
            ry[v] = w >> 8;
        }
        const uint32_t r = rect_word(h);
        mx0 = r & 0xFFu;
        my0 = (r >> 8) & 0xFFu;
        mx1 = (r >> 16) & 0xFFu;
        my1 = r >> 24;
    };

    MulticastEndpoint mcast_dst;
    // Send chunk c's VALID to the current head's receivers: their word for slot (c % NBUF), at the same address.
    auto set_valid = [&](uint32_t slot) {
        const uint32_t word = valid_base + 4 * slot;
#ifdef ARCH_QUASAR
        // The NoC reads the payload from L1 directly: land the flag's store first.
        asm volatile("fence" ::: "memory");
#endif
        if constexpr (POSTED || UNICAST) {
            // One non-posted 4-byte write of this core's word into each receiver's, so the teardown barrier drains
            // it. POSTED: ordered behind this item's posted data writes: same NIU, same write command buffer, same VC
            // (NOC_UNICAST_WRITE_VC), same destination => delivered in issue order. UNICAST: issued after the data
            // barrier.
            for (uint32_t v = 0; v < NV; v++) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(word), ucast_dst, 4, {}, {.noc_x = rx[v], .noc_y = ry[v], .addr = word});
            }
        } else {
            noc.async_write_multicast(  // unlinked: ends the chain
                CoreLocalMem<uint32_t>(word),
                mcast_dst,
                4,
                NV,
                {},
                {.noc_x_start = mx0, .noc_y_start = my0, .noc_x_end = mx1, .noc_y_end = my1, .addr = word},
                /*linked=*/false);
        }
    };

    // Credit words credit[h][slot] (BH x NBUF): zero them, then tell every receiver of every head this
    // producer serves (init barrier).
    CoreLocalMem<volatile uint32_t> credit(sync + gdn_handoff::kSyncCreditTile * tb);
#ifdef GDN_HANDOFF_CHECKS
    // C8 canary words: one per slot (same address on every core). This core's own words are the payload source of the
    // remote writes into the receivers' words.
    const uint32_t canary_base = sync + gdn_handoff::kSyncCanaryTile * tb;
    CoreLocalMem<volatile uint32_t> canary(canary_base);
#endif
    for (uint32_t i = 0; i < BH * NBUF; i++) {
        credit[i] = 0;
    }
    for (uint32_t h = 0; h < BH; h++) {
        if (!serves_head(h)) {
            continue;
        }
        load_head(h);
        for (uint32_t v = 0; v < NV; v++) {
            init.up(noc, rx[v], ry[v], 1);
        }
    }

    auto send_unicast = [&](uint32_t src_addr, uint32_t v, uint32_t n, uint32_t dst_addr) {
        if constexpr (POSTED) {
            noc.async_write<NocOptions::POSTED>(
                CoreLocalMem<uint32_t>(src_addr),
                ucast_dst,
                n * tb,
                {},
                {.noc_x = rx[v], .noc_y = ry[v], .addr = dst_addr});
        } else {
            noc.async_write(
                CoreLocalMem<uint32_t>(src_addr),
                ucast_dst,
                n * tb,
                {},
                {.noc_x = rx[v], .noc_y = ry[v], .addr = dst_addr});
        }
    };
    // One LINKED multicast of a shared buffer's front slot into the head's rectangle (NV unicasts with UNICAST).
    auto send_shared = [&](const auto& src, uint32_t n, uint32_t dst_addr) {
        const uint32_t addr = src.get_read_ptr();
        if constexpr (UNICAST) {
            for (uint32_t v = 0; v < NV; v++) {
                send_unicast(addr, v, n, dst_addr);
            }
            return;
        }
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(addr),
            mcast_dst,
            n * tb,
            NV,
            {},
            {.noc_x_start = mx0, .noc_y_start = my0, .noc_x_end = mx1, .noc_y_end = my1, .addr = dst_addr},
            /*linked=*/true);
    };
    // One UNLINKED write of `n` tiles to a single receiver (1x1 rectangle: orientation-neutral).
    auto send_slice = [&](uint32_t src_addr, uint32_t v, uint32_t n, uint32_t dst_addr) {
        if constexpr (UNICAST) {
            send_unicast(src_addr, v, n, dst_addr);
            return;
        }
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(src_addr),
            mcast_dst,
            n * tb,
            1,
            {},
            {.noc_x_start = rx[v], .noc_y_start = ry[v], .noc_x_end = rx[v], .noc_y_end = ry[v], .addr = dst_addr},
            /*linked=*/false);
    };

    for (uint32_t n = 0; n < n_items; n++) {
        const GdnFusedItem item = gdn_fused_item(map, p, n);
        const uint32_t h = item.h;
        const uint32_t c = item.c;
        const uint32_t slot = c % NBUF;  // the receivers' reserved slot for GLOBAL chunk c (shared CBs)
        load_head(h);
        // Wait for the chunk's outputs in the phased prep writer's drain order (roughly
        // compute's push order), so producer-side backpressure matches that writer exactly.
        WAYPOINT("TXCB");
        {
            DeviceZoneScopedN("tx_wait_cb");
            vbeta.wait_front(cv);
            Tinv.wait_front(cc);
            nkd.wait_front(ck);
            intra.wait_front(cc);
            qdecay.wait_front(ck);
            kdec_t.wait_front(kc);
            dl.wait_front(1);
        }

        // All NV receivers of head h have reserved chunk c's slot. Exactly NV — an over-credit
        // would be a protocol bug and shows up as a hang here rather than as corrupt output. The
        // word is per (head, slot): its next credit (chunk c + NBUF) can only follow this chunk's
        // VALID -> pop -> reserve, so the reset below never races an increment.
        // C3': compute pushed exactly n_tiles per item, so this item's front slot is n % NBUF in every ring.
#if GDN_HANDOFF_WATCHER_CHECKS
        {
            const uint32_t kslot = n % NBUF;
            ASSERT(vbeta.get_read_ptr() == base_vbeta + kslot * cv * tb);
            ASSERT(Tinv.get_read_ptr() == base_Tinv + kslot * cc * tb);
            ASSERT(nkd.get_read_ptr() == base_kd + kslot * ck * tb);
            ASSERT(intra.get_read_ptr() == base_intra + kslot * cc * tb);
            ASSERT(qdecay.get_read_ptr() == base_qdecay + kslot * ck * tb);
            ASSERT(kdec_t.get_read_ptr() == base_kdec_t + kslot * kc * tb);
            ASSERT(dl.get_read_ptr() == base_dl + kslot * 1 * tb);
        }
#endif
        const CoreLocalMem<volatile uint32_t> credit_word = credit + (h * NBUF + slot);
        WAYPOINT("TXCR");
        {
            DeviceZoneScopedN("tx_wait_credit");
#if GDN_HANDOFF_WATCHER_CHECKS
            // C1: the word counts one chunk at a time (I1); more than NV credits is a protocol bug that would
            // otherwise hang here silently.
            uint32_t seen;
#ifdef GDN_HANDOFF_CHECKS
            // C9: a credit that never comes reports (chunk, slot, value seen) instead of hanging.
            uint32_t polls = 0;
#endif
            do {
                seen = gdn_handoff::read_word(credit_word);
                ASSERT(seen <= NV);
#ifdef GDN_HANDOFF_CHECKS
                if (seen != NV && ++polls > gdn_handoff::kHandoffSpinLimit) {
                    WATCHER_RING_BUFFER_PUSH(
                        gdn_handoff::handoff_trace_word(gdn_handoff::kTxCreditTimeout, c, slot, seen));
                    ASSERT(false);
                    polls = 0;
                }
#endif
            } while (seen != NV);
#ifdef GDN_HANDOFF_CHECKS
            WATCHER_RING_BUFFER_PUSH(gdn_handoff::handoff_trace_word(gdn_handoff::kTxCreditSeen, c, slot, seen));
#endif
#else
            gdn_handoff::wait_word(credit_word, NV);
#endif
        }
        *credit_word = 0;

        {
            DeviceZoneScopedN("tx_issue");
            // v_beta slices: row r of receiver v's slice <- this slot's tiles [r*Vt + v*Vtl, +Vtl).
            const uint32_t vb_src = vbeta.get_read_ptr();
            const uint32_t vb_dst = base_vbeta + ((c * cvl) % VB_RING) * tb;
            for (uint32_t v = 0; v < NV; v++) {
                for (uint32_t r = 0; r < Ct; r++) {
                    send_slice(vb_src + (r * Vt + v * Vtl) * tb, v, Vtl, vb_dst + r * Vtl * tb);
                }
            }
            // The six shared tensors, linked, into the rectangle.
            send_shared(Tinv, cc, base_Tinv + slot * cc * tb);
            send_shared(nkd, ck, base_kd + slot * ck * tb);
            send_shared(intra, cc, base_intra + slot * cc * tb);
            send_shared(qdecay, ck, base_qdecay + slot * ck * tb);
            send_shared(kdec_t, kc, base_kdec_t + slot * kc * tb);
            send_shared(dl, 1, base_dl + slot * 1 * tb);
#ifdef GDN_HANDOFF_CHECKS
            // C8: the chunk index as the LAST data write of the item, into every receiver's canary word for this
            // slot; the receiver asserts it after VALID (a witness of data-before-flag, I4, and of the slot being
            // written only after its previous chunk was consumed, I5). Same transport as the data.
#ifdef GDN_HANDOFF_FAULT
            // Fault injection: the wrong chunk index as the canary (C8 on every receiver).
            canary[slot] = (GDN_HANDOFF_FAULT == gdn_handoff::kFaultWrongCanary) ? c + 1 : c;
#else
            canary[slot] = c;
#endif
#ifdef ARCH_QUASAR
            asm volatile("fence" ::: "memory");  // the NoC reads the canary from L1 directly
#endif
            // This same address is every remote receiver's canary word for the slot.
            const uint32_t canary_addr = canary_base + 4 * slot;
            for (uint32_t v = 0; v < NV; v++) {
                if constexpr (POSTED) {
                    noc.async_write<NocOptions::POSTED>(
                        CoreLocalMem<uint32_t>(canary_addr),
                        ucast_dst,
                        4,
                        {},
                        {.noc_x = rx[v], .noc_y = ry[v], .addr = canary_addr});
                } else {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(canary_addr),
                        ucast_dst,
                        4,
                        {},
                        {.noc_x = rx[v], .noc_y = ry[v], .addr = canary_addr});
                }
            }
#endif
        }
        WAYPOINT("TXBR");
        {
            DeviceZoneScopedN("tx_barrier");
            if constexpr (POSTED) {
                // Posted data: nothing to ack. The flag below is ordered behind the data by the NoC;
                // the flush only guarantees the NIU has finished READING this item's CB slots, so
                // the pops below may hand them back to compute.
                noc.async_writes_flushed<NocOptions::POSTED>();
            } else {
                // Every write above must have LANDED before the flag: the slices are unlinked unicasts
                // and could otherwise overtake the multicast flag. The barrier waits for acks.
                noc.async_write_barrier();
            }
        }
        WAYPOINT("TXVL");
#ifdef GDN_HANDOFF_CHECKS
        WATCHER_RING_BUFFER_PUSH(gdn_handoff::handoff_trace_word(gdn_handoff::kTxBarrierDone, c, slot, 0));
        // C7: the flag carries the chunk's sequence value c + 1 instead of VALID; the receiver waits for exactly
        // that value, so a flag of the wrong chunk or a stale one can never pass (I2, I6). The barrier above acked
        // the previous remote set sourced from this local word, so rewriting it here is safe (I7).
        valid[slot] = c + 1;
#endif
        {
            DeviceZoneScopedN("tx_valid");
            set_valid(slot);
        }
#ifdef GDN_HANDOFF_CHECKS
        WATCHER_RING_BUFFER_PUSH(gdn_handoff::handoff_trace_word(gdn_handoff::kTxValidSent, c, slot, c + 1));
#endif

        // Free the slots for compute's next chunk only now (the writes have completed).
        vbeta.pop_front(cv);
        Tinv.pop_front(cc);
        nkd.pop_front(ck);
        intra.pop_front(cc);
        qdecay.pop_front(ck);
        kdec_t.pop_front(kc);
        dl.pop_front(1);
    }

    // No VALID set may still be reading its local payload word at kernel exit.
    noc.async_write_barrier();
    if constexpr (POSTED) {
        noc.async_writes_flushed<NocOptions::POSTED>();  // no posted write may be in flight at kernel exit
    }
    // Drain the init.up() atomics: non-posted increments, counted apart from writes, and no NoC
    // transaction may be outstanding at kernel exit. Their acks return on this NoC while the credits
    // that prove the increments landed arrive on the other, so only the barrier makes it a guarantee.
    noc.async_atomic_barrier();
#if GDN_HANDOFF_WATCHER_CHECKS
    // C2: every credit this producer was granted was consumed by a send (I1 over the whole run): a stray credit
    // means a receiver credited a chunk this producer never sent (owner map or N_INIT mismatch).
    for (uint32_t i = 0; i < BH * NBUF; i++) {
        ASSERT(gdn_handoff::read_word(credit + i) == 0);
    }
#endif
    WAYPOINT("DONE");
}
