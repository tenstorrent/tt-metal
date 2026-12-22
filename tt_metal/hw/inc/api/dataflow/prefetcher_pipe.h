// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "internal/prefetcher_pipe_init.h"
#include "internal/circular_buffer_interface.h"
#include "api/alignment.h"
#include "api/debug/assert.h"
#include "api/debug/waypoint.h"
#include "api/kernel_thread_globals.h"
#include "hostdev/remote_dfb_config_layout.h"
#include "hostdev/remote_dfb_constants.h"
#include "internal/risc_attribs.h"
#include "api/dataflow/dfb_binding_token.h"
#include "api/dataflow/prefetcher_pipe_binding_token.h"

#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/remote_circular_buffer.h"

// Credit helpers take Remote*CBInterface; CrossNode prefix layout matches for reinterpret_cast
// (CrossNode structs carry trailing PrefetcherPipe-only fields).
static_assert(sizeof(CrossNodeSenderDFBInterface) >= sizeof(RemoteSenderCBInterface));
static_assert(
    offsetof(CrossNodeSenderDFBInterface, aligned_pages_sent_ptr) ==
    offsetof(RemoteSenderCBInterface, aligned_pages_sent_ptr));
static_assert(
    offsetof(CrossNodeReceiverDFBInterface, aligned_pages_acked_ptr) ==
    offsetof(RemoteReceiverCBInterface, aligned_pages_acked_ptr));
static_assert(
    offsetof(CrossNodeReceiverDFBInterface, remote_pages_acked_ptr) ==
    offsetof(RemoteReceiverCBInterface, remote_pages_acked_ptr));
#endif

namespace experimental {
class PrefetcherPipe;
}

#if !defined(COMPILE_FOR_TRISC)
// dst_args_type must be visible before PrefetcherPipe::write_* method bodies.
// RISC-V g++ parses those templates at class definition (-Wtemplate-body).
template <>
struct noc_traits_t<experimental::PrefetcherPipe> {
    struct src_args_type {};
    struct dst_args_type {
        uint32_t receiver_idx{};
    };

    template <Noc::AddressType address_type>
    static uint32_t src_addr(const experimental::PrefetcherPipe& src, const Noc& noc, const src_args_type& args);

    template <Noc::AddressType address_type>
    static uint64_t dst_addr(const experimental::PrefetcherPipe& dst, const Noc& noc, const dst_args_type& args);
};
#endif

namespace experimental {

// PrefetcherPipe: device-side kernel class for a cross-program durable remote DFB.
// Config pages + credits persist across programs; ctor loads word[4]
// (PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT — durable sender wr / receiver rd cursor).
// If this program's dense entry_size differs from word[5] (applied_entry_size), ctor
// resizes with NOC pad credits. Same-epoch relaunch skips that so
// a producer can keep filling free space while outstanding credits wait for a consumer.
// commit() / dtor store ptr back when the epoch (word[2] fifo_start, word[5]
// applied_entry_size) matches the iface.
//
// A kernel binding a pipe may also run on nodes that are not the pipe's sender or receivers
// (PrefetcherPipeBinding::extra_nodes). The pipe token there does not describe a pipe endpoint:
// don't construct a PrefetcherPipe on those nodes, and don't construct its relay DataflowBuffer
// in any kernel (the relay's compute consumers run on the extra nodes too). Doing so can corrupt
// another pipe's state. Use a runtime argument to tell extra nodes apart.
//
// Same push/pop/write API as CrossNodeDFB. Mid-flight page-size changes use
// set_entry_size / set_receiver_entry_size after that endpoint's E1 operations.
// The sender may switch to E2 and prefetch while a live receiver still consumes E1.
//
// Sync counters (pages_sent / pages_acked) are in L1_ALIGNMENT-byte units.
//
// Each receiver owns a private ring, so the sender needs an independent write position
// per receiver. Each one is stored beside that receiver's credit counters as a byte offset
// from the ring base, and is advanced whenever that receiver is credited. It is not derived
// from entries_sent: that counter wraps at 2^32, which only preserves a (sent % ring_units)
// derivation when ring_units is a power of two. Cursors persist across programs for the same
// reason the counters do (unlike CrossNode, which zeros credits every launch).
//
// Writes are contiguous: a reserve/write/push of n entries must fit from the current
// write position to fifo_limit without straddling the wrap (same rule as local CBs).
//
// ═══════════════════════════════════════════════════════════════════════
//  SENDER FLOWS
// ═══════════════════════════════════════════════════════════════════════
//
//  Multi-DM (Quasar): get_num_threads()/get_my_thread_id() partition receivers.
//  Hart tid owns { r | r % P == tid }. Collective and per-receiver APIs skip
//  non-owned receivers, so the same Flow A/B/C/D source works for P=1 and P>1.
//  (Sharing one receiver ring across sender DMs — per-hart STRIDE credits — is
//  deferred; with R < P some harts idle.)
//
//  Flow A — Broadcast (same data to all receivers):
//    reserve_back(n);
//    write_broadcast(src, n);
//    flush_writes();
//    push_back(n);
//
//  Flow B — Receiver-contiguous / unique-per-receiver:
//    reserve_back(n);
//    write_to_receiver(0, src_a, n);
//    write_to_receiver(1, src_b, n);
//    flush_writes();
//    push_back(n);
//
//  Flow C — Per-receiver credit:
//    for r in 0..num_receivers:
//      reserve_back_for_receiver(r, n);  // no-op if !owns_receiver(r)
//      write_to_receiver(r, src, n);
//      flush_writes();
//      push_back_to_receiver(r, n);
//
//  Flow D — Interleaved scatter (write_strided):
//    reserve_back(n);
//    write_strided(src, num_rows, pages_per_row, page_size);
//    flush_writes();
//    push_back(n);
//  or, crediting each receiver right behind its rows (returns with the writes flushed):
//    reserve_back(n);
//    write_strided_and_push_back(src, n, num_rows, pages_per_row, page_size);
//
//  Mid-flight resize (sender):
//    set_entry_size(E2);           // snap forward + publish pad credits once they fit; no drain
//    // then continue with E2-sized pushes, or signal host to launch a new consumer Program
//
// ═══════════════════════════════════════════════════════════════════════
//  RECEIVER FLOW
// ═══════════════════════════════════════════════════════════════════════
//
//  Multi-DM receiver: Quasar lane credits. Active lane count P is the receiver
//  KernelSpec's num_threads (a relay DFB's num_producers must equal it); it reaches the
//  device in the program's kernel-config slot. The persistent page reserves
//  PREFETCHER_PIPE_MAX_CREDIT_LANES slots per receiver. Hart tid owns lane tid;
//  wait_front(n)/pop_front(n) are n owned strides (entries tid, tid+P, …). Sender
//  stripes pages_sent to lane (entry_idx % P). With P=1, behavior matches a single
//  (sent,acked) pair.
//
//  Standard receiver (DM consumes data):
//    wait_front(n);
//    auto lock = scoped_read_lock(n);
//    auto rd = lock.get_ptr();  // CoreLocalMem at fifo front
//    // process data at rd[i] / *rd, or pass rd to Noc as an endpoint ...
//    pop_front(n);
//
//  Mid-flight resize (receiver):
//    set_receiver_entry_size(E2);  // use on receiver cores only
//
// ═══════════════════════════════════════════════════════════════════════
//  RELAY DFB FLOW — bridging PrefetcherPipe to Compute
// ═══════════════════════════════════════════════════════════════════════
//
//  Compute cannot issue NOC atomics. Data is bridged via a host-declared local
//  DataflowBuffer that aliases the PrefetcherPipe ring. Pipe consumers are the
//  relay producers (num_producers may be >1); TRISC/DM consumers use the normal
//  local DFB API (num_consumers / cap).
//
//  Host: a DataflowBufferSpec with prefetcher_pipe_relays naming the pipe(s), produced by
//  the receiver DM kernel that binds those pipes and consumed by the compute kernel.
//  The relay token carries both access patterns. DM must call bind_relay(), which builds the relay
//  and returns a producer-only view: bind_relay() builds it untyped, bind_relay(dfb::relay) types it
//  from the token (required when either side of the relay is BLOCKED).
//
//  DM (receiver kernel) — single producer:
//    PrefetcherPipe pipe(pipe::in);
//    auto relay = pipe.bind_relay();
//    while (has_more) {
//        relay.reserve_back(n);
//        pipe.wait_front(n);
//        relay.push_back(n);
//        pipe.pop_front(n);  // wait for relay consumers, then NOC-ack sender
//    }
//
//  DM — multi producer (P=num_threads, pap=STRIDED, pipe lanes=P):
//    relay.reserve_back(n);
//    pipe.wait_front(n);   // n owned strides (lane credits)
//    relay.push_back(n);
//    pipe.pop_front(n);
//
//  DM — typed relay (any patterns; required when either side is BLOCKED):
//    auto relay = pipe.bind_relay(dfb::relay);
//    const uint32_t share = relay.get_producer_share();  // entries this thread pushes at a time
//    pipe.wait_front(n);
//    for (uint32_t i = 0; i < n * relay_entries_per_pipe_entry; i += share) {
//        relay.reserve_back(share);
//        relay.push_back(share);
//    }
//    pipe.pop_front(n);
//
//  Compute kernel (reads relay DFB, no PrefetcherPipe or NOC knowledge):
//    DataflowBuffer relay(dfb::relay);  // RelayDFBBindingToken from kernel_bindings_generated.h
//    // construction snaps the borrowed iface to the durable checkpoint (O(1) launch-msg
//    // slot lookup)
//    relay.wait_front(n);
//    // consume ...
//    relay.pop_front(n);
//
// Names a DRAM-core sender's config page for the DRAM-sender PrefetcherPipe constructor.
struct DramSenderConfigPage {
    uint32_t config_page_addr = 0;
};

class PrefetcherPipe {
public:
    FORCE_INLINE explicit PrefetcherPipe(uint8_t prefetcher_pipe_id) : prefetcher_pipe_id_(prefetcher_pipe_id) {
        const uint32_t launch_index = *GET_MAILBOX_ADDRESS_DEV(launch_msg_rd_ptr);
        const auto* launch_msg = GET_MAILBOX_ADDRESS_DEV(launch[launch_index]);
        const auto& kernel_config = launch_msg->kernel_config;
        ASSERT(kernel_config.prefetcher_pipe_offset != REMOTE_DFB_OFFSET_NONE);

        const uint32_t kernel_config_base = kernel_config.kernel_config_base[PROGRAMMABLE_CORE_TYPE];
        volatile tt_l1_ptr uint32_t* region =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kernel_config_base + kernel_config.prefetcher_pipe_offset);
        ASSERT(prefetcher_pipe_id < load_prefetcher_pipe_config_word(region, 0));

        volatile tt_l1_ptr uint32_t* slot =
            region + REMOTE_DFB_REGION_HEADER_WORDS + prefetcher_pipe_id * UINT32_WORDS_PER_REMOTE_DFB_CONFIG;
        const uint32_t config_page_addr = load_prefetcher_pipe_config_word(slot, 0);
        const uint32_t dense_entry_size = load_prefetcher_pipe_config_word(slot, 1);
        const uint32_t relay_word = load_prefetcher_pipe_config_word(slot, 2);
        init(config_page_addr, dense_entry_size, relay_word);
    }

    // DRAM-core sender (Blackhole DRISC). A DRAM core is never dispatched a Program, so there is no
    // kernel-config slot to name its pipe: the host stamps the sender config page into DRISC L1 and
    // the kernel is handed that page's address. `entry_size` is the block size this sender pushes;
    // a change from the size last applied snaps the cursors and publishes pad credits, exactly as a
    // Program binding with a new entry size does. Single credit lane, no relay.
    FORCE_INLINE PrefetcherPipe(DramSenderConfigPage page, uint32_t entry_size) {
        ASSERT(static_cast<bool>(load_prefetcher_pipe_config_word(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page.config_page_addr), REMOTE_DFB_CFG_IS_SENDER)));
        init</*known_sender=*/true>(
            page.config_page_addr, entry_size, pack_prefetcher_pipe_slot_relay_word(RELAY_DFB_INVALID, 1));
    }

    // Metal 2.0: construct from a `pipe::<accessor>` token (kernel_bindings_generated.h). The
    // token is the program slot id; on every node the slot record names the pipe present there.
    FORCE_INLINE explicit PrefetcherPipe(PrefetcherPipeBindingToken token) :
        PrefetcherPipe(token.prefetcher_pipe_id()) {}

    FORCE_INLINE ~PrefetcherPipe() {
        commit();
#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
        // Write this core's credit words back to TL1 so they outlive the kernel (next program's
        // ctor invalidates and re-reads them; the host may peek at them). After every hart's
        // last cached store; one flush covers all harts (L2 flush probes every DM L1 D$).
        sync_threads();
        if (get_my_thread_id() == 0) {
            flush_local_credit_lines(receiver_lane_offset_bytes());
        }
#endif
#if defined(ARCH_BLACKHOLE) && !defined(COMPILE_FOR_TRISC)
        // BH forces noc_fast_atomic_increment to non-posted; drain only the NOCs that
        // issued PrefetcherPipe credit atomics (may differ from compile-time noc_index).
        if (atomic_noc_mask_ & 0x1u) {
            noc_async_atomic_barrier(0);
        }
        if (atomic_noc_mask_ & 0x2u) {
            noc_async_atomic_barrier(1);
        }
#endif
    }

    // Persist durable cursors. Multi-DM: only tid 0 writes the shared checkpoint word.
    FORCE_INLINE void commit() {
        if (get_my_thread_id() != 0) {
            return;
        }
        volatile tt_l1_ptr uint32_t* l1_config =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.sender.config_ptr);
        const bool is_sender = static_cast<bool>(load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_IS_SENDER));
        const uint32_t epoch_fifo_start = load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_FIFO_START);
        const uint32_t epoch_entry_size =
            load_prefetcher_pipe_config_word(l1_config, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE);
        if (is_sender) {
            CrossNodeSenderDFBInterface& iface = interface_.sender;
            if (iface.fifo_start_addr == epoch_fifo_start && iface.fifo_page_size == epoch_entry_size) {
                store_prefetcher_pipe_config_word(
                    l1_config,
                    PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT,
                    iface.fifo_start_addr + sender_wr_offset(iface, 0));
            }
        } else {
            CrossNodeReceiverDFBInterface& iface = interface_.receiver;
            if (iface.fifo_start_addr == epoch_fifo_start && iface.fifo_page_size == epoch_entry_size) {
                store_prefetcher_pipe_config_word(
                    l1_config, PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT, iface.fifo_rd_ptr);
            }
        }
    }

#if !defined(COMPILE_FOR_TRISC)
    // Change the size of subsequent sender operations. Each receiver's stored write
    // cursor is snapped forward and the skipped bytes are published as pad credits,
    // as GlobalCB does. Outstanding old-size payload need not drain, but each pad waits
    // until its receiver's ring has room for it.
    FORCE_INLINE void set_entry_size(uint32_t entry_size) {
        volatile tt_l1_ptr uint32_t* l1_config =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.sender.config_ptr);
        ASSERT(static_cast<bool>(load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_IS_SENDER)));
        const uint8_t noc_id = noc_index;
        resize_sender_interface<true>(entry_size, noc_id);
        store_prefetcher_pipe_config_word(
            l1_config, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE, interface_.sender.fifo_page_size);
    }

    // Change the size of subsequent receiver operations after this receiver has
    // consumed its E1 entries. Consume the sender's matching pad credits, without
    // requiring the sender's newer E2 payload to drain.
    // If this core has a relay, also rewrite the local relay DFB iface (page size,
    // usable limit, rd/wr) so the view bind_relay() returned is not left on E1.
    // TRISC must already have consumed the previous-size tiles (relay-backed pop_front);
    // its local CB is a separate object aligned at DataflowBuffer construction.
    FORCE_INLINE void set_receiver_entry_size(uint32_t entry_size) {
        volatile tt_l1_ptr uint32_t* l1_config =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.receiver.config_ptr);
        ASSERT(!static_cast<bool>(load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_IS_SENDER)));
        const uint8_t noc_id = noc_index;
        resize_receiver_interface<true>(entry_size, noc_id);
        store_prefetcher_pipe_config_word(
            l1_config, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE, interface_.receiver.fifo_page_size);
        const CrossNodeReceiverDFBInterface& iface = interface_.receiver;
        if (iface.relay_id != RELAY_DFB_INVALID) {
            align_local_dfb_to_prefetcher_pipe_receiver_iface(
                iface.relay_id, iface, relay_pages_per_entry_, relay_share_);
        }
    }
#endif

    // -----------------------------------------------------------------------
    // Sender-side API (same as CrossNodeDFB)
    // -----------------------------------------------------------------------

    // Spin until this hart's owned receivers have space for num_entries entries.
    // Multi-DM: each hart covers { r | r % P == tid }; together they cover all receivers.
    FORCE_INLINE void reserve_back(uint32_t num_entries) {
        WAYPOINT("GSRW");
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t num_recv = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);
        const uint32_t P = num_credit_lanes();
        if (P == 1 && free_units_floor_ >= max_units_for_write(iface, num_entries)) {
            // Room is already known, but each write must still be contiguous.
            if constexpr (ASSERT_ENABLED) {
                for (uint32_t i = 0; i < num_recv; ++i) {
                    if (owns_receiver(i)) {
                        assert_contiguous_write(iface, sender_wr_offset(iface, i), num_entries);
                    }
                }
            }
            WAYPOINT("GSRD");
            return;
        }

        uint32_t min_free_units = fifo_size() / L1_ALIGNMENT;
        for (uint32_t i = 0; i < num_recv; ++i) {
            if (!owns_receiver(i)) {
                continue;
            }
            const uint32_t wr_offset = sender_wr_offset(iface, i);
            assert_contiguous_write(iface, wr_offset, num_entries);
            if (P == 1) {
                const uint32_t free_units =
                    wait_for_free_units(iface, i, units_for_write(iface, wr_offset, num_entries));
                min_free_units = free_units < min_free_units ? free_units : min_free_units;
            } else {
                // Lane free space like tile counters: count entries per lane in this push.
                const uint32_t entry_size = iface.fifo_page_size;
                const uint32_t upe = units_per_entry(iface);
                const uint32_t cap = lane_capacity_units(iface);
                uint32_t counts[PREFETCHER_PIPE_MAX_CREDIT_LANES] = {};
                ASSERT(P <= PREFETCHER_PIPE_MAX_CREDIT_LANES);
                uint32_t entry_idx = wr_offset / entry_size;
                for (uint32_t e = 0; e < num_entries; ++e) {
                    counts[(entry_idx + e) % P] += upe;
                }
                for (uint32_t lane = 0; lane < P; ++lane) {
                    if (counts[lane] == 0) {
                        continue;
                    }
                    volatile tt_l1_ptr uint32_t* sent_ptr = local_sent_ptr(iface, i, lane);
                    volatile tt_l1_ptr uint32_t* acked_ptr = local_acked_ptr(iface, i, lane);
                    uint32_t sent = 0;
                    uint32_t acked = 0;
                    do {
                        sent = *sent_ptr;
                        acked = load_remote_l1_credit(acked_ptr);
                    } while ((cap - (sent - acked)) < counts[lane]);
                }
            }
        }
        free_units_floor_ = min_free_units;  // consulted only when P == 1
        WAYPOINT("GSRD");
    }

    // Spin until a SINGLE receiver (receiver_idx) has space for num_entries entries.
    // Use this for Flow C (per-receiver credit) to avoid blocking on unrelated receivers.
    // Multi-DM: no-op when this hart does not own receiver_idx.
    FORCE_INLINE void reserve_back_for_receiver(uint32_t receiver_idx, uint32_t num_entries) {
        if (!owns_receiver(receiver_idx)) {
            return;
        }
        WAYPOINT("GSRW");
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t P = num_credit_lanes();
        const uint32_t wr_offset = sender_wr_offset(iface, receiver_idx);
        assert_contiguous_write(iface, wr_offset, num_entries);
        if (P == 1) {
            wait_for_free_units(iface, receiver_idx, units_for_write(iface, wr_offset, num_entries));
        } else {
            const uint32_t entry_size = iface.fifo_page_size;
            const uint32_t upe = units_per_entry(iface);
            const uint32_t cap = lane_capacity_units(iface);
            uint32_t counts[PREFETCHER_PIPE_MAX_CREDIT_LANES] = {};
            ASSERT(P <= PREFETCHER_PIPE_MAX_CREDIT_LANES);
            uint32_t entry_idx = wr_offset / entry_size;
            for (uint32_t e = 0; e < num_entries; ++e) {
                counts[(entry_idx + e) % P] += upe;
            }
            for (uint32_t lane = 0; lane < P; ++lane) {
                if (counts[lane] == 0) {
                    continue;
                }
                volatile tt_l1_ptr uint32_t* sent_ptr = local_sent_ptr(iface, receiver_idx, lane);
                volatile tt_l1_ptr uint32_t* acked_ptr = local_acked_ptr(iface, receiver_idx, lane);
                uint32_t sent = 0;
                uint32_t acked = 0;
                do {
                    sent = *sent_ptr;
                    acked = load_remote_l1_credit(acked_ptr);
                } while ((cap - (sent - acked)) < counts[lane]);
            }
        }
        WAYPOINT("GSRD");
    }

    // Whether a SINGLE receiver (receiver_idx) has space for num_entries entries right now: what
    // reserve_back_for_receiver waits for, without waiting. Lets one sender serving several receivers
    // move on to another receiver instead of stalling behind a slow one. Single credit lane only.
    // Multi-DM: this hart must own receiver_idx. The writes and credits that would follow are no-ops
    // for a receiver it does not own, so a true answer there would count a block that was never sent.
    FORCE_INLINE bool receiver_has_space(uint32_t receiver_idx, uint32_t num_entries) {
        ASSERT(num_credit_lanes() == 1);
        ASSERT(owns_receiver(receiver_idx));
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t wr_offset = sender_wr_offset(iface, receiver_idx);
        assert_contiguous_write(iface, wr_offset, num_entries);
        const uint32_t num_units = fifo_size() / L1_ALIGNMENT;
        return num_units - used_units(iface, receiver_idx) >= units_for_write(iface, wr_offset, num_entries);
    }

    // The most entries, up to max_entries, that one write to a SINGLE receiver (receiver_idx) can carry right now:
    // as many as its ring has space for, stopping at the ring's end, which one write may not cross. 0 if it has
    // space for none. Lets a sender with several entries ready send them in one write and one credit. Single credit
    // lane only; the same ownership rule as receiver_has_space applies.
    //
    // `pending_entries` entries already written to the receiver and not credited yet (write_to_receiver_head with
    // the same count) are counted as used, and the write goes after them, so a sender can keep several writes in
    // flight to one receiver and credit each once it has left this core.
    FORCE_INLINE uint32_t
    receiver_contiguous_space(uint32_t receiver_idx, uint32_t max_entries, uint32_t pending_entries = 0) {
        ASSERT(num_credit_lanes() == 1);
        ASSERT(owns_receiver(receiver_idx));
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        uint32_t pending_units = 0;
        const uint32_t wr_offset =
            offset_after_pending(iface, sender_wr_offset(iface, receiver_idx), pending_entries, pending_units);
        const uint32_t free_units = fifo_size() / L1_ALIGNMENT - pending_units - used_units(iface, receiver_idx);
        // Usually all of them fit short of the ring's end, which settles it without dividing.
        const uint32_t to_end_bytes = usable_offset(iface) - wr_offset;
        const uint32_t free_bytes = free_units * L1_ALIGNMENT;
        const uint32_t max_bytes = max_entries * iface.fifo_page_size;
        if (max_bytes < to_end_bytes && max_bytes <= free_bytes) {
            return max_entries;
        }
        // Otherwise as many as fit both before the end and in the free space, with one division.
        const uint32_t fit = (to_end_bytes < free_bytes ? to_end_bytes : free_bytes) / iface.fifo_page_size;
        uint32_t num_entries = max_entries < fit ? max_entries : fit;
        // A write that reaches the ring's end is also credited the gap after it.
        if (num_entries != 0 && units_for_write(iface, wr_offset, num_entries) > free_units) {
            --num_entries;
        }
        return num_entries;
    }

#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
    // Where a receiver's ring and credit words are, for a sender that writes and credits that receiver itself on a
    // hot path instead of through write_to_receiver_head and push_back_to_receiver, which find all of this again on
    // every call. Such a sender keeps the receiver's protocol exactly:
    //   - A write lands at ring_noc_addr + the write cursor, after every write not credited yet, and never crosses
    //     usable_bytes; a write that reaches usable_bytes is credited the rest of ring_bytes too, and the next one
    //     starts at offset 0.
    //   - A credit of `units` (L1_ALIGNMENT bytes each) adds them to the units sent and advances the write cursor by
    //     them (modulo ring_bytes), and then increments the receiver's sent count at sent_noc_addr by them with a
    //     posted noc_fast_atomic_increment on NOC_UNICAST_WRITE_VC, after the payload on the same VC, whose last
    //     packet carries the NoC flush tag (issue_flush_tagged).
    //   - The sent word (sent_addr) and cursor word (cursor_addr) hold the units sent and the cursor after the last
    //     credit by the time the pipe is destroyed. Nothing reads them while such a sender runs, so it may keep both
    //     itself and write them once, before the destructor.
    //   - Free units are ring_bytes / L1_ALIGNMENT less (sent - acked) and less what is written and not credited.
    //     The acked word only grows, and the receiver writes it over the NoC with the snoop tag (ack_with_total), so
    //     it may be read through the cache at acked_addr: receiver_ring() drops any cached copy, and each ack's snoop
    //     keeps this core's L2 copy from going stale. A cached read can lag the word in L1 while an ack's snoop is on
    //     its way, never lead it, so before waiting on a count that shows too little room, read the uncached alias
    //     (acked_addr + MEM_L1_UNCACHED_BASE). Never write the acked word's cache line through the cache: evicting
    //     the dirty line would overwrite a snooped ack (AIHWE-4616).
    // The sent and cursor words are this core's own, cached as every credit word this class writes; the destructor
    // writes them back to L1. Sender only, single credit lane, a receiver this core owns, and only while this pipe is
    // alive and no other call writes or credits the receiver.
    struct ReceiverRing {
        uint64_t ring_noc_addr = 0;
        uint64_t sent_noc_addr = 0;
        uint32_t sent_addr = 0;
        uint32_t cursor_addr = 0;
        uint32_t acked_addr = 0;
        uint32_t usable_bytes = 0;
        uint32_t ring_bytes = 0;
    };
    FORCE_INLINE ReceiverRing receiver_ring(uint32_t receiver_idx, const Noc& noc) const {
        ASSERT(num_credit_lanes() == 1);
        ASSERT(owns_receiver(receiver_idx));
        const CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint64_t noc_base = receiver_noc_base(iface, receiver_idx, noc.get_noc_id());
        const uint32_t acked_addr =
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_acked_ptr(iface, receiver_idx)));
        // The host or an earlier program may have reset the word since a copy was cached, and the line is never
        // dirty (only the NoC writes it), so dropping it loses nothing.
        invalidate_l2_cache_line(acked_addr);
        return {
            .ring_noc_addr = noc_base + iface.fifo_start_addr,
            .sent_noc_addr = noc_base + remote_sent_ptr(iface, receiver_idx),
            .sent_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_sent_ptr(iface, receiver_idx))),
            .cursor_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(local_wr_offset_ptr(iface, receiver_idx))),
            .acked_addr = acked_addr,
            .usable_bytes = usable_offset(iface),
            .ring_bytes = fifo_size(),
        };
    }
#endif

#if !defined(COMPILE_FOR_TRISC)

    // ------------------------------------------------------------------
    // Write primitives — kick off NoC writes at each receiver's stored write cursor.
    // They do NOT credit that receiver, and crediting is what advances the cursor, so
    // repeating a write before crediting overwrites the same slots.
    // Call push_back() or push_back_to_receiver() after all writes.
    // Multi-DM: only owned receivers are written (same partition as reserve/push).
    // ------------------------------------------------------------------

    // Interleaved scatter
    // Writes rows from src interleaved across num_receivers destinations.
    // Each receiver i gets rows at src + i * (num_rows * coalesced_page_size),
    // written at that receiver's write position.
    template <typename Src>
    FORCE_INLINE void write_strided(
        const Noc& noc,
        const Src& src,
        uint32_t num_rows,
        uint32_t coalesced_num_pages_per_row,
        uint32_t coalesced_page_size,
        const typename noc_traits_t<Src>::src_args_type& src_args = {}) {
#ifdef ARCH_QUASAR
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t num_recv = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);

        const uint32_t row_bytes_per_recv = coalesced_num_pages_per_row * coalesced_page_size;
        const uint32_t bytes_per_recv = num_rows * row_bytes_per_recv;
        const uint32_t row_stride_in_stage = row_bytes_per_recv * num_recv;

        uint32_t src_addr = local_src_addr(noc, src, src_args);
        for (uint32_t i = 0; i < num_recv; ++i, src_addr += row_bytes_per_recv) {
            if (!owns_receiver(i)) {
                continue;
            }
            assert_contiguous_bytes(iface, sender_wr_offset(iface, i), bytes_per_recv);

            uint32_t current_src_addr = src_addr;
            destination_offset_bytes_ = 0;
            noc.set_async_write_state(*this, coalesced_page_size, {.receiver_idx = i});
            const auto write_page = [&](uint32_t page_src_addr, uint32_t page_bytes) {
                noc.async_write_with_state(
                    CoreLocalMem<uint32_t>(page_src_addr), *this, page_bytes, {}, {.receiver_idx = i});
            };
            for (uint32_t h = 0; h < num_rows; ++h) {
                const uint32_t row_src_start = current_src_addr;
                for (uint32_t w = 0; w < coalesced_num_pages_per_row; ++w) {
                    if (h + 1 == num_rows && w + 1 == coalesced_num_pages_per_row) {
                        // The receiver's last page orders its rows ahead of the credit.
                        write_flush_tagged(current_src_addr, coalesced_page_size, write_page);
                    } else {
                        write_page(current_src_addr, coalesced_page_size);
                    }
                    current_src_addr += coalesced_page_size;
                    destination_offset_bytes_ += coalesced_page_size;
                }
                current_src_addr = row_src_start + row_stride_in_stage;
            }
        }
        destination_offset_bytes_ = 0;
#else
        write_strided_impl</*push=*/false>(
            noc, src, 0, num_rows, coalesced_num_pages_per_row, coalesced_page_size, src_args);
#endif
    }

    // write_strided, flush_writes and push_back(num_entries) in one pass: each receiver is credited right
    // behind its rows. Returns with the writes flushed, so src may be reused.
    //
    // WH/BH need no flush between a receiver's rows and its credit. A posted flush only waits for the rows to
    // leave this core's NIU, and requests on one static VC already leave it in the order their NOC_CMD_CTRL
    // writes were issued and keep that order along their shared route (tt-isa-documentation,
    // WormholeB0/NoC/Ordering.md). The rows and the credit are both on NOC_UNICAST_WRITE_VC, so they reach
    // the receiver in the same order with or without the flush; remote_cb_push_back_and_write_pages credits
    // the same way. Each credit atomic then finds its command buffer idle instead of queueing behind the
    // previous receiver's.
    template <typename Src>
    FORCE_INLINE void write_strided_and_push_back(
        const Noc& noc,
        const Src& src,
        uint32_t num_entries,
        uint32_t num_rows,
        uint32_t coalesced_num_pages_per_row,
        uint32_t coalesced_page_size,
        const typename noc_traits_t<Src>::src_args_type& src_args = {}) {
#ifdef ARCH_QUASAR
        write_strided(noc, src, num_rows, coalesced_num_pages_per_row, coalesced_page_size, src_args);
        flush_writes(noc);
        push_back(num_entries, noc);
#else
        write_strided_impl</*push=*/true>(
            noc, src, num_entries, num_rows, coalesced_num_pages_per_row, coalesced_page_size, src_args);
        flush_writes(noc);
#endif
    }

    // Broadcast: write n entries of identical data from src to owned receivers
    // at their current write position. Uses loop-unicast (hardware NOC multicast requires
    // a rectangular destination grid). For different bytes per receiver, use
    // write_to_receiver / write_strided instead.
    template <typename Src>
    FORCE_INLINE void write_broadcast(
        const Noc& noc,
        const Src& src,
        uint32_t num_entries,
        const typename noc_traits_t<Src>::src_args_type& src_args = {}) {
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        ASSERT(iface.fifo_page_size != 0);
        ASSERT(num_entries * iface.fifo_page_size != 0 || num_entries == 0);
        if (num_entries == 0) {
            return;
        }
        const uint32_t num_recv = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);
        for (uint32_t i = 0; i < num_recv; ++i) {
            write_to_receiver(noc, i, src, num_entries, src_args);
        }
    }

    // Write n entries from src to a single receiver (receiver_idx) at that
    // receiver's write position.  Does NOT increment credits.  Pair with push_back()
    // (collective credit after all per-receiver writes) or push_back_to_receiver()
    // (per-receiver credit) as appropriate.
    // Multi-DM: no-op when this hart does not own receiver_idx.
    // Quasar: NocOptions::TXN_ID tags the write with noc_opts.trid, so flush_writes with the same id waits on
    // this sender's writes alone rather than on every write from the core.
    template <NocOptions opts = NocOptions::DEFAULT, typename Src>
    FORCE_INLINE void write_to_receiver(
        const Noc& noc,
        uint32_t receiver_idx,
        const Src& src,
        uint32_t num_entries,
        const typename noc_traits_t<Src>::src_args_type& src_args = {},
        const NocOptVals& noc_opts = {}) {
        static_assert(
            !has_flag(opts, NocOptions::CUSTOM_VC),
            "A payload must go on NOC_UNICAST_WRITE_VC, the credit's VC, to reach its receiver ahead of the credit");
        if (!owns_receiver(receiver_idx)) {
            return;
        }
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t entry_size = iface.fifo_page_size;
        const uint32_t len_bytes = num_entries * entry_size;
        const uint32_t wr_offset = sender_wr_offset(iface, receiver_idx);
        assert_contiguous_write(iface, wr_offset, num_entries);
        destination_offset_bytes_ = 0;
#ifdef ARCH_QUASAR
        write_flush_tagged(
            local_src_addr(noc, src, src_args), len_bytes, [&](uint32_t part_src_addr, uint32_t part_bytes) {
                noc.async_write<opts>(
                    CoreLocalMem<uint32_t>(part_src_addr),
                    *this,
                    part_bytes,
                    {},
                    {.receiver_idx = receiver_idx},
                    noc_opts);
            });
#else
        static_assert(!has_flag(opts, NocOptions::TXN_ID), "flush_writes cannot wait on a transaction id here");
        noc.async_write<opts | NocOptions::POSTED>(
            src, *this, len_bytes, src_args, {.receiver_idx = receiver_idx}, noc_opts);
#endif
    }

#ifdef ARCH_QUASAR
    // The last packet of a write that write_to_receiver_head started, for write_to_receiver_tail to issue.
    struct WriteTail {
        uint32_t receiver_idx = 0;
        uint32_t src_addr = 0;
        // Its place in the receiver's ring, as an offset from the ring's base.
        uint32_t ring_offset = 0;
        uint32_t len_bytes = 0;
    };

    // write_to_receiver in two calls, so this core can do other work while the payload streams out of its L1. The
    // NoC sends a transfer's packets one after another and a core's next transfer on the same command buffer waits
    // for them, so the flush-tagged last packet, which has to be a transfer of its own, holds the core until the
    // rest of the payload has gone out. write_to_receiver_head issues every packet but the last and returns the
    // last for write_to_receiver_tail, which the caller issues later: before any other write from this core and
    // before crediting the receiver, and before relying on the write's transaction id to say the write has left.
    // Arguments as for write_to_receiver, including `pending_entries`; the write must not be empty.
    template <NocOptions opts = NocOptions::DEFAULT, typename Src>
    FORCE_INLINE WriteTail write_to_receiver_head(
        const Noc& noc,
        uint32_t receiver_idx,
        const Src& src,
        uint32_t num_entries,
        const typename noc_traits_t<Src>::src_args_type& src_args = {},
        const NocOptVals& noc_opts = {},
        uint32_t pending_entries = 0) {
        static_assert(
            !has_flag(opts, NocOptions::CUSTOM_VC),
            "A payload must go on NOC_UNICAST_WRITE_VC, the credit's VC, to reach its receiver ahead of the credit");
        ASSERT(owns_receiver(receiver_idx));
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t len_bytes = num_entries * iface.fifo_page_size;
        ASSERT(len_bytes != 0);
        const uint32_t cursor = sender_wr_offset(iface, receiver_idx);
        uint32_t pending_units = 0;
        const uint32_t wr_offset = offset_after_pending(iface, cursor, pending_entries, pending_units);
        assert_contiguous_write(iface, wr_offset, num_entries);
        const uint32_t src_addr = local_src_addr(noc, src, src_args);
        const uint32_t head_bytes = flush_tagged_head_bytes(len_bytes);
        if (head_bytes != 0) {
            destination_offset_bytes_ = wr_offset - cursor;
            noc.async_write<opts>(
                CoreLocalMem<uint32_t>(src_addr), *this, head_bytes, {}, {.receiver_idx = receiver_idx}, noc_opts);
            destination_offset_bytes_ = 0;
        }
        return {
            .receiver_idx = receiver_idx,
            .src_addr = src_addr + head_bytes,
            .ring_offset = wr_offset + head_bytes,
            .len_bytes = len_bytes - head_bytes};
    }

    // Issues the flush-tagged last packet of a write write_to_receiver_head started, with the same NocOptions and
    // transaction id. Credits for earlier writes to the receiver may have come in between.
    template <NocOptions opts = NocOptions::DEFAULT>
    FORCE_INLINE void write_to_receiver_tail(const Noc& noc, const WriteTail& tail, const NocOptVals& noc_opts = {}) {
        // Unsigned, so a tail placed before the cursor's current place in the ring's lap comes out right.
        destination_offset_bytes_ = tail.ring_offset - sender_wr_offset(interface_.sender, tail.receiver_idx);
        issue_flush_tagged([&] {
            noc.async_write<opts>(
                CoreLocalMem<uint32_t>(tail.src_addr),
                *this,
                tail.len_bytes,
                {},
                {.receiver_idx = tail.receiver_idx},
                noc_opts);
        });
        destination_offset_bytes_ = 0;
    }
#endif

    // Waits until this core's payload writes have left its L1, so their source may be reused. It does not wait
    // for them to land: the payload and the credit that follows both go on NOC_UNICAST_WRITE_VC, which reaches
    // a receiver in issue order, and on Quasar each payload's last packet also carries the flush tag
    // (write_flush_tagged) so the receiver commits it first. With NocOptions::TXN_ID (Quasar only) it waits
    // only on writes tagged noc_opts.trid.
    template <NocOptions opts = NocOptions::DEFAULT>
    FORCE_INLINE void flush_writes(const Noc& noc = Noc{}, const NocOptVals& noc_opts = {}) {
#ifdef ARCH_QUASAR
        noc.async_writes_flushed<opts>(noc_opts);
#else
        noc.async_writes_flushed<opts | NocOptions::POSTED>();
#endif
    }

    // Credit-only: NOC-inc pages_sent on owned receivers by num_entries. Crediting a
    // receiver is also what advances its stored write cursor.
    // Call after all write_* for this slot.
    FORCE_INLINE void push_back(uint32_t num_entries, const Noc& noc = Noc{}) {
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t num_recv = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);
        const uint8_t noc_id = noc.get_noc_id();
        uint32_t max_units = 0;
        for (uint32_t i = 0; i < num_recv; ++i) {
            if (!owns_receiver(i)) {
                continue;
            }
            const uint32_t wr_offset = sender_wr_offset(iface, i);
            assert_contiguous_write(iface, wr_offset, num_entries);
            const uint32_t units = increment_sender_credits_for_receiver<detail::default_noc_mode>(
                iface, i, num_entries, wr_offset, receiver_noc_base(iface, i, noc_id), noc_id, true, write_at_cmd_buf);
            max_units = units > max_units ? units : max_units;
        }
        lower_free_units_floor(max_units);
    }

    // Credit-only for one receiver: NOC-inc pages_sent on receiver_idx by num_entries,
    // which also advances that receiver's stored write cursor. Used for round-robin /
    // uneven per-receiver credit distribution (caller manages receiver index).
    // Multi-DM: no-op when this hart does not own receiver_idx.
    FORCE_INLINE void push_back_to_receiver(uint32_t receiver_idx, uint32_t num_entries, const Noc& noc = Noc{}) {
        if (!owns_receiver(receiver_idx)) {
            return;
        }
        CrossNodeSenderDFBInterface& iface = interface_.sender;

        const uint32_t wr_offset = sender_wr_offset(iface, receiver_idx);
        assert_contiguous_write(iface, wr_offset, num_entries);
        const uint8_t noc_id = noc.get_noc_id();
        lower_free_units_floor(increment_sender_credits_for_receiver<detail::default_noc_mode>(
            iface,
            receiver_idx,
            num_entries,
            wr_offset,
            receiver_noc_base(iface, receiver_idx, noc_id),
            noc_id,
            true,
            write_at_cmd_buf));
    }

#endif  // !COMPILE_FOR_TRISC

    // Wait until owned receivers have acked all pages_sent (drains this hart's pipeline).
    FORCE_INLINE void barrier() {
        WAYPOINT("CNBW");
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t num_recv = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);
        const uint32_t P = num_credit_lanes();
        for (uint32_t i = 0; i < num_recv; ++i) {
            if (!owns_receiver(i)) {
                continue;
            }
            for (uint32_t lane = 0; lane < P; ++lane) {
                volatile tt_l1_ptr uint32_t* sent_ptr = local_sent_ptr(iface, i, lane);
                volatile tt_l1_ptr uint32_t* acked_ptr = local_acked_ptr(iface, i, lane);
                while (true) {
                    if (load_remote_l1_credit(acked_ptr) == *sent_ptr) {
                        break;
                    }
                }
            }
        }
        free_units_floor_ = fifo_size() / L1_ALIGNMENT;  // every owned ring is empty
        WAYPOINT("CNBD");
    }

    // Whether receiver_idx has acked every entry sent to it on every lane: barrier()'s condition for one
    // receiver, without waiting. Lets a sender that must also watch for something else (a termination
    // request) wait for a drain in its own loop.
    FORCE_INLINE bool receiver_drained(uint32_t receiver_idx) {
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        for (uint32_t lane = 0; lane < num_credit_lanes(); ++lane) {
            if (load_remote_l1_credit(local_acked_ptr(iface, receiver_idx, lane)) !=
                *local_sent_ptr(iface, receiver_idx, lane)) {
                return false;
            }
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // Receiver-side API
    // -----------------------------------------------------------------------

    // Spin until this hart's lane has space for num_entries owned slots.
    // P=1: contiguous FIFO credits (legacy, may include trailing gap units).
    // P>1: lane credits; num_entries are owned strides (e.g. tid0: slots 0,P,2P,…).
    FORCE_INLINE void wait_front(uint32_t num_entries) {
        WAYPOINT("CNWF");
        CrossNodeReceiverDFBInterface& iface = interface_.receiver;
        const uint32_t P = num_credit_lanes();
        const uint32_t entry_size = iface.fifo_page_size;
        volatile tt_l1_ptr uint32_t* acked_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iface.aligned_pages_acked_ptr);
        volatile tt_l1_ptr uint32_t* sent_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iface.aligned_pages_sent_ptr);
        uint32_t units_needed = 0;
        if (P == 1) {
            const uint32_t payload_bytes = num_entries * entry_size;
            // A read window may straddle the wrap (the caller keeps a lookahead over the ring end);
            // only asking for more than the ring holds is a bug. units_for_read is already wrap-aware,
            // and the GlobalCB twin (remote_cb_wait_front) allows the same straddle.
            ASSERT(payload_bytes <= iface.fifo_limit_page_aligned - iface.fifo_start_addr);
            const uint32_t rd_offset = iface.fifo_rd_ptr - iface.fifo_start_addr;
            units_needed = units_for_read(iface, rd_offset, payload_bytes);
        } else {
            units_needed = num_entries * units_per_entry(iface);
            (void)entry_size;
        }
        uint32_t sent = 0;
        uint32_t acked = 0;
        do {
            sent = load_remote_l1_credit(sent_ptr);
            acked = *acked_ptr;
        } while ((sent - acked) < units_needed);
        WAYPOINT("CNWD");
    }

#if !defined(COMPILE_FOR_TRISC)
    // Advance read pointer and NOC-inc pages_acked on sender.
    // If bind_relay() was called, waits until compute has consumed num_entries first.
    FORCE_INLINE void pop_front(uint32_t num_entries, const Noc& noc = Noc{}) {
        if (interface_.receiver.relay_id != RELAY_DFB_INVALID) {
            ASSERT(relay_bound_);
            wait_relay_consumed(num_entries);
        }
        pop_front_impl(num_entries, noc);
    }
#endif  // !COMPILE_FOR_TRISC

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    // Number of receivers connected to this PrefetcherPipe (sender participant cores only).
    FORCE_INLINE uint32_t num_receivers() {
        const CrossNodeSenderDFBInterface& iface = interface_.sender;
        return cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);
    }

    // Partition-R ownership from the kernel thread config (get_num_threads / get_my_thread_id).
    // Hart tid owns receivers where r % P == tid. WH/BH report P=1, tid=0: every receiver is owned.
    FORCE_INLINE bool owns_receiver(uint32_t receiver_idx) const {
        // One thread owns every receiver, without the division, which costs tens of cycles on a data-movement core.
        const uint32_t num_threads = get_num_threads();
        return num_threads == 1 || (receiver_idx % num_threads) == get_my_thread_id();
    }

    // Lock entries at the receiver's current front for direct CPU access. The pointer covers
    // num_entries contiguous entries, so with P > 1 lanes (where this hart's entries are P
    // entries apart) only one entry may be locked at a time: lock, read, pop_front(1), repeat.
    [[nodiscard]] FORCE_INLINE auto scoped_read_lock(uint32_t num_entries = 1) {
        const CrossNodeReceiverDFBInterface& iface = interface_.receiver;
        ASSERT(num_entries == 1 || num_credit_lanes() == 1);
        ASSERT(iface.fifo_rd_ptr + num_entries * iface.fifo_page_size <= iface.fifo_limit_page_aligned);
#ifdef ARCH_QUASAR
        // Quasar DM L2 does not snoop NOC→TL1 fills; invalidate then hand out the uncached alias.
        invalidate_l2_cache_range(iface.fifo_rd_ptr, num_entries * iface.fifo_page_size);
        return make_dfb_scoped_lock<false>(iface.fifo_rd_ptr + MEM_L1_UNCACHED_BASE, []() {});
#else
        return make_dfb_scoped_lock<false>(iface.fifo_rd_ptr, []() {});
#endif
    }

    FORCE_INLINE uint32_t get_entry_size() { return interface_.sender.fifo_page_size; }

    // How many entries of the current size each receiver's ring holds. Sender participants only.
    FORCE_INLINE uint32_t ring_entries() const {
        return usable_offset(interface_.sender) / interface_.sender.fifo_page_size;
    }

    // True while the sender has published entries this receiver has not yet popped. Reads this
    // receiver's slot in each credit block -- the same two counters wait_front() compares -- so
    // where they live stays inside the class. Receiver participants only.
    FORCE_INLINE bool has_unconsumed_entries() {
        auto* acked_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.receiver.aligned_pages_acked_ptr);
        auto* sent_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.receiver.aligned_pages_sent_ptr);
        // pages_sent arrives via NOC; pages_acked is written by this receiver, so it is a plain
        // cached load -- the same pair of accesses wait_front() spins on.
        return load_remote_l1_credit(sent_ptr) != *acked_ptr;
    }

#if !defined(COMPILE_FOR_TRISC)
    // -----------------------------------------------------------------------
    // Host-declared relay DFB (DM → compute)
    // -----------------------------------------------------------------------

    // Producer-only view that owns the relay DFB, typed by the relay token's access patterns. Only
    // bind_relay() makes one, and it binds the relay before handing it out.
    template <dfb::AccessPattern Pap, dfb::AccessPattern Cap>
    class BasicRelayView {
    public:
        FORCE_INLINE void reserve_back(uint16_t num_entries) { dfb_.reserve_back(num_entries); }
        FORCE_INLINE void push_back(uint16_t num_entries) { dfb_.push_back(num_entries); }
        FORCE_INLINE uint16_t get_producer_share() const { return dfb_.get_producer_share(); }
        FORCE_INLINE uint32_t get_write_ptr() const { return dfb_.get_write_ptr(); }
        FORCE_INLINE uint32_t get_entry_size() const { return dfb_.get_entry_size(); }
        FORCE_INLINE uint32_t get_stride_size() const { return dfb_.get_stride_size(); }
        FORCE_INLINE uint32_t get_local_size_bytes() const { return dfb_.get_local_size_bytes(); }
        FORCE_INLINE uint32_t get_ring_span_bytes() const { return dfb_.get_ring_span_bytes(); }

    private:
        friend class PrefetcherPipe;
        FORCE_INLINE BasicRelayView(PrefetcherPipe& pipe, RelayDFBBindingToken<Pap, Cap> token) : dfb_(token) {
            pipe.bind_relay_dfb(dfb_);
        }
        DataflowBufferFor<Pap, Cap> dfb_;
    };

    using RelayView = BasicRelayView<dfb::AccessPattern::UNKNOWN, dfb::AccessPattern::UNKNOWN>;

    // Open the relay DFB the host registered for this slot (DataflowBufferSpec::
    // prefetcher_pipe_relays) untyped, and bind it exactly like the typed form below.
    // Multi-producer: each pipe-consumer hart gets its own DataflowBuffer of the
    // same relay id; STRIDED pap partitions producer slots.
    FORCE_INLINE RelayView bind_relay() {
        ASSERT(!relay_bound_);
        ASSERT(interface_.receiver.relay_id != RELAY_DFB_INVALID);
        return RelayView(*this, RelayDFBBindingToken{interface_.receiver.relay_id});
    }

    template <dfb::AccessPattern Pap, dfb::AccessPattern Cap>
    [[nodiscard]] FORCE_INLINE BasicRelayView<Pap, Cap> bind_relay(RelayDFBBindingToken<Pap, Cap> token) {
        return BasicRelayView<Pap, Cap>(*this, token);
    }
#endif

private:
#if !defined(COMPILE_FOR_TRISC)
    friend struct ::noc_traits_t<PrefetcherPipe>;
#endif

    // Everything past locating the config page, shared by the Program-slot and DRAM-sender
    // constructors. `known_sender` is set when the caller already knows the page is a sender's, so
    // the receiver-only setup compiles out of that constructor.
    template <bool known_sender = false>
    FORCE_INLINE void init(uint32_t config_page_addr, uint32_t dense_entry_size, uint32_t relay_word) {
        setup_prefetcher_pipe_interface<known_sender>(interface_, config_page_addr, dense_entry_size, relay_word);

        // Fixed for the kernel's lifetime; read once here so the credit hot path never
        // re-loads them from the (uncached) config page.
        volatile tt_l1_ptr uint32_t* l1_config =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.sender.config_ptr);
        fifo_size_ = load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_FIFO_SIZE);
#ifdef ARCH_QUASAR
        // Active lanes P come with the program (kernel-config slot), not from the persistent
        // page, so every kernel of one program sees the same P in dispatch order.
        num_credit_lanes_ = static_cast<uint8_t>(prefetcher_pipe_slot_credit_lanes(relay_word));
#else
        num_credit_lanes_ = 1;  // capacity is 1 lane; host never packs a P field for WH/BH
#endif
        ASSERT(num_credit_lanes_ >= 1 && num_credit_lanes_ <= credit_lane_capacity());

#if !defined(COMPILE_FOR_TRISC)

        const bool is_sender =
            known_sender || static_cast<bool>(load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_IS_SENDER));
        const uint32_t applied_entry_size =
            load_prefetcher_pipe_config_word(l1_config, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE);
        // Same-epoch relaunch: setup already restored the checkpoint + this program's
        // entry size. Skip resize so a producer can relaunch and keep
        // filling free space while outstanding credits wait for an offline consumer.
        // A changed entry size snaps this endpoint and publishes/consumes pad credits;
        // it does not drain payload already in flight at the peer's old entry size.
        // Multi-DM: only tid 0 mutates shared config; others re-setup after the barrier.
        // Drop any cached copy of this core's credit words before anyone touches them, so a
        // host reset / the previous program's flushed values in TL1 are what every hart sees
        // (as long as the lines are clean, as the previous pipe's dtor flush leaves them).
        // Not multi-DM specific: it is the Quasar cost of reading credit words through the
        // cache at all (P == 1 included). Compiles out on WH/BH, and sync_threads() returns
        // immediately when the kernel has one thread, so the single-thread path only pays
        // the one-time invalidate here and the flush in the dtor.
        writeback_invalidate_local_credit_lines(/*lane_offset_bytes=*/0);
        sync_threads();
        if (dense_entry_size != applied_entry_size) {
            if (get_my_thread_id() == 0) {
                const uint8_t noc_id = noc_index;
                if (is_sender) {
                    resize_sender_interface<true>(dense_entry_size, noc_id);
                    store_prefetcher_pipe_config_word(
                        l1_config, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE, interface_.sender.fifo_page_size);
                } else {
                    resize_receiver_interface<true>(dense_entry_size, noc_id);
                    store_prefetcher_pipe_config_word(
                        l1_config, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE, interface_.receiver.fifo_page_size);
                }
            }
            sync_threads();
            if (get_my_thread_id() != 0) {
                setup_prefetcher_pipe_interface<known_sender>(
                    interface_, config_page_addr, dense_entry_size, relay_word);
            }
        }
        if (!is_sender) {
            bind_receiver_credit_lane();
        }
#endif
    }

    CrossNodeDFBInterface interface_;
    uint8_t prefetcher_pipe_id_ = 0;
    uint8_t num_credit_lanes_ = 1;  // active lanes P (kernel-config slot), read once in the ctor
    uint32_t fifo_size_ = 0;        // full ring allocation (config word[3]); credit modulus
    uint32_t destination_offset_bytes_ = 0;
    // Single credit lane: units every owned receiver had free at the last reserve_back poll or barrier, less
    // every credit published since. Free space only grows while this core is not crediting, so while this
    // covers a reservation, reserve_back need not read any credit word.
    uint32_t free_units_floor_ = 0;

#if !defined(COMPILE_FOR_TRISC)
    bool relay_bound_ = false;
    // Relay pages per pipe entry, fixed at bind_relay() (see prefetcher_pipe_relay_pages_per_entry).
    uint16_t relay_pages_per_entry_ = 1;
    // This hart's relay entries per push, fixed at bind_relay().
    uint16_t relay_share_ = 1;
#ifndef ARCH_QUASAR
    uint16_t relay_entries_acked_checkpoint_ = 0;
#endif
#if defined(ARCH_BLACKHOLE)
    // Bit i set => this pipe issued a (forced non-posted) credit atomic on NOC i.
    uint8_t atomic_noc_mask_ = 0;
#endif

    FORCE_INLINE void note_credit_atomic_noc(uint8_t noc_id) {
#if defined(ARCH_BLACKHOLE)
        atomic_noc_mask_ |= static_cast<uint8_t>(1u << noc_id);
#endif
    }

    // The local L1 address a write reads its source from, noting the read for op-to-op R/W inference
    // (api/dataflow/buf_rw_note.h).
    template <typename Src>
    static FORCE_INLINE uint32_t
    local_src_addr(const Noc& noc, const Src& src, const typename noc_traits_t<Src>::src_args_type& src_args) {
        tt_buf_rw::note_if_bound<tt_buf_rw::kRead, Src>();
        return noc_traits_t<Src>::template src_addr<Noc::AddressType::LOCAL_L1>(src, noc, src_args);
    }

#ifdef ARCH_QUASAR
    // Writes len_bytes from src_addr at destination_offset_bytes_ through issue(src_addr, len_bytes), with the
    // NoC flush tag on the last packet. Quasar delivers one VC's packets to a receiver in order but may commit
    // them to its L1 out of order; the receiver commits every packet before a flush-tagged one ahead of
    // anything after it, so the credit atomic that follows on NOC_UNICAST_WRITE_VC cannot land before the
    // payload. Only the last packet carries the tag, as each tagged packet holds the receiver's later
    // commits. The overlay cuts a transfer into NOC_OVERLAY_MAX_BYTES_IN_PACKET packets from its start, so
    // the last packet is what is left after the whole ones, sent as its own transfer.
    template <typename Issue>
    FORCE_INLINE void write_flush_tagged(uint32_t src_addr, uint32_t len_bytes, Issue&& issue) {
        const uint32_t head_bytes = flush_tagged_head_bytes(len_bytes);
        if (head_bytes != 0) {
            issue(src_addr, head_bytes);
        }
        destination_offset_bytes_ += head_bytes;
        issue_flush_tagged([&] { issue(src_addr + head_bytes, len_bytes - head_bytes); });
        destination_offset_bytes_ -= head_bytes;
    }

    // The bytes of a `len_bytes` write that go before its flush-tagged last packet (write_flush_tagged).
    static constexpr uint32_t flush_tagged_head_bytes(uint32_t len_bytes) {
        return len_bytes == 0 ? 0 : (len_bytes - 1) / NOC_OVERLAY_MAX_BYTES_IN_PACKET * NOC_OVERLAY_MAX_BYTES_IN_PACKET;
    }

    // Issues a write's last packet through issue() with the NoC flush tag (write_flush_tagged).
    template <typename Issue>
    static FORCE_INLINE void issue_flush_tagged(Issue&& issue) {
        noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/true);
        issue();
        noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/false);
    }
#endif

    // [base, base + size) of the credit words this core writes through the cached view: the
    // whole SENT block on the sender, this receiver's ACKED slots (all lanes) on a receiver.
    // lane_offset_bytes is tid * L1_ALIGNMENT once bind_receiver_credit_lane has run, else 0.
    FORCE_INLINE void local_credit_range(uint32_t lane_offset_bytes, uint32_t& base, uint32_t& size) const {
        volatile tt_l1_ptr uint32_t* l1_config =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.sender.config_ptr);
        const bool is_sender = static_cast<bool>(load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_IS_SENDER));
        const uint32_t cap = credit_lane_capacity();
        if (is_sender) {
            const CrossNodeSenderDFBInterface& iface = interface_.sender;
            base = iface.aligned_pages_sent_ptr;
            size = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr) * cap * L1_ALIGNMENT;
        } else {
            base = interface_.receiver.aligned_pages_acked_ptr - lane_offset_bytes;
            size = cap * L1_ALIGNMENT;
        }
    }

    FORCE_INLINE uint32_t receiver_lane_offset_bytes() const {
        volatile tt_l1_ptr uint32_t* l1_config =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(interface_.sender.config_ptr);
        const bool is_sender = static_cast<bool>(load_prefetcher_pipe_config_word(l1_config, REMOTE_DFB_CFG_IS_SENDER));
        if (is_sender || num_credit_lanes() == 1) {
            return 0;
        }
        return get_my_thread_id() * L1_ALIGNMENT;
    }

    // Quasar: write back and invalidate the cached copies (L1 D$ of this hart + shared L2) of the local credit lines,
    // so the next reads come from TL1. Not a discard, which would lose a dirty line's credit writes or neighbours.
    FORCE_INLINE void writeback_invalidate_local_credit_lines(uint32_t lane_offset_bytes) const {
#ifdef ARCH_QUASAR
        uint32_t base = 0;
        uint32_t size = 0;
        local_credit_range(lane_offset_bytes, base, size);
        constexpr uint32_t line = 64;
        for (uint32_t addr = base & ~(line - 1); addr < base + size; addr += line) {
            flush_l1_dcache(addr);
        }
        flush_l2_cache_range(base, size);
#else
        (void)lane_offset_bytes;
#endif
    }

    // Quasar: write the local credit lines back to TL1 (probes every DM hart's L1 D$).
    FORCE_INLINE void flush_local_credit_lines(uint32_t lane_offset_bytes) const {
#ifdef ARCH_QUASAR
        uint32_t base = 0;
        uint32_t size = 0;
        local_credit_range(lane_offset_bytes, base, size);
        flush_l2_cache_range(base, size);
#else
        (void)lane_offset_bytes;
#endif
    }

    // Aligns the relay's slots with the receiver's current cursor and page size, on every thread,
    // so each lane of a multi-lane receiver resumes at its own position. TRISC aligns in its ctor.
    DFB_TEMPLATE_DECL
    FORCE_INLINE void bind_relay_dfb(DFB_CLASS& relay) {
        const CrossNodeReceiverDFBInterface& iface = interface_.receiver;
        ASSERT(iface.relay_id != RELAY_DFB_INVALID);
        ASSERT(relay.get_id() == iface.relay_id);
        ASSERT(!relay_bound_);
        // Before anything re-pages the relay: it still has the page size firmware set from the relay's
        // config, which fixes how many relay pages one pipe entry is.
        relay_pages_per_entry_ =
            static_cast<uint16_t>(prefetcher_pipe_relay_pages_per_entry(iface.relay_id, iface.fifo_page_size));
        relay_share_ = relay.get_producer_share();
        sync_threads();  // every producer hart has constructed its relay before any of them aligns
        align_local_dfb_to_prefetcher_pipe_receiver_iface(iface.relay_id, iface, relay_pages_per_entry_, relay_share_);
#ifndef ARCH_QUASAR
        const uintptr_t entries_acked_ptr = reinterpret_cast<uintptr_t>(get_cb_tiles_acked_ptr(iface.relay_id));
        relay_entries_acked_checkpoint_ = static_cast<uint16_t>(reg_read(entries_acked_ptr));
#endif
        sync_threads();
        relay_bound_ = true;
    }

    FORCE_INLINE void wait_relay_consumed(uint32_t num_entries) {
        WAYPOINT("PDCW");
        const uint16_t relay_dfb_id = interface_.receiver.relay_id;
#ifdef ARCH_QUASAR
        // After the relay.push_back(N), HW posted already marks those entries;
        // wait until consumer acked catches posted on every TC.
        (void)num_entries;
        dfb_dm_wait_relay_consumer_caught_up(get_local_dfb_interface(relay_dfb_id));
#else
        // The relay's consumer acks relay pages, relay_pages_per_entry_ of them per pipe entry.
        const uint32_t num_pages = num_entries * relay_pages_per_entry_;
        ASSERT(num_pages <= get_local_cb_interface(relay_dfb_id).fifo_num_pages);
        const uintptr_t entries_acked_ptr = reinterpret_cast<uintptr_t>(get_cb_tiles_acked_ptr(relay_dfb_id));
        uint16_t entries_acked;
        do {
            invalidate_l1_cache();
            entries_acked = static_cast<uint16_t>(reg_read(entries_acked_ptr));
        } while (static_cast<uint16_t>(entries_acked - relay_entries_acked_checkpoint_) < num_pages);
        relay_entries_acked_checkpoint_ = static_cast<uint16_t>(relay_entries_acked_checkpoint_ + num_pages);
#endif
        WAYPOINT("PDCD");
    }
#endif

#if !defined(COMPILE_FOR_TRISC)
    FORCE_INLINE void pop_front_impl(uint32_t num_entries, const Noc& noc) {
        CrossNodeReceiverDFBInterface& iface = interface_.receiver;
        const uint32_t P = num_credit_lanes();
        const uint32_t entry_size = iface.fifo_page_size;
        uint32_t num_units = 0;
        if (P == 1) {
            const uint32_t payload_bytes = num_entries * entry_size;
            // A pop may straddle the wrap, matching wait_front and the GlobalCB twin
            // (remote_cb_pop_front); only popping more than the ring holds is a bug.
            ASSERT(payload_bytes <= iface.fifo_limit_page_aligned - iface.fifo_start_addr);
            const uint32_t rd_offset = iface.fifo_rd_ptr - iface.fifo_start_addr;
            num_units = units_for_read(iface, rd_offset, payload_bytes);
            // Carry the remainder past the wrap rather than snapping to the base: a batched pop that
            // crosses the usable limit resumes that many bytes into the ring. units_for_read has
            // already credited the trailing gap this crossing skips.
            const uint32_t next_rd_ptr = iface.fifo_rd_ptr + payload_bytes;
            iface.fifo_rd_ptr = next_rd_ptr >= iface.fifo_limit_page_aligned
                                    ? iface.fifo_start_addr + (next_rd_ptr - iface.fifo_limit_page_aligned)
                                    : next_rd_ptr;
        } else {
            const uint32_t stride = entry_size * P;
            num_units = num_entries * units_per_entry(iface);
            for (uint32_t e = 0; e < num_entries; ++e) {
                iface.fifo_rd_ptr += stride;
                if (iface.fifo_rd_ptr >= iface.fifo_limit_page_aligned) {
                    iface.fifo_rd_ptr = iface.fifo_start_addr + get_my_thread_id() * entry_size;
                }
            }
        }

        const uint8_t noc_id = noc.get_noc_id();
#if defined(ARCH_QUASAR) && !defined(NOC_API_V1)
        if (P == 1) {
            ack_with_total(iface, num_units, noc_id);
            return;
        }
#endif
        note_credit_atomic_noc(noc_id);
        detail::update_pages_acked<detail::default_noc_mode>(
            reinterpret_cast<const RemoteReceiverCBInterface&>(iface), num_units, noc_id, true, write_at_cmd_buf);
    }

#if defined(ARCH_QUASAR) && !defined(NOC_API_V1)
    // Acks `num_units` by writing this receiver's new acked total to the sender's acked word, where other arches add
    // them with an atomic. The two leave the same value: only this receiver writes that word (single credit lane), and
    // the host starts it at this receiver's value. The write carries the NoC snoop tag, so the sender core's L2 never
    // keeps a stale copy and a sender can read the word through its cache (ReceiverRing::acked_addr). With inline
    // writes on in the sender's snoop master (NOC_SNOOP_TL_MASTER_CFG, on in the register default), the new total
    // lands in that L2, where a snooped atomic would only invalidate the line. Posted and inline, on the write command
    // buffer: the only kind that carries packet tags. The caller may keep its own state on that buffer across
    // pop_front (a *_set_state write it repeats with *_with_state), so every register the ack sets is put back as it
    // was. With NOC_API_V1 every DM of the core shares that buffer, so there the ack stays an atomic.
    //
    // Nothing checks the two snooped-write rules (overlay::PacketTags::snoop) on this path; the layout keeps both:
    //   - AIHWE-6502, start on a 16 B boundary: the ack writes word 0 of this receiver's L1_ALIGNMENT slot in the
    //     sender's ACKED block, which starts on a PREFETCHER_PIPE_CREDIT_BLOCK_ALIGN boundary.
    //   - AIHWE-4616, no line the sender's DM cores write through their cache: the ACKED block's lines hold only
    //     NoC-written words (remote_dfb_config_layout.h), which a sender only reads.
    FORCE_INLINE static void ack_with_total(
        const CrossNodeReceiverDFBInterface& iface, uint32_t num_units, uint8_t noc_id) {
        ASSERT(iface.remote_pages_acked_ptr % 16 == 0);  // AIHWE-6502
        volatile tt_l1_ptr uint32_t* acked_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iface.aligned_pages_acked_ptr);
        const uint32_t total = *acked_ptr + num_units;
        *acked_ptr = total;
        const uint64_t sender_acked_noc_addr =
            get_noc_addr(iface.sender_noc_x, iface.sender_noc_y, iface.remote_pages_acked_ptr, noc_id);
        DEBUG_SANITIZE_NOC_ADDR(noc_id, sender_acked_noc_addr, sizeof(uint32_t));

        constexpr uint32_t kMisc = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MISC_REG_OFFSET / 8;
        constexpr uint32_t kReqVc = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8;
        constexpr uint32_t kRespVc = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8;
        constexpr uint32_t kDestAddr = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8;
        [[maybe_unused]] constexpr uint32_t kDestCoord = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_COORD_REG_OFFSET / 8;
        constexpr uint32_t kLen = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8;
        constexpr uint32_t kTags = TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_PACKET_TAGS_REG_OFFSET / 8;
        const uint64_t saved_misc = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kMisc);
        const uint64_t saved_req_vc = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kReqVc);
        const uint64_t saved_resp_vc = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kRespVc);
        const uint64_t saved_dest_addr = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kDestAddr);
#if !defined(NOC_API_V3)
        const uint64_t saved_dest_coord = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kDestCoord);
#endif
        const uint64_t saved_len = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kLen);
        const uint64_t saved_tags = __builtin_riscv_ttrocc_cmdbuf_rd_reg(write_cmd_buf, kTags);

        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kMisc, CMD_BUF_MISC_WRITE_TRANS | CMD_BUF_MISC_POSTED);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kReqVc, NOC_UNICAST_WRITE_VC);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kRespVc, NOC_OVERLAY_WR_RESP_VC);
#if defined(NOC_API_V3)
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kDestAddr, sender_acked_noc_addr);
#else
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kDestAddr, static_cast<uint32_t>(sender_acked_noc_addr));
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            write_cmd_buf,
            kDestCoord,
            static_cast<uint32_t>(sender_acked_noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
#endif
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kLen, sizeof(uint32_t));
        noc_set_packet_tags<write_cmd_buf>(/*snoop=*/true, /*flush=*/false);
        __builtin_riscv_ttrocc_cmdbuf_issue_inline_trans(write_cmd_buf, total);

        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kMisc, saved_misc);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kReqVc, saved_req_vc);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kRespVc, saved_resp_vc);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kDestAddr, saved_dest_addr);
#if !defined(NOC_API_V3)
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kDestCoord, saved_dest_coord);
#endif
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kLen, saved_len);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(write_cmd_buf, kTags, saved_tags);
    }
#endif
#endif

#ifdef PREFETCHER_PIPE_TEST_HELPERS
    friend void test_stale_commit_after_resize(
        PrefetcherPipe&, uint32_t new_entry_size, uint32_t stale_entry_size, uint32_t poison_wr_ptr);
#endif

#if !defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
    // write_strided's walk over the owned receivers. With push, each receiver is also credited num_entries
    // right behind its rows (see write_strided_and_push_back); the caller still flushes the writes.
    template <bool push, typename Src>
    FORCE_INLINE void write_strided_impl(
        const Noc& noc,
        const Src& src,
        uint32_t num_entries,
        uint32_t num_rows,
        uint32_t coalesced_num_pages_per_row,
        uint32_t coalesced_page_size,
        const typename noc_traits_t<Src>::src_args_type& src_args) {
        CrossNodeSenderDFBInterface& iface = interface_.sender;
        const uint32_t num_recv = cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr);
        const uint32_t row_bytes_per_recv = coalesced_num_pages_per_row * coalesced_page_size;
        const uint32_t row_stride_in_stage = row_bytes_per_recv * num_recv;
        const uint8_t noc_id = noc.get_noc_id();

        uint32_t src_addr = local_src_addr(noc, src, src_args);
        uint32_t max_units = 0;
        for (uint32_t i = 0; i < num_recv; ++i, src_addr += row_bytes_per_recv) {
            if (!owns_receiver(i)) {
                continue;
            }
            const uint32_t wr_offset = sender_wr_offset(iface, i);
            assert_contiguous_bytes(iface, wr_offset, num_rows * row_bytes_per_recv);
            const uint64_t noc_base = receiver_noc_base(iface, i, noc_id);
            detail::write_rows_to_receiver<NocOptions::POSTED>(
                noc,
                noc_base + iface.fifo_start_addr + wr_offset,
                src_addr,
                num_rows,
                coalesced_num_pages_per_row,
                coalesced_page_size,
                row_stride_in_stage);
            if constexpr (push) {
                assert_contiguous_write(iface, wr_offset, num_entries);
                const uint32_t units = increment_sender_credits_for_receiver<detail::default_noc_mode>(
                    iface, i, num_entries, wr_offset, noc_base, noc_id, true, write_at_cmd_buf);
                max_units = units > max_units ? units : max_units;
            }
        }
        if constexpr (push) {
            lower_free_units_floor(max_units);
        }
    }
#endif

    // Poll a credit word updated by a remote NOC atomic / write.
    // Quasar DM L2 does not snoop NOC→TL1; WH/BH needs invalidate_l1_cache.
    FORCE_INLINE static uint32_t load_remote_l1_credit(volatile tt_l1_ptr uint32_t* ptr) {
#ifdef ARCH_QUASAR
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reinterpret_cast<uintptr_t>(ptr) + MEM_L1_UNCACHED_BASE);
#else
        invalidate_l1_cache();
        return *ptr;
#endif
    }

    // Credit words this core owns (sent / wr_cursor on the sender, acked on the receiver) are
    // plain cached loads/stores. That is only safe because the config page keeps them in cache
    // lines that hold no NoC-written word (SENT and ACKED blocks, see
    // remote_dfb_config_layout.h): Quasar's DM L2 writes back whole 64B lines, so a dirty line
    // may only ever contain words this core wrote. Peer-written words are always read through
    // load_remote_l1_credit. Cached copies are dropped at construction
    // (writeback_invalidate_local_credit_lines) so a host reset in TL1 is observed while the lines are clean,
    // and written back at destruction (flush_local_credit_lines) so the values persist into the next
    // program.

    // Byte offset of (receiver_idx, lane)'s slot within either credit block. Layout stride is
    // credit_lane_capacity() (allocated slots); active P only selects which are used.
    FORCE_INLINE static uint32_t credit_slot_offset(uint32_t receiver_idx, uint32_t lane) {
        ASSERT(lane < credit_lane_capacity());
        return (receiver_idx * credit_lane_capacity() + lane) * L1_ALIGNMENT;
    }

    // Local entries_sent for receiver_idx's lane (default lane 0 = write-cursor slot).
    FORCE_INLINE static volatile tt_l1_ptr uint32_t* local_sent_ptr(
        const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx, uint32_t lane = 0) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            iface.aligned_pages_sent_ptr + credit_slot_offset(receiver_idx, lane));
    }

    // Local entries_acked for receiver_idx's lane (NoC-atomic target of that receiver hart).
    FORCE_INLINE static volatile tt_l1_ptr uint32_t* local_acked_ptr(
        const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx, uint32_t lane = 0) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            iface.aligned_pages_acked_ptr + credit_slot_offset(receiver_idx, lane));
    }

    // Receiver-side entries_sent slot on receiver_idx's core (same offset as local_sent_ptr).
    FORCE_INLINE static uint32_t remote_sent_ptr(
        const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx, uint32_t lane = 0) {
        return cross_node_dfb_remote_pages_sent_ptr(iface.num_receivers_and_remote_pages_sent_ptr) +
               credit_slot_offset(receiver_idx, lane);
    }

    // NoC address of local address 0 on receiver_idx's core: a local address there is added to it.
    FORCE_INLINE static uint64_t receiver_noc_base(
        const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx, uint8_t noc) {
        volatile tt_l1_ptr uint32_t* xy =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iface.receiver_noc_xy_ptr) + 2 * receiver_idx;
        return noc_address_backend::worker_address(
            load_prefetcher_pipe_config_word(xy, 0), load_prefetcher_pipe_config_word(xy, 1), 0, noc);
    }

    // Active pipe-consumer lanes P (kernel-config slot, cached in the ctor).
    FORCE_INLINE uint32_t num_credit_lanes() const { return num_credit_lanes_; }

    // Slots reserved per receiver in the config page (may exceed active lanes).
    FORCE_INLINE static constexpr uint32_t credit_lane_capacity() {
#ifdef ARCH_QUASAR
        return PREFETCHER_PIPE_MAX_CREDIT_LANES;
#else
        return 1u;
#endif
    }

    FORCE_INLINE static uint32_t units_per_entry(const CrossNodeSenderDFBInterface& iface) {
        return iface.fifo_page_size / L1_ALIGNMENT;
    }

    FORCE_INLINE static uint32_t units_per_entry(const CrossNodeReceiverDFBInterface& iface) {
        return iface.fifo_page_size / L1_ALIGNMENT;
    }

    FORCE_INLINE uint32_t lane_capacity_units(const CrossNodeSenderDFBInterface& iface) const {
        const uint32_t P = num_credit_lanes();
        const uint32_t ring_entries = usable_offset(iface) / iface.fifo_page_size;
        ASSERT(ring_entries % P == 0);
        return (ring_entries / P) * units_per_entry(iface);
    }

#if !defined(COMPILE_FOR_TRISC)
    // Point this hart at its credit lane and STRIDED rd_ptr (no-op when P==1).
    FORCE_INLINE void bind_receiver_credit_lane() {
        CrossNodeReceiverDFBInterface& iface = interface_.receiver;
        const uint32_t P = num_credit_lanes();
        const uint32_t tid = get_my_thread_id();
        ASSERT(tid < P);
        if (P == 1) {
            return;
        }
        iface.aligned_pages_sent_ptr += tid * L1_ALIGNMENT;
        iface.aligned_pages_acked_ptr += tid * L1_ALIGNMENT;
        iface.remote_pages_acked_ptr += tid * L1_ALIGNMENT;
        const uint32_t entry_size = iface.fifo_page_size;
        const uint32_t stride = entry_size * P;
        uint32_t next = iface.fifo_start_addr + align(iface.fifo_rd_ptr - iface.fifo_start_addr, entry_size);
        if (next >= iface.fifo_limit_page_aligned) {
            next = iface.fifo_start_addr;
        }
        uint32_t lane_base = iface.fifo_start_addr + tid * entry_size;
        if (next > lane_base) {
            const uint32_t delta = next - lane_base;
            lane_base = lane_base + ((delta + stride - 1) / stride) * stride;
        }
        if (lane_base >= iface.fifo_limit_page_aligned) {
            lane_base = iface.fifo_start_addr + tid * entry_size;
        }
        iface.fifo_rd_ptr = lane_base;
    }
#endif

    // Local entries_sent counter for one receiver (L1_ALIGNMENT units; written only by
    // this core, remotely mirrored on the receiver). Lane 0 holds the wr cursor.

    // Full allocation is the stable credit modulus across entry-size changes.
    FORCE_INLINE static uint32_t fifo_size(uint32_t config_ptr) {
        return load_prefetcher_pipe_config_word(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(config_ptr), REMOTE_DFB_CFG_FIFO_SIZE);
    }

    // Same value cached in the ctor for the hot path.
    FORCE_INLINE uint32_t fifo_size() const { return fifo_size_; }

    FORCE_INLINE static uint32_t usable_offset(const CrossNodeSenderDFBInterface& iface) {
        return iface.fifo_limit_page_aligned - iface.fifo_start_addr;
    }

    // A receiver's write cursor: a byte offset from the ring base, stored beside that receiver's
    // credit counters and advanced with them (see advance_wr_offset). Durable across programs for
    // the same reason the counters are -- it lives in the config page -- and independent of them
    // for the reason PREFETCHER_PIPE_SLOT_WR_OFFSET_WORD gives: entries_sent wraps at 2^32, which
    // only preserves a (sent % ring_units) derivation when ring_units is a power of two. Receivers
    // advance independently (Flow C), so each one carries its own cursor.
    FORCE_INLINE static volatile tt_l1_ptr uint32_t* local_wr_offset_ptr(
        const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx) {
        return local_sent_ptr(iface, receiver_idx) + PREFETCHER_PIPE_SLOT_WR_OFFSET_WORD;
    }

    FORCE_INLINE static uint32_t sender_wr_offset(const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx) {
        return *local_wr_offset_ptr(iface, receiver_idx);
    }

    // Units of receiver_idx's ring credited to it and not yet acked.
    FORCE_INLINE static uint32_t used_units(const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx) {
        return *local_sent_ptr(iface, receiver_idx) - load_remote_l1_credit(local_acked_ptr(iface, receiver_idx));
    }

    // Where the next write lands with `pending_entries` entries already written past the cursor at `wr_offset`, and
    // in `pending_units` the units crediting them will take. Writes never cross the ring's end, so when the pending
    // ones reached it, the next write restarts at the base, and their credits include the gap after the end.
    FORCE_INLINE uint32_t offset_after_pending(
        const CrossNodeSenderDFBInterface& iface,
        uint32_t wr_offset,
        uint32_t pending_entries,
        uint32_t& pending_units) const {
        uint32_t offset = wr_offset + pending_entries * iface.fifo_page_size;
        pending_units = pending_entries * units_per_entry(iface);
        if (offset >= usable_offset(iface)) {
            offset -= usable_offset(iface);
            pending_units += (fifo_size() - usable_offset(iface)) / L1_ALIGNMENT;
        }
        return offset;
    }

    // Advance a receiver's cursor by the units just credited to it. Payload and any trailing gap
    // are both in `units` (units_for_write), so a lap is exactly the full allocation, and the
    // contiguity rule caps a single credit at one lap: one conditional subtract is enough.
    FORCE_INLINE void advance_wr_offset(
        const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx, uint32_t wr_offset, uint32_t units) {
        volatile tt_l1_ptr uint32_t* offset_ptr = local_wr_offset_ptr(iface, receiver_idx);
        const uint32_t ring_bytes = fifo_size();
        uint32_t next = wr_offset + units * L1_ALIGNMENT;
        ASSERT(next <= ring_bytes);
        if (next >= ring_bytes) {
            next -= ring_bytes;
        }
        *offset_ptr = next;
    }

    // Producer writes must be contiguous (same rule as local CBs): wr_offset + len must
    // land at or before the limit. Crossing the wrap in one call is illegal.
    FORCE_INLINE static void assert_contiguous_bytes(
        const CrossNodeSenderDFBInterface& iface, uint32_t wr_offset, uint32_t len_bytes) {
        ASSERT(wr_offset + len_bytes <= usable_offset(iface));
    }

    FORCE_INLINE static void assert_contiguous_write(
        const CrossNodeSenderDFBInterface& iface, uint32_t wr_offset, uint32_t num_entries) {
        assert_contiguous_bytes(iface, wr_offset, num_entries * iface.fifo_page_size);
    }

    // Credits include the trailing allocation gap when this payload reaches the
    // page-aligned limit, so one lap of credits is exactly the full allocation and both
    // endpoints come back to the ring base on the same lap.
    FORCE_INLINE uint32_t
    units_for_read(const CrossNodeReceiverDFBInterface& iface, uint32_t offset, uint32_t payload_bytes) {
        uint32_t credited_bytes = payload_bytes;
        const uint32_t usable = iface.fifo_limit_page_aligned - iface.fifo_start_addr;
        if (offset + payload_bytes >= usable) {
            credited_bytes += fifo_size() - usable;
        }
        return credited_bytes / L1_ALIGNMENT;
    }

    FORCE_INLINE uint32_t
    units_for_write(const CrossNodeSenderDFBInterface& iface, uint32_t wr_offset, uint32_t num_entries) {
        const uint32_t payload_bytes = num_entries * iface.fifo_page_size;
        uint32_t credited_bytes = payload_bytes;
        if (wr_offset + payload_bytes >= usable_offset(iface)) {
            credited_bytes += fifo_size() - usable_offset(iface);
        }
        return credited_bytes / L1_ALIGNMENT;
    }

    // The most units_for_write can return for num_entries at any cursor: the payload plus the trailing gap.
    FORCE_INLINE uint32_t max_units_for_write(const CrossNodeSenderDFBInterface& iface, uint32_t num_entries) {
        return (num_entries * iface.fifo_page_size + fifo_size() - usable_offset(iface)) / L1_ALIGNMENT;
    }

    FORCE_INLINE void lower_free_units_floor(uint32_t units) {
        free_units_floor_ = free_units_floor_ > units ? free_units_floor_ - units : 0;
    }

    // Single credit lane: spin until receiver_idx's ring has `units` free, and return the free units seen.
    // Only acked moves while this core waits: it alone writes sent.
    FORCE_INLINE uint32_t
    wait_for_free_units(const CrossNodeSenderDFBInterface& iface, uint32_t receiver_idx, uint32_t units) {
        const uint32_t num_units = fifo_size() / L1_ALIGNMENT;
        const uint32_t sent = *local_sent_ptr(iface, receiver_idx);
        volatile tt_l1_ptr uint32_t* acked_ptr = local_acked_ptr(iface, receiver_idx);
        uint32_t free_units = 0;
        do {
            free_units = num_units - (sent - load_remote_l1_credit(acked_ptr));
        } while (free_units < units);
        return free_units;
    }

#if !defined(COMPILE_FOR_TRISC)
    // Stripe num_entries of credits across lanes (entry_idx % P); advance wr cursor by
    // the contiguous units_for_write total, which is returned. P==1 matches the legacy single-pair path.
    template <uint8_t nm>
    FORCE_INLINE uint32_t increment_sender_credits_for_receiver(
        CrossNodeSenderDFBInterface& iface,
        uint32_t receiver_idx,
        uint32_t num_entries,
        uint32_t wr_offset,
        uint64_t noc_base,
        uint8_t noc,
        bool posted,
        uint8_t cmd_buf) {
        if (num_entries == 0) {
            return 0;
        }
        const uint32_t P = num_credit_lanes();
        const uint32_t total_units = units_for_write(iface, wr_offset, num_entries);
        note_credit_atomic_noc(noc);

        if (P == 1) {
            volatile tt_l1_ptr uint32_t* sent_ptr = local_sent_ptr(iface, receiver_idx, 0);
            const uint64_t remote_sent_noc_addr = noc_base + remote_sent_ptr(iface, receiver_idx, 0);
            *sent_ptr += total_units;
            advance_wr_offset(iface, receiver_idx, wr_offset, total_units);
            noc_fast_atomic_increment<nm>(
                noc,
                cmd_buf,
                remote_sent_noc_addr,
                NOC_UNICAST_WRITE_VC,
                total_units,
                31 /*wrap*/,
                false /*linked*/,
                posted,
                MEM_NOC_ATOMIC_RET_VAL_ADDR);
            return total_units;
        }

        // P > 1: entries stripe across lanes (entry_idx % P). The receiver only ever compares
        // sent - acked per lane, so credits for the same lane in one push are summed and
        // published with a single atomic: push_back(n) costs min(n, P) atomics, not n.
        const uint32_t entry_size = iface.fifo_page_size;
        const uint32_t upe = units_per_entry(iface);
        const uint32_t usable = usable_offset(iface);
        const uint32_t gap_units = (fifo_size() - usable) / L1_ALIGNMENT;
        uint32_t counts[PREFETCHER_PIPE_MAX_CREDIT_LANES] = {};
        ASSERT(P <= PREFETCHER_PIPE_MAX_CREDIT_LANES);
        uint32_t off = wr_offset;
        uint32_t lane = (off / entry_size) % P;
        for (uint32_t e = 0; e < num_entries; ++e) {
            counts[lane] += upe + ((off + entry_size >= usable) ? gap_units : 0);
            off += entry_size;
            if (off >= usable) {
                off = 0;  // ring_entries % P == 0 (lane_capacity_units), so lane wraps to 0 too
            }
            lane = (lane + 1 == P) ? 0 : lane + 1;
        }
        for (lane = 0; lane < P; ++lane) {
            if (counts[lane] == 0) {
                continue;
            }
            *local_sent_ptr(iface, receiver_idx, lane) += counts[lane];
            const uint64_t remote_sent_noc_addr = noc_base + remote_sent_ptr(iface, receiver_idx, lane);
            noc_fast_atomic_increment<nm>(
                noc,
                cmd_buf,
                remote_sent_noc_addr,
                NOC_UNICAST_WRITE_VC,
                counts[lane],
                31 /*wrap*/,
                false /*linked*/,
                posted,
                MEM_NOC_ATOMIC_RET_VAL_ADDR);
        }
        advance_wr_offset(iface, receiver_idx, wr_offset, total_units);
        return total_units;
    }

    // Contiguous unit bump for mid-flight resize pad credits (single credit lane only).
    template <uint8_t nm>
    FORCE_INLINE void increment_sender_credits_units_for_receiver(
        CrossNodeSenderDFBInterface& iface,
        uint32_t receiver_idx,
        uint32_t adjustment,
        uint8_t noc,
        bool posted,
        uint8_t cmd_buf) {
        if (adjustment == 0) {
            return;
        }
        ASSERT(num_credit_lanes() == 1);
        volatile tt_l1_ptr uint32_t* sent_ptr = local_sent_ptr(iface, receiver_idx, 0);
        // The pad holds its bytes of the ring until the receiver steps over them, so it waits for room
        // as reserve_back does. Published into a full ring it would push the outstanding count past the
        // ring, and reserve_back's free-space check would then let the next entry overwrite ones the
        // receiver still holds.
        WAYPOINT("GSPW");
        wait_for_free_units(iface, receiver_idx, adjustment);
        WAYPOINT("GSPD");
        note_credit_atomic_noc(noc);
        const uint64_t remote_sent_noc_addr =
            receiver_noc_base(iface, receiver_idx, noc) + remote_sent_ptr(iface, receiver_idx, 0);

        *sent_ptr += adjustment;
        advance_wr_offset(iface, receiver_idx, sender_wr_offset(iface, receiver_idx), adjustment);
        noc_fast_atomic_increment<nm>(
            noc,
            cmd_buf,
            remote_sent_noc_addr,
            NOC_UNICAST_WRITE_VC,
            adjustment,
            31 /*wrap*/,
            false /*linked*/,
            posted,
            MEM_NOC_ATOMIC_RET_VAL_ADDR);
    }

    // Snap every receiver's stored cursor forward to the new page grid and publish the
    // skipped bytes as pad credits. update_remote_over_noc is not defaulted: with it false
    // only this core's page grid changes and every stored cursor stays on the old grid with
    // no pad credits published, which desynchronizes the receivers. That is for a caller
    // manipulating the local epoch alone, and nothing but the tests should want it.
    template <bool update_remote_over_noc>
    FORCE_INLINE void resize_sender_interface(
        uint32_t page_size,
        uint8_t noc,
        uint8_t nm = detail::default_noc_mode,
        bool posted = true,
        uint8_t cmd_buf = detail::default_cmd_buf) {
        CrossNodeSenderDFBInterface& sender_cb_interface = interface_.sender;
        ASSERT(static_cast<bool>(load_prefetcher_pipe_config_word(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_cb_interface.config_ptr), REMOTE_DFB_CFG_IS_SENDER)));
        ASSERT(page_size % REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE == 0);
        const uint32_t allocation_size = fifo_size();
        ASSERT(page_size != 0 && page_size <= allocation_size);
        uint32_t fifo_start_addr = sender_cb_interface.fifo_start_addr;
        uint32_t cb_size_page_aligned = allocation_size - allocation_size % page_size;
        uint32_t fifo_limit_page_aligned = fifo_start_addr + cb_size_page_aligned;
        if constexpr (update_remote_over_noc) {
            const uint32_t num_recv =
                cross_node_dfb_num_receivers(sender_cb_interface.num_receivers_and_remote_pages_sent_ptr);
            for (uint32_t i = 0; i < num_recv; ++i) {
                const uint32_t current_offset = sender_wr_offset(sender_cb_interface, i);
                uint32_t next_offset = align(current_offset, page_size);
                uint32_t adjustment_bytes = next_offset - current_offset;
                if (next_offset >= cb_size_page_aligned) {
                    next_offset = 0;
                    adjustment_bytes = allocation_size - current_offset;
                }
                const uint32_t adjustment = adjustment_bytes / L1_ALIGNMENT;
                if (nm == DM_DYNAMIC_NOC) {
#ifdef ARCH_QUASAR
                    // Quasar has one NOC; do not instantiate DM_DYNAMIC_NOC templates.
                    ASSERT(false);
#else
                    increment_sender_credits_units_for_receiver<DM_DYNAMIC_NOC>(
                        sender_cb_interface, i, adjustment, noc, posted, cmd_buf);
#endif
                } else {
                    increment_sender_credits_units_for_receiver<DM_DEDICATED_NOC>(
                        sender_cb_interface, i, adjustment, noc, posted, cmd_buf);
                }
            }
        }
        sender_cb_interface.fifo_limit_page_aligned = fifo_limit_page_aligned;
        sender_cb_interface.fifo_page_size = page_size;
        free_units_floor_ = 0;
    }

    // Consume the pad credits that the sender published when it snapped its cursor to the
    // new page grid. Not defaulted for the same reason resize_sender_interface is not: with
    // update_remote_over_noc false the read cursor moves without acking those credits.
    template <bool update_remote_over_noc>
    FORCE_INLINE void resize_receiver_interface(
        uint32_t page_size,
        uint8_t noc,
        uint8_t nm = detail::default_noc_mode,
        bool posted = true,
        uint8_t cmd_buf = detail::default_cmd_buf) {
        CrossNodeReceiverDFBInterface& receiver_cb_interface = interface_.receiver;
        ASSERT(!static_cast<bool>(load_prefetcher_pipe_config_word(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receiver_cb_interface.config_ptr),
            REMOTE_DFB_CFG_IS_SENDER)));
        ASSERT(page_size % REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE == 0);
        const uint32_t allocation_size = fifo_size();
        ASSERT(page_size != 0 && page_size <= allocation_size);
        uint32_t fifo_start_addr = receiver_cb_interface.fifo_start_addr;
        uint32_t fifo_rd_ptr = receiver_cb_interface.fifo_rd_ptr;
        uint32_t cb_size_page_aligned = allocation_size - allocation_size % page_size;
        uint32_t fifo_limit_page_aligned = fifo_start_addr + cb_size_page_aligned;

        const uint32_t current_offset = fifo_rd_ptr - fifo_start_addr;
        uint32_t next_offset = align(current_offset, page_size);
        uint32_t adjustment_bytes = next_offset - current_offset;
        if (next_offset >= cb_size_page_aligned) {
            next_offset = 0;
            adjustment_bytes = allocation_size - current_offset;
        }
        if constexpr (update_remote_over_noc) {
            volatile tt_l1_ptr uint32_t* pages_acked_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receiver_cb_interface.aligned_pages_acked_ptr);
            const uint32_t adjustment = adjustment_bytes / L1_ALIGNMENT;
            if (adjustment != 0) {
                uint32_t pages_acked = 0;
                uint32_t pages_sent = 0;
                uint32_t num_pages_recv = 0;
                volatile tt_l1_ptr uint32_t* pages_sent_ptr =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receiver_cb_interface.aligned_pages_sent_ptr);
                do {
                    // pages_acked is local; pages_sent arrives via NOC from the sender.
                    pages_acked = *pages_acked_ptr;
                    pages_sent = load_remote_l1_credit(pages_sent_ptr);
                    num_pages_recv = pages_sent - pages_acked;
                } while (num_pages_recv < adjustment);

                note_credit_atomic_noc(noc);
#if defined(ARCH_QUASAR) && !defined(NOC_API_V1)
                if (num_credit_lanes() == 1) {
                    // pop_front acks this word with its new total: an atomic add here could land after a later total
                    // and count these units twice.
                    ack_with_total(receiver_cb_interface, adjustment, noc);
                } else
#endif
                    if (nm == DM_DYNAMIC_NOC) {
#ifdef ARCH_QUASAR
                    // Quasar has one NOC; do not instantiate DM_DYNAMIC_NOC templates.
                    ASSERT(false);
#else
                    detail::update_pages_acked<DM_DYNAMIC_NOC>(
                        reinterpret_cast<const RemoteReceiverCBInterface&>(receiver_cb_interface),
                        adjustment,
                        noc,
                        posted,
                        cmd_buf);
#endif
                } else {
                    detail::update_pages_acked<DM_DEDICATED_NOC>(
                        reinterpret_cast<const RemoteReceiverCBInterface&>(receiver_cb_interface),
                        adjustment,
                        noc,
                        posted,
                        cmd_buf);
                }
            }
        }
        receiver_cb_interface.fifo_rd_ptr = fifo_start_addr + next_offset;
        receiver_cb_interface.fifo_limit_page_aligned = fifo_limit_page_aligned;
        receiver_cb_interface.fifo_page_size = page_size;
    }
#endif  // !COMPILE_FOR_TRISC
};

}  // namespace experimental

#if !defined(COMPILE_FOR_TRISC)
template <Noc::AddressType address_type>
FORCE_INLINE uint32_t noc_traits_t<experimental::PrefetcherPipe>::src_addr(
    const experimental::PrefetcherPipe& src, const Noc&, const src_args_type&) {
    static_assert(address_type == Noc::AddressType::LOCAL_L1, "PrefetcherPipe can only be used as a local L1 source");
    ASSERT(!static_cast<bool>(experimental::load_prefetcher_pipe_config_word(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src.interface_.receiver.config_ptr), REMOTE_DFB_CFG_IS_SENDER)));
    return src.interface_.receiver.fifo_rd_ptr;
}

template <Noc::AddressType address_type>
FORCE_INLINE uint64_t noc_traits_t<experimental::PrefetcherPipe>::dst_addr(
    const experimental::PrefetcherPipe& dst, const Noc& noc, const dst_args_type& args) {
    static_assert(address_type == Noc::AddressType::NOC, "PrefetcherPipe can only be used as a NoC destination");
    const CrossNodeSenderDFBInterface& iface = dst.interface_.sender;
    ASSERT(static_cast<bool>(experimental::load_prefetcher_pipe_config_word(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(iface.config_ptr), REMOTE_DFB_CFG_IS_SENDER)));
    ASSERT(args.receiver_idx < cross_node_dfb_num_receivers(iface.num_receivers_and_remote_pages_sent_ptr));
    const uint32_t local_address = iface.fifo_start_addr +
                                   experimental::PrefetcherPipe::sender_wr_offset(iface, args.receiver_idx) +
                                   dst.destination_offset_bytes_;
    return experimental::PrefetcherPipe::receiver_noc_base(iface, args.receiver_idx, noc.get_noc_id()) + local_address;
}
#endif
