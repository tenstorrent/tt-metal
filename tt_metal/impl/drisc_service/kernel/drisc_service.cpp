// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRISC service kernel: copies data between NOC endpoints and within its GDDR bank, for clients on the host or the
// device.

#include <cstddef>
#include <cstdint>

#include "bounce_arena.hpp"
#include "hostdev/drisc_service/abi.hpp"
#include "internal/crt1.h"
#include "kernel_utils.hpp"
#include "l1_layout.hpp"
#include "service_state.hpp"
#include "stream_accept.hpp"
#include "stream_state.hpp"
#include "transaction.hpp"

// After the stream headers: definition order sets the kernel's code layout.
#include "mpfe.hpp"

// Read by the host out of the ELF before boot (abi::BUILD_BLOCK_SECTION).
__attribute__((section(".drisc_service_build"), used)) const abi::KernelBuildBlock build_block = {
    .magic = abi::BUILD_BLOCK_MAGIC,
    .abi_version = abi::ABI_VERSION,
};

// Waits for its window pull, then drops it.
__attribute__((noinline, optimize("Os"))) void drop_carve(CarveCursor& carve) {
    while (!retire_pull(carve));
    carve.state = CARVE_IDLE;
}

// Loads the client's next queue command into its cursor.
void load_command(uint32_t slot) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    carve.cmd =
        read_command(command_block->slots[slot].command_queue[client.accepted & (abi::CLIENT_QUEUE_CAPACITY - 1)]);
    carve.off = 0;
    const abi::CommandKind kind = abi::command_kind(carve.cmd);
    if (kind == abi::CMD_STREAM) {
        if ((paced_mask >> slot & 1) != 0) {
            refuse_stream(streams[slot], slot, abi::STREAM_REFUSED_PACED);
        } else {
            load_stream_desc(streams[slot], slot, static_cast<uint32_t>(carve.cmd.src_addr));
        }
        carve.state = CARVE_STREAM_NEXT;
    } else if (kind != abi::CMD_BATCH) {
        carve.state = CARVE_SINGLE;
    } else {
        carve.batch_list = abi::NocEndpoint{carve.cmd.src_addr, carve.cmd.src_noc_xy_addr};
        carve.batch_count = carve.cmd.size / sizeof(abi::KernelCommand);
        carve.batch_next = 0;
        carve.halves_landed = 0;
        carve.state = CARVE_BATCH_NEXT;
    }
}

// Drops discarded commands; true while the slot runs.
__attribute__((noinline, optimize("Os"))) bool paced_carve_ready(uint32_t slot) {
    const volatile abi::ClientSlot& command_slot = command_block->slots[slot];
    Client& client = clients[slot];
    // Read first: a start seen here comes with the discard written before it.
    const bool running = command_slot.pacing.run > 0;
    const uint32_t doorbell = command_slot.doorbell;
    const uint32_t discard = command_slot.pacing.discard;
    // Compared only once it changes, as a word left alone falls 2^31 behind the counts of a long-lived client.
    if (discard != client.discarded) {
        const bool ahead = static_cast<int32_t>(discard - doorbell) > 0;
        const uint32_t keep_from = ahead ? doorbell : discard;
        if (static_cast<int32_t>(keep_from - client.accepted) > 0) {
            // completed never counts a copy in flight.
            if (client.inflight != 0) {
                return false;
            }
            drop_carve(client.carve);
            client.accepted = keep_from;
            client.completed = keep_from;
            publish_control_page(client);
        }
        if (ahead) {
            // All posted is dropped; carve_ready would load a later doorbell's command.
            return false;
        }
        client.discarded = discard;
    }
    if (running) {
        return true;
    }
    // A stopped slot takes no turns.
    active_mask &= ~(1u << slot);
    return false;
}

// True when an attached but inactive slot needs turns: a stopped one only to drop commands.
FORCE_INLINE bool slot_has_work(uint32_t slot) {
    const volatile abi::ClientSlot& command_slot = command_block->slots[slot];
    const Client& client = clients[slot];
    if ((paced_mask >> slot & 1) != 0 && command_slot.pacing.run <= 0 &&
        command_slot.pacing.discard == client.discarded) {
        return false;
    }
    return client.carve.state != CARVE_IDLE || command_slot.doorbell != client.accepted;
}

// True once the client's cursor holds a command with bytes left to emit. Loads the client's next queue command or
// batch entry into the cursor, and keeps its batch window pulled ahead.
FORCE_INLINE bool carve_ready(uint32_t slot) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    if ((paced_mask >> slot & 1) != 0 && !paced_carve_ready(slot)) {
        return false;
    }
    if (carve.state == CARVE_IDLE) {
        if (command_block->slots[slot].doorbell == client.accepted) {
            return false;
        }
        load_command(slot);
    }
    if (carve.state == CARVE_STREAM_NEXT) {
        return pipe_carve_ready(slot);
    }
    if (carve.state != CARVE_BATCH_NEXT) {
        return true;
    }
    if ((carve.batch_next & (l1::WINDOW_HALF_COMMANDS - 1)) == 0) {
        pump_window(carve, slot);
    }
    if (carve.batch_next >= carve.halves_landed * l1::WINDOW_HALF_COMMANDS) {
        return false;
    }
    carve.cmd =
        read_command(*reinterpret_cast<const volatile abi::KernelCommand*>(window_entry_addr(slot, carve.batch_next)));
    ++carve.batch_next;
    carve.off = 0;
    carve.state = CARVE_BATCH_ENTRY;
    return true;
}

// Round-robin over the active clients: the first from next_slot whose cursor has bytes to emit. Turns average
// CHUNK_SIZE bytes (see turn_bytes), so clients share the seat equally by bytes.
FORCE_INLINE bool pick_client(uint32_t& slot) {
    const uint32_t start = next_slot;
    const uint32_t mask = active_mask;
    uint32_t pending = (mask >> start | mask << (abi::MAX_CLIENTS - start)) & ALL_SLOTS_MASK;
    for (; pending != 0; pending &= pending - 1) {
        slot = (start + __builtin_ctz(pending)) & (abi::MAX_CLIENTS - 1);
        if (carve_ready(slot)) {
            return true;
        }
        if (clients[slot].carve.state == CARVE_IDLE) {
            active_mask &= ~(1u << slot);
        }
    }
    return false;
}

// Fill the freshly claimed transaction and start its read leg. trid == ring index.
FORCE_INLINE void start_transaction(
    Transaction& t,
    uint32_t trid,
    uint32_t slot,
    uint32_t payload_bytes,
    const BounceArena::Allocation& extent,
    DmaInFlight& dma) {
    const CarveCursor& carve = clients[slot].carve;
    const abi::NocEndpoint src = abi::NocEndpoint{carve.cmd.src_addr, carve.cmd.src_noc_xy_addr}.at_offset(carve.off);
    t.dst = abi::NocEndpoint{carve.cmd.dst_addr, carve.cmd.dst_noc_xy_addr}.at_offset(carve.off);
    t.l1_addr = extent.addr;
    t.payload_bytes = payload_bytes;
    t.alloc_bytes = extent.alloc_bytes;
    // Last of the queue command: a single command's last transaction, or the
    // last transaction of a batch list's last command.
    t.last_of_cmd = carve.off + payload_bytes == carve.cmd.size &&
                    (carve.state == CARVE_SINGLE || carve.batch_next == carve.batch_count);
    t.client_slot = static_cast<uint8_t>(slot);
    t.stream_recv = 0xFFu;
    t.stream_blocks = 0u;
    t.stream_fan = 0u;
    t.scatter_idx = 0u;
    t.krow_rows = 0u;
    const bool local = abi::command_kind(carve.cmd) == abi::CMD_LOCAL;
    t.dma_read_pending = local || dma_readable(src, payload_bytes);
    t.noc_read_pending = !t.dma_read_pending;
    t.dma_write = local;
    t.noc0_write_vc_plus_1 = clients[slot].noc0_write_vc_plus_1;
    if (t.dma_read_pending) {
        if (dma.reads < dma_read_queue_depth) {
            experimental::dma_async_read<false>(dma_read_stream, src.local_addr, t.l1_addr, payload_bytes);
        } else {
            experimental::dma_async_read<true>(dma_read_stream, src.local_addr, t.l1_addr, payload_bytes);
        }
        dma.read_started = true;
        ++dma.reads;
    } else {
        noc_async_read_with_trid(t.l1_addr, src, payload_bytes, trid);
    }
}

// Non-stream copy/batch carve loop (out-of-line so main()'s hot loop stays compact and register-lean).
FORCE_INLINE AcceptOutcome accept_copy_turn(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    while (carve_ready(slot)) {
        if (carve.state == CARVE_STREAM_NEXT) {
            return ACCEPT_STALL_PIPE;
        }
        const uint32_t remaining = carve.cmd.size - carve.off;
        const uint32_t limit = shared ? (abi::CHUNK_SIZE - turn) & ~(DRAM_ALIGNMENT - 1) : abi::CHUNK_SIZE;
        if (limit == 0) {
            return ACCEPT_TURN_END;
        }
        const uint32_t payload_bytes = remaining > limit ? limit : remaining;
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(payload_bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }
        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        start_transaction(t, trid, slot, payload_bytes, extent, dma);
        ++client.inflight;
        turn += payload_bytes;
        carve.off += payload_bytes;
        if (carve.off == carve.cmd.size) {
            if (t.last_of_cmd) {
                carve.state = CARVE_IDLE;
            } else {
                carve.state = CARVE_BATCH_NEXT;
            }
        }
        if (t.last_of_cmd) {
            ++client.accepted;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
        if (txn_ring.full()) {
            return ACCEPT_STALL_PIPE;
        }
    }
    // Queue empty (CARVE_IDLE) -> end command/turn so pick_client updates active_mask; batch pull wait -> credit stall.
    return (carve.state == CARVE_IDLE) ? ACCEPT_CMD_DONE : ACCEPT_STALL_CREDIT;
}

// Accept: carve client commands into transactions and start their read legs,
// until the transaction ring or the arena says stop. Never waits on
// completion — a full pipe just means the next tick retries.
// Single-point turn accounting: this function is the sole writer of `turn_bytes` during carving.
FORCE_INLINE uint32_t accept_transactions(TransactionRing& txn_ring, BounceArena& bounce_arena, DmaInFlight& dma) {
    uint32_t done_changed = 0u;
    while (!txn_ring.full()) {
        if (turn_bytes >= abi::CHUNK_SIZE) {
            uint32_t picked;
            if (!pick_client(picked)) {
                return done_changed;
            }
            turn_slot = picked;
            turn_bytes = 0;
            next_slot = (picked + 1) & (abi::MAX_CLIENTS - 1);
        }
        const uint32_t slot = turn_slot;
        Client& client = clients[slot];
        CarveCursor& carve = client.carve;
        const bool shared = (active_mask & ~(1u << slot)) != 0;
        uint32_t turn = turn_bytes;
        AcceptOutcome outcome;
        if (carve.state == CARVE_STREAM_NEXT) {
            StreamState& st = streams[slot];
            if (st.stream_mode == STREAM_MODE_PIPE_KROW && st.pipe.sub_state == PIPE_SUB_RUN &&
                st.desc.total_blocks != 0u) {
                if (dma.reads >= st.dma_read_cap) {
                    outcome = ACCEPT_STALL_PIPE;
                } else {
                    outcome = accept_pipe_krow(slot, shared, turn, txn_ring, bounce_arena, dma);
                }
            } else {
                outcome = accept_pipe_stream(slot, shared, turn, txn_ring, bounce_arena, dma, done_changed);
            }
        } else {
            outcome = accept_copy_turn(slot, shared, turn, txn_ring, bounce_arena, dma);
        }
        if (outcome == ACCEPT_CMD_DONE) {
            turn_bytes = abi::CHUNK_SIZE;
            continue;
        }
        if (outcome == ACCEPT_TURN_END) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            if (shared) {
                continue;
            }
            return done_changed;
        }
        if (outcome == ACCEPT_STALL_CREDIT) {
            turn_bytes = shared ? abi::CHUNK_SIZE : 0u;
            return done_changed;
        }
        turn_bytes = shared ? turn : 0u;
        return done_changed;
    }
    return done_changed;
}

// Retires writing transactions in ring order up to the first whose writes have not acked. Returns a bit per client
// slot whose done_count changed.
FORCE_INLINE uint32_t retire_transactions(TransactionRing& txn_ring, BounceArena& bounce_arena, DmaInFlight& dma) {
    uint32_t done_changed = 0;
    bool posted_read = false;
    uint32_t hw_posted_sent = 0;
    while (txn_ring.has_writing()) {
        const uint32_t trid = txn_ring.oldest_writing_trid();
        const Transaction& t = transactions[trid];
        bool flushed;
        if (t.stream_recv != 0xFFu) {
            if constexpr (noc_index == 0) {
                if (!posted_read) {
                    hw_posted_sent = NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT);
                    posted_read = true;
                }
                flushed = static_cast<int32_t>(hw_posted_sent - t.posted_sent_target) >= 0;
            } else {
                if (__builtin_expect(t.stream_noc == 0u, 1)) {
                    if (!posted_read) {
                        hw_posted_sent = NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT);
                        posted_read = true;
                    }
                    flushed = static_cast<int32_t>(hw_posted_sent - t.posted_sent_target) >= 0;
                } else {
                    const uint32_t hw1 = NOC_STATUS_READ_REG(1, NIU_MST_POSTED_WR_REQ_SENT);
                    flushed = static_cast<int32_t>(hw1 - t.posted_sent_target) >= 0;
                }
            }
        } else {
            flushed = ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                t.noc0_write_vc_plus_1 != 0 ? 0 : noc_index, trid);
        }
        if (!flushed) {
            break;
        }
        // A DMA stream completes in order, so the oldest of its requests is done
        // once fewer than all of them are outstanding.
        if (t.dma_write) {
            if (experimental::dma_get_writes_outstanding(dma_write_stream) >= dma.writes) {
                break;
            }
            --dma.writes;
        }
        bounce_arena.free(t.alloc_bytes);
        Client& client = clients[t.client_slot];
        --client.inflight;
        client.retired_bytes += t.payload_bytes;
        if (t.last_of_cmd) {
            if (t.stream_recv != 0xFFu) {
                const uint32_t s_noc = (noc_index == 0) ? 0u : t.stream_noc;
                // Ensure all non-posted SENT atomics (ordered behind posted writes on the same VC) have acked.
                while (!ncrisc_noc_nonposted_atomics_flushed(s_noc));
            }
            ++client.completed;
            done_changed |= 1u << t.client_slot;
        }
        txn_ring.retire();
    }
    return done_changed;
}

// Writes on NoC0; false while packets remain.
bool issue_noc0_write(uint32_t trid, const Transaction& t, TransactionRing& txn_ring) {
    while (txn_ring.write_issued_bytes() < t.payload_bytes) {
        const uint32_t done = txn_ring.write_issued_bytes();
        const uint32_t n = noc0_try_write_packet_with_trid(
            t.l1_addr + done, t.dst.at_offset(done), t.payload_bytes - done, trid, t.noc0_write_vc_plus_1 - 1);
        if (n == 0) {
            return false;
        }
        txn_ring.add_write_issued_bytes(n);
    }
    txn_ring.mark_write_issued();
    return true;
}

// Publishes the done_count of each client in done_changed (what a done_count guarantees: abi::ControlPage), then issues
// writes for reading transactions in ring order up to the first whose read has not landed. A detaching client's NoC
// writes are dropped: its host memory may already be unpinned.
FORCE_INLINE void issue_writes(
    TransactionRing& txn_ring, const BounceArena& bounce_arena, DmaInFlight& dma, uint32_t done_changed) {
    // Before the data writes: after them, a publish would wait for their packets to leave write_cmd_buf.
    for (uint32_t s = 0; done_changed != 0; s++, done_changed >>= 1) {
        const Client& client = clients[s];
        if ((done_changed & 1) == 0 || client.state != SLOT_ATTACHED) {
            continue;
        }
        publish_control_page(client);
    }
    uint32_t hw_dma_reads = ~0u;
    bool krow_issued = false;
    while (txn_ring.has_reading()) {
        const uint32_t trid = txn_ring.oldest_reading_trid();
        Transaction& t = transactions[trid];
        // A second KRowMajor chunk waits for the next tick: issuing it in this
        // pass costs KRowMajor more control time per chunk than it saves.
        if (krow_issued && t.krow_rows != 0u) {
            break;
        }
        if (t.dma_read_pending) {
            if (hw_dma_reads == ~0u) {
                if (dma.read_started) {
                    (void)READ_TX_STREAM_REG(dma_read_stream, TX_REG_STREAM_TRANSFER_ATTRIBUTES_REG_OFFSET);
                    dma.read_started = false;
                }
                DmaTxqStatus_u st;
                st.val = READ_TX_STREAM_REG(dma_read_stream, TX_REG_STREAM_STATUS_REG_OFFSET);
                hw_dma_reads = st.f.num_reads_outstanding;
            }
            if (hw_dma_reads >= dma.reads) {
                break;
            }
            --dma.reads;
            t.dma_read_pending = false;
        }
        // Once its first write packet is out, the TRID counts the write, not the
        // read.
        if (t.noc_read_pending) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                break;
            }
            t.noc_read_pending = false;
        }
        if (t.dma_write) {
            experimental::dma_async_write<false>(dma_write_stream, t.l1_addr, t.dst.local_addr, t.payload_bytes);
            ++dma.writes;
            txn_ring.mark_write_issued();
            continue;
        }
        if (txn_ring.write_issued_bytes() == 0 && t.scatter_idx == 0 &&
            clients[t.client_slot].state == SLOT_DETACHING) {
            t.stream_recv = 0xFFu;
            t.stream_fan = 0u;
            t.krow_rows = 0u;
            txn_ring.mark_write_issued();
            continue;
        }
        if (t.stream_recv != 0xFFu) {
            if (t.stream_fan > 1u) {
                const bool wait_depart = !bounce_arena.can_fit(t.payload_bytes);
                if (!issue_krow_scatter_write(trid, t, txn_ring, wait_depart)) {
                    break;
                }
                // Keep going rather than end the pass, so other clients' ready
                // writes don't wait a tick behind KRowMajor (a lone KRowMajor
                // client is faster if the pass ends here).
                krow_issued = true;
                continue;
            }
            if constexpr (noc_index != 0) {
                if (__builtin_expect(t.stream_noc != 0u, 0)) {
                    if (!issue_stream_write_noc1(t, txn_ring)) {
                        break;
                    }
                    continue;
                }
            }
            if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
                const uint32_t n = noc_try_posted_write_packet(t.l1_addr, t.dst, t.payload_bytes, 0);
                if (n == 0) {
                    break;
                }
                t.posted_sent_target = noc_posted_writes_num_issued[0];
                if (t.stream_blocks != 0u) {
                    noc_inc_sent_credit(
                        static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.stream_blocks, 0);
                }
                txn_ring.mark_write_issued();
                continue;
            }
            const uint32_t total_len = t.payload_bytes;
            uint32_t done = txn_ring.write_issued_bytes();
            while (done < total_len) {
                const uint32_t n =
                    noc_try_posted_write_packet(t.l1_addr + done, t.dst.at_offset(done), total_len - done, 0);
                if (n == 0) {
                    break;
                }
                done += n;
            }
            if (done < total_len) {
                txn_ring.add_write_issued_bytes(done - txn_ring.write_issued_bytes());
                break;
            }
            t.posted_sent_target = noc_posted_writes_num_issued[0];
            if (t.stream_blocks != 0u) {
                noc_inc_sent_credit(
                    static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.stream_blocks, 0);
            }
            txn_ring.mark_write_issued();
            continue;
        }
        if constexpr (noc_index != 0) {
            if (t.noc0_write_vc_plus_1 != 0) {
                if (!issue_noc0_write(trid, t, txn_ring)) {
                    break;
                }
                continue;
            }
        }
        if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
            const uint32_t n = noc_try_write_packet_with_trid(t.l1_addr, t.dst, t.payload_bytes, trid);
            if (n == 0) {
                break;
            }
            txn_ring.mark_write_issued();
            continue;
        }
        while (txn_ring.write_issued_bytes() < t.payload_bytes) {
            const uint32_t done = txn_ring.write_issued_bytes();
            const uint32_t n =
                noc_try_write_packet_with_trid(t.l1_addr + done, t.dst.at_offset(done), t.payload_bytes - done, trid);
            if (n == 0) {
                break;
            }
            txn_ring.add_write_issued_bytes(n);
        }
        if (txn_ring.write_issued_bytes() < t.payload_bytes) {
            break;
        }
        txn_ring.mark_write_issued();
    }
}

// Acks a stopped slot's holds once none of its copies or window pulls is in flight. A stopped slot starts neither, so
// after the ack the kernel sends nothing for it but control pages. Reads run before holds: DevicePacing's order.
__attribute__((noinline, optimize("Os"))) void ack_holds() {
    for (uint32_t paced = paced_mask; paced != 0; paced &= paced - 1) {
        const uint32_t s = __builtin_ctz(paced);
        const volatile abi::DevicePacing& pacing = command_block->slots[s].pacing;
        Client& client = clients[s];
        if (client.inflight != 0 || pacing.run > 0 || !retire_pull(client.carve)) {
            continue;
        }
        const uint32_t holds = pacing.holds;
        if (holds != client.holds_acked) {
            client.holds_acked = holds;
            publish_control_page(client);
        }
    }
}

// Attach slot s if its request is an ATTACH the kernel has not answered yet, from a client that has not left.
// The host zeroed the doorbell and filled the control page, mpfe_weights and pacing before the request.
__attribute__((noinline, optimize("Os"))) bool try_attach(uint32_t s) {
    volatile abi::ClientSlot& slot = command_block->slots[s];
    const uint32_t request = slot.request;
    const uint32_t gen = abi::slot_word_gen(request);
    if (abi::slot_word_type(request) != abi::SLOT_ATTACH || gen == abi::slot_word_gen(slot.ack) ||
        slot.exit_mailbox == abi::slot_word(abi::SLOT_DETACH, gen)) {
        return false;
    }
    Client& client = clients[s];
    client.gen = gen;
    client.accepted = 0;
    client.completed = 0;
    client.holds_acked = 0;
    client.retired_bytes = 0;
    client.discarded = 0;
    client.control_page.local_addr = slot.control_page.local_addr;
    client.control_page.noc_xy_addr = slot.control_page.noc_xy_addr;
    const uint32_t packed_weights = slot.mpfe_weights;
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        const uint32_t w = abi::unpack_mpfe_weight(packed_weights, idx);
        client.mpfe_weight[idx] = (w <= abi::MPFE_MAX_WEIGHT) ? static_cast<uint8_t>(w) : 0u;
    }
    client.attach_seq = ++attaches;
    client.state = SLOT_ATTACHED;
    attached_mask |= 1u << s;
    active_mask |= 1u << s;
    if (slot.pacing.enabled != 0) {
        paced_mask |= 1u << s;
    }
    client.noc0_write_vc_plus_1 = slot.pacing.noc0_write_vc_plus_1;
    // Apply before acking ATTACH so the client's first command runs under the requested weight.
    recompute_mpfe_weights();
    // A device's page may still hold its previous client's counts, so ours land before the ack.
    publish_control_page(client);
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
    slot.ack = request;
    return true;
}

// One pass over the client slots: attach, notice exits, free drained slots.
// False once no client is left and none is attaching: the kernel stops.
__attribute__((noinline, optimize("Os"))) bool scan_slots() {
    command_block->header.heartbeat = command_block->header.heartbeat + 1;
    command_block->header.free_pull_trid_count = __builtin_popcount(free_pull_trids);
    const uint64_t now = get_timestamp();
    const bool publish_heartbeat = now - heartbeat_published_at >= abi::CONTROL_PAGE_HEARTBEAT_TICKS;
    if (publish_heartbeat) {
        heartbeat_published_at = now;
    }
    bool any_client = false;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
        Client& client = clients[s];
        volatile abi::ClientSlot& slot = command_block->slots[s];
        if (client.state == SLOT_ATTACHED && slot.exit_mailbox == abi::slot_word(abi::SLOT_DETACH, client.gen)) {
            client.state = SLOT_DETACHING;
            attached_mask &= ~(1u << s);
            active_mask &= ~(1u << s);
            paced_mask &= ~(1u << s);
            if (s == turn_slot) {
                turn_bytes = abi::CHUNK_SIZE;
            }
            drop_carve(client.carve);
        }
        if (client.state == SLOT_DETACHING && client.inflight == 0) {
            // FREED lets the host unpin the client's pages, so a control-page publish still in flight lands first.
            while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
            while (!ncrisc_noc_nonposted_atomics_flushed(noc_index));
            if constexpr (noc_index != 0) {
                if (niu0_stream_enabled) {
                    while (!ncrisc_noc_nonposted_atomics_flushed(0));
                }
            }
            client.state = SLOT_IDLE;
            for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
                client.mpfe_weight[idx] = 0;
            }
            recompute_mpfe_weights();
            slot.ack = abi::slot_word(abi::SLOT_FREED, client.gen);
        }
        if (client.state == SLOT_IDLE) {
            try_attach(s);
        }
        if (publish_heartbeat && client.state == SLOT_ATTACHED) {
            publish_control_page(client);
        }
        any_client |= client.state != SLOT_IDLE;
    }
    if (any_client) {
        return true;
    }
    // A client may be attaching right now: it saw RUNNING and wrote its
    // request after the pass above. Announce STOPPING and look once more, so it
    // is served without a relaunch. Correctness does not rest on this look: a
    // client launches only on STOPPED, and on STOPPING waits for ack or STOPPED.
    command_block->header.state = abi::SERVICE_STOPPING;
    for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
        any_client |= try_attach(s);
    }
    if (any_client) {
        command_block->header.state = abi::SERVICE_RUNNING;
    }
    return any_client;
}

__attribute__((noinline, optimize("Os"))) void service_boot() {
    do_crt1(reinterpret_cast<uint32_t tt_l1_ptr*>(MEM_DRISC_INIT_LOCAL_L1_BASE_SCRATCH));
    const uint8_t noc2axi_mask = command_block->header.noc2axi_niu_mask;
    niu0_stream_enabled = (noc2axi_mask & 1u) == 0u;
    noc_boot(noc2axi_mask);
    scratch_watermark = noc_nonposted_writes_checkpoint(noc_index);
    dma_boot();
    bank_size = command_block->header.bank_size;
    for (uint32_t i = 0; i < abi::BANK_ENDPOINTS; i++) {
        bank_noc_xy_addr[i] = command_block->header.bank_noc_xy_addr[i];
    }
    mpfe_boot_reset();
    command_block->header.build.magic = build_block.magic;
    command_block->header.build.abi_version = build_block.abi_version;
    command_block->header.state = abi::SERVICE_RUNNING;
}

__attribute__((noinline, optimize("Os"))) void service_shutdown() {
    // No client is left, so every transaction retired and every carve is idle.
    // Safety net: restore any managed MPFE port still non-zero before SERVICE_STOPPED.
    for (uint32_t idx = 0; idx < abi::MPFE_NUM_PORTS; ++idx) {
        if (mpfe_cur_weight[idx] != GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT) {
            mpfe_apply_weight(idx, GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_DEFAULT);
        }
    }
    // The last done_count publish must land before STOPPED tells the host it may reset the core.
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, PUBLISH_TRID));
    command_block->header.state = abi::SERVICE_STOPPED;
}

// Ticks between doorbell checks of the attached but idle slots while another slot is active.
constexpr uint32_t idle_doorbell_poll_ticks = 16;
static_assert(is_power_of_2(idle_doorbell_poll_ticks));

int main() {
    service_boot();

    TransactionRing txn_ring;
    BounceArena bounce_arena(l1::BOUNCE_BUFFER_START, l1::BOUNCE_BUFFER_SIZE);
    DmaInFlight dma;

    // main loop: retire -> accept -> issue writes, one non-blocking pass per tick. Ticks
    // never wait on NOC completion, so slot scans keep running through
    // sustained load. The first tick scans, attaching the launching client.
    for (uint32_t spins = 0;; ++spins) {
        if ((spins & (abi::SLOT_SCAN_TICK_INTERVAL - 1)) == 0 && !scan_slots()) {
            break;
        }
        if (active_mask == 0 || (spins & (idle_doorbell_poll_ticks - 1)) == 0) {
            uint32_t idle = attached_mask & ~active_mask;
            for (; idle != 0; idle &= idle - 1) {
                const uint32_t s = __builtin_ctz(idle);
                if (slot_has_work(s)) {
                    active_mask |= 1u << s;
                }
            }
            ack_holds();
        }
        uint32_t done_changed = retire_transactions(txn_ring, bounce_arena, dma);
        done_changed |= accept_transactions(txn_ring, bounce_arena, dma);
        issue_writes(txn_ring, bounce_arena, dma, done_changed);
    }

    service_shutdown();
    return 0;
}
