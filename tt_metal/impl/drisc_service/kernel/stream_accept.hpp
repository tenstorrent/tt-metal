// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// CMD_STREAM: carving a stream into transactions and issuing its writes and credits. Part of drisc_service.cpp's
// translation unit.

#include <cstddef>
#include <cstdint>

#include "bounce_arena.hpp"
#include "hostdev/drisc_service/abi.hpp"
#include "hostdev/remote_dfb_config_layout.h"
#include "kernel_utils.hpp"
#include "l1_layout.hpp"
#include "service_state.hpp"
#include "stream_state.hpp"
#include "transaction.hpp"

__attribute__((noinline, optimize("Os"))) void finish_pipe_stream(StreamState& st, Client& client, uint32_t next_wr) {
    volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.config_page_addr);
    cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = st.ring_base + next_wr;
    client.carve.state = CARVE_IDLE;
    ++client.accepted;
}

// Issues a KRowMajor transaction's packets, one per row and receiver, then its credits. Returns false, having issued
// nothing, if the command buffer is busy; once started it issues them all, waiting only for the NIU to take each one.
// wait_posted_depart is for when the bounce buffer has no room for the next chunk: waiting here until this one has left
// L1 lets the next tick free it and start the next read, instead of finding it a few cycles short of done.
FORCE_INLINE bool issue_krow_scatter_write(
    uint32_t trid, Transaction& t, TransactionRing& txn_ring, bool wait_posted_depart) {
    const uint32_t s_noc = (noc_index == 0) ? 0u : t.stream_noc;
    if (!noc_cmd_buf_ready(s_noc, write_reg_cmd_buf)) {
        return false;
    }
    const uint32_t rbytes = t.scatter_blk_bytes;
    const uint32_t count = t.stream_fan;
    const uint32_t cur_rows = t.krow_rows;
    const uint32_t row_stride = (cur_rows > 1u) ? (count * rbytes) : 0u;
    uint32_t src_k = t.l1_addr;
    const uint32_t dst_base = static_cast<uint32_t>(t.dst.local_addr);
    const uint16_t* const xys = krow_scatter_xy[trid] + t.stream_recv;
    // Each packet writes only the registers that change; rewriting them all slows KRowMajor.
    NOC_CMD_BUF_WRITE_REG(s_noc, write_reg_cmd_buf, NOC_AT_LEN_BE, rbytes);
    for (uint32_t k = 0u; k < count; ++k) {
        uint32_t src = src_k;
        uint32_t dst = dst_base;
        for (uint32_t j = 0u; j < cur_rows; ++j) {
            if (j == 0u) {
                noc_posted_write_packet<CQ_NOC_WAIT, CQ_NOC_SNDl>(src, xys[k], dst, rbytes, s_noc);
            } else {
                noc_posted_write_packet<CQ_NOC_WAIT, CQ_NOC_SnDl>(src, xys[k], dst, rbytes, s_noc);
            }
            src += row_stride;
            dst += rbytes;
        }
        src_k += rbytes;
    }
    const uint32_t posted_issued = noc_posted_writes_num_issued[s_noc];
    t.posted_sent_target = posted_issued;
    if (t.sent_credits != 0u) {
        uint32_t sent_addr = t.stream_sent_l1_addr;
        for (uint32_t m = 0u; m < count; ++m) {
            noc_inc_sent_credit(xys[m], sent_addr, t.sent_credits, s_noc);
            sent_addr += credit_slot_bytes;
        }
    }
    if (wait_posted_depart) {
        if constexpr (noc_index == 0) {
            while (static_cast<int32_t>(NOC_STATUS_READ_REG(0, NIU_MST_POSTED_WR_REQ_SENT) - posted_issued) < 0);
        } else {
            while (static_cast<int32_t>(NOC_STATUS_READ_REG(s_noc, NIU_MST_POSTED_WR_REQ_SENT) - posted_issued) < 0);
        }
    }
    txn_ring.mark_write_issued();
    return true;
}

__attribute__((noinline, optimize("Os"))) static void finish_pipe_krow(StreamState& st, Client& client, uint32_t wr) {
    const uint32_t nrecv = st.num_receivers;
    const uint32_t sent_delta = st.pipe.krow.reserved_units;
    for (uint32_t r = 0u; r < nrecv; ++r) {
        st.pipe.sent_units[r] += sent_delta;
        st.pipe.wr_off[r] = wr;
        volatile uint32_t* sslot =
            reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
        sslot[0] = st.pipe.sent_units[r];
        sslot[1] = wr;
    }
    st.pipe.krow.reserved_units = 0u;
    finish_pipe_stream(st, client, wr);
}

// Transaction's byte fields, from client_slot to krow_rows, as words.
constexpr uint32_t flags_offset = offsetof(Transaction, client_slot);
constexpr uint32_t flag_word(uint32_t field_offset) { return (field_offset - flags_offset) / sizeof(uint32_t); }
constexpr uint32_t flag_shift(uint32_t field_offset) { return 8u * (field_offset % sizeof(uint32_t)); }
constexpr uint32_t flag_words = flag_word(offsetof(Transaction, krow_rows)) + 1;
static_assert(flags_offset % sizeof(uint32_t) == 0);
static_assert(
    flag_shift(offsetof(Transaction, client_slot)) == 0 && flag_shift(offsetof(Transaction, last_of_cmd)) == 0);
static_assert(
    flag_word(offsetof(Transaction, stream_recv)) == flag_word(offsetof(Transaction, client_slot)) &&
    flag_word(offsetof(Transaction, stream_fan)) == flag_word(offsetof(Transaction, client_slot)) &&
    flag_word(offsetof(Transaction, stream_noc)) == flag_word(offsetof(Transaction, client_slot)));
static_assert(flag_word(offsetof(Transaction, dma_read_pending)) == flag_word(offsetof(Transaction, last_of_cmd)));

// Carves a KRowMajor stream whose receivers all advance together (StreamState::krow_scatter). Each transaction covers
// whole rows for every receiver, or part of one row for a run of receivers.
FORCE_INLINE AcceptOutcome accept_pipe_krow(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma) {
    Client& client = clients[slot];
    StreamState& st = streams[slot];

    while (!txn_ring.full()) {
        const uint32_t cur_blk = st.pipe.krow.block;
        if (__builtin_expect(cur_blk >= st.total_blocks, 0)) {
            return ACCEPT_CMD_DONE;
        }
        const uint32_t cur_row = st.pipe.krow.row;
        const uint32_t cur_recv = st.pipe.krow.recv;
        const bool at_blk_start = (cur_row | cur_recv) == 0u;
        if (at_blk_start) {
            const uint32_t want_plan = shared ? 1u : 0u;
            if (__builtin_expect(want_plan != st.pipe.krow.active_plan, 0)) {
                krow_switch_plan(st, want_plan);
            }
        }
        if (dma.reads >= st.dma_read_cap) {
            return ACCEPT_STALL_PIPE;
        }

        const uint32_t rpc_rows = st.pipe.krow.plan.rows;
        const uint32_t rpc_recv = st.pipe.krow.plan.recv;
        const uint32_t rows_per_block = st.pipe.krow.rows_per_block;
        const uint32_t nrecv = st.num_receivers;
        const uint32_t rem_rows = rows_per_block - cur_row;
        const uint32_t cur_rows = (rem_rows < rpc_rows) ? rem_rows : rpc_rows;
        const uint32_t rem_recv = nrecv - cur_recv;
        const uint32_t count = (rem_recv < rpc_recv) ? rem_recv : rpc_recv;
        const uint32_t rbytes = st.row_bytes;
        const uint32_t bytes = __builtin_expect(cur_rows == rpc_rows && count == rpc_recv, 1)
                                   ? st.pipe.krow.plan.chunk_bytes
                                   : ((cur_rows == 1u) ? (count * rbytes) : (cur_rows * st.dram_row_stride));

        if (shared && turn > 0u && bytes > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        const uint32_t wr = st.pipe.wr_off[0];
        const uint32_t blk = st.block_bytes;
        const uint32_t usable = st.pipe.usable_bytes;
        const uint32_t need_u = st.pipe.blk_units + ((wr + blk == usable) ? st.pipe.gap_units : 0u);
        if (at_blk_start && __builtin_expect(st.pipe.krow.free_units < need_u, 0)) {
            if (!krow_refresh_space(st, need_u)) {
                return ACCEPT_STALL_CREDIT;
            }
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }
        if (at_blk_start) {
            st.pipe.krow.free_units -= need_u;
            st.pipe.krow.reserved_units += need_u;
        }

        const uint32_t cur_boff = st.pipe.krow.boff;
        const uint32_t chunk_src = st.pipe.krow.dram_pos;
        st.pipe.krow.dram_pos = chunk_src + bytes;

        const bool rows_end = (cur_row + cur_rows == rows_per_block);
        uint32_t next_recv = cur_recv + count;
        uint32_t next_blk = cur_blk;
        uint32_t next_wr = wr;
        if (next_recv == nrecv) {
            next_recv = 0u;
            const uint32_t next_row = cur_row + cur_rows;
            if (next_row == rows_per_block) {
                st.pipe.krow.row = 0u;
                st.pipe.krow.boff = 0u;
                next_blk = cur_blk + 1u;
                st.pipe.krow.block = static_cast<uint16_t>(next_blk);
                next_wr = wr + blk;
                if (next_wr >= usable) {
                    next_wr = 0u;
                }
                st.pipe.wr_off[0] = next_wr;
            } else {
                st.pipe.krow.row = static_cast<uint16_t>(next_row);
                st.pipe.krow.boff =
                    cur_boff + ((cur_rows == rpc_rows) ? st.pipe.krow.plan.boff_step : (cur_rows * rbytes));
            }
        }
        st.pipe.krow.recv = static_cast<uint16_t>(next_recv);

        const bool last = (next_blk == st.total_blocks);
        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        t.dst.local_addr = st.ring_base + wr + cur_boff;
        t.l1_addr = extent.addr;
        t.payload_bytes = bytes;
        t.alloc_bytes = extent.alloc_bytes;
        t.sent_credits = rows_end ? need_u : 0u;
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_recv << credit_slot_shift);
        t.scatter_blk_bytes = rbytes;
        // The byte fields from client_slot on, written as whole words; the ones not named here are 0.
        uint32_t flags[flag_words];
        flags[flag_word(offsetof(Transaction, client_slot))] =
            slot | (cur_recv << flag_shift(offsetof(Transaction, stream_recv))) |
            (count << flag_shift(offsetof(Transaction, stream_fan))) |
            (((noc_index != 0) ? st.stream_noc : 0u) << flag_shift(offsetof(Transaction, stream_noc)));
        flags[flag_word(offsetof(Transaction, last_of_cmd))] =
            static_cast<uint32_t>(last) | (1u << flag_shift(offsetof(Transaction, dma_read_pending)));
        if (count > 1u) {
            flags[flag_word(offsetof(Transaction, krow_rows))] = cur_rows
                                                                 << flag_shift(offsetof(Transaction, krow_rows));
            static_assert(sizeof(krow_scatter_xy[trid]) == sizeof(st.recv_noc_xy));
            __builtin_memcpy(krow_scatter_xy[trid], st.recv_noc_xy, sizeof(st.recv_noc_xy));
        } else {
            t.dst.noc_xy_addr = st.recv_noc_xy[cur_recv];
            flags[flag_word(offsetof(Transaction, krow_rows))] = 0u;
        }
        __builtin_memcpy(reinterpret_cast<uint8_t*>(&t) + flags_offset, flags, sizeof(flags));

        experimental::dma_async_read<false>(dma_read_stream, chunk_src, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
        ++client.inflight;

        turn += bytes;
        if (__builtin_expect(last, 0)) {
            finish_pipe_krow(st, client, next_wr);
            return ACCEPT_CMD_DONE;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
        if (dma.reads >= st.dma_read_cap) {
            return ACCEPT_STALL_PIPE;
        }
    }
    return ACCEPT_STALL_PIPE;
}

// Completes a stream that sent no blocks, which has no transaction to retire.
FORCE_INLINE AcceptOutcome finish_control(uint32_t slot, uint32_t& done_changed) {
    Client& client = clients[slot];
    client.carve.state = CARVE_IDLE;
    ++client.accepted;
    ++client.completed;
    done_changed |= 1u << slot;
    return ACCEPT_CMD_DONE;
}

// Handles what sends no blocks: REFUSED, WAIT_SIG, DRAIN, RESIZE, and a stream of no blocks. Sets continue_run when the
// stream may go on to send blocks. Out of line, so its registers don't spill accept_pipe_stream's hot path.
__attribute__((noinline, optimize("Os"))) AcceptOutcome
accept_pipe_control(uint32_t slot, uint32_t& done_changed, bool& continue_run) {
    const Client& client = clients[slot];
    StreamState& st = streams[slot];
    continue_run = false;

    if (st.pipe.sub_state == PIPE_SUB_REFUSED) {
        return ACCEPT_STALL_CREDIT;
    }

    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.signal_addr);
        if (static_cast<int32_t>(cur - st.wait_value) < 0) {
            return ACCEPT_STALL_CREDIT;
        }
        if (st.signal_forward_noc_xy != 0u) {
            const uint32_t s_noc = (noc_index == 0) ? 0u : st.stream_noc;
            const abi::NocEndpoint fdst{st.signal_addr, static_cast<uint16_t>(st.signal_forward_noc_xy)};
            if (noc_try_posted_write_packet(st.signal_addr, fdst, sizeof(uint32_t), s_noc) == 0u) {
                return ACCEPT_STALL_PIPE;
            }
        }
        return finish_control(slot, done_changed);
    }

    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        if (!all_credits_acked(st)) {
            return ACCEPT_STALL_CREDIT;
        }
        return finish_control(slot, done_changed);
    }

    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        const uint32_t blk = st.block_bytes;
        const uint32_t ring_base = st.ring_base;
        const uint32_t ring_bytes = st.ring_bytes;
        const uint32_t ring_u = st.pipe.ring_units;
        const uint32_t usable = st.pipe.usable_bytes;
        for (uint32_t r = st.pipe.next_r; r < st.num_receivers; ++r) {
            const uint32_t cur = st.pipe.wr_off[r];
            const uint32_t rem = cur % blk;
            uint32_t next = (rem != 0u) ? (cur + blk - rem) : cur;
            uint32_t adj_bytes = next - cur;
            if (next >= usable) {
                next = 0u;
                adj_bytes = ring_bytes - cur;
            }
            const uint32_t adj_units = adj_bytes / credit_unit_bytes;
            if (adj_units != 0u) {
                if (free_ring_units(ring_u, st.pipe.sent_units[r], read_credits(st.ack_base, r)) < adj_units) {
                    st.pipe.next_r = static_cast<uint8_t>(r);
                    return ACCEPT_STALL_CREDIT;
                }
                st.pipe.sent_units[r] += adj_units;
                st.pipe.wr_off[r] = next;
                volatile uint32_t* sslot =
                    reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
                sslot[0] = st.pipe.sent_units[r];
                sslot[1] = next;
                noc_inc_sent_credit(
                    st.recv_noc_xy[r],
                    st.pipe.remote_sent_base + (r << credit_slot_shift),
                    adj_units,
                    (noc_index == 0) ? 0u : st.stream_noc);
            }
        }
        volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.config_page_addr);
        cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE] = blk;
        cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = ring_base + st.pipe.wr_off[0];
        st.pipe.next_r = 0u;
        st.pipe.sub_state = PIPE_SUB_RUN;
    }
    if (st.total_blocks == 0u) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        while (!ncrisc_noc_nonposted_atomics_flushed((noc_index == 0) ? 0u : st.stream_noc));
        return finish_control(slot, done_changed);
    }
    continue_run = true;
    return ACCEPT_STALL_PIPE;
}

// Carves a stream one receiver at a time: every RecvContig stream, and the KRowMajor ones accept_pipe_krow can't take.
// Small blocks are coalesced into one transaction, and large ones split across several. Out of line, so its registers
// don't spill main()'s hot path.
__attribute__((noinline)) AcceptOutcome accept_pipe_stream(
    uint32_t slot,
    bool shared,
    uint32_t& turn,
    TransactionRing& txn_ring,
    BounceArena& bounce_arena,
    DmaInFlight& dma,
    uint32_t& done_changed) {
    Client& client = clients[slot];
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.num_receivers;
    const uint32_t ack_base = st.ack_base;

    if (__builtin_expect(st.pipe.sub_state != PIPE_SUB_RUN || st.total_blocks == 0u, 0)) {
        bool continue_run = false;
        const AcceptOutcome ctrl = accept_pipe_control(slot, done_changed, continue_run);
        if (!continue_run) {
            return ctrl;
        }
        if (st.krow_scatter) {
            return ACCEPT_STALL_PIPE;
        }
    }

    const uint32_t blk = st.block_bytes;
    const uint32_t ring_base = st.ring_base;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t usable = st.pipe.usable_bytes;
    const uint32_t total = st.total_blocks;

    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t max_coal = st.max_coalesce;
    const bool is_krow = st.kind == abi::STREAM_KROW;
    const bool sub_block = is_krow || (blk > (l1::BOUNCE_BUFFER_SIZE / 3u));
    const uint32_t dma_cap = st.dma_read_cap;
    uint32_t r = st.pipe.next_r;

    while (!txn_ring.full()) {
        if (dma.reads >= dma_cap) {
            return ACCEPT_STALL_PIPE;
        }

        bool found = false;
        uint32_t run = 1u;
        uint32_t bytes = 0u;
        uint32_t credit_u = 0u;
        uint32_t boff = 0u;
        uint32_t wr = 0u;
        bool block_done = false;
        bool krow_row_end = false;

        for (uint32_t tries = 0; tries < nrecv; ++tries) {
            const uint32_t bdone = st.pipe.blocks_done[r];
            if (bdone < total) {
                wr = st.pipe.wr_off[r];
                if (!sub_block) {
                    const uint32_t avail_u = free_ring_units(ring_u, st.pipe.sent_units[r], read_credits(ack_base, r));
                    if (avail_u >= blk_u) {
                        uint32_t cand = max_coal;
                        const uint32_t rem = total - bdone;
                        if (rem < cand) {
                            cand = rem;
                        }
                        const uint32_t drem = total - st.pipe.cur_blk[r];
                        if (drem < cand) {
                            cand = drem;
                        }
                        uint32_t cbytes = cand * blk;
                        while (cand > 0u) {
                            if (wr + cbytes <= usable) {
                                const uint32_t nu =
                                    (cbytes / credit_unit_bytes) + ((wr + cbytes == usable) ? gap_u : 0u);
                                if (nu <= avail_u) {
                                    run = cand;
                                    bytes = cbytes;
                                    credit_u = nu;
                                    block_done = true;
                                    found = true;
                                    break;
                                }
                            }
                            --cand;
                            cbytes -= blk;
                        }
                        if (found) {
                            break;
                        }
                    }
                } else {
                    boff = static_cast<uint32_t>(st.pipe.blk_off_16[r]) << 4;
                    bool ok = true;
                    if (boff == 0u) {
                        const uint32_t avail_u =
                            free_ring_units(ring_u, st.pipe.sent_units[r], read_credits(ack_base, r));
                        const uint32_t nu = blk_u + ((wr + blk == usable) ? gap_u : 0u);
                        ok = (avail_u >= nu);
                    }
                    if (ok) {
                        if (is_krow) {
                            const uint32_t rbytes = st.row_bytes;
                            if (rbytes <= abi::CHUNK_SIZE) {
                                bytes = rbytes;
                                krow_row_end = true;
                            } else {
                                const uint32_t in_row = boff % rbytes;
                                const uint32_t rem_row = rbytes - in_row;
                                bytes = (rem_row > abi::CHUNK_SIZE) ? abi::CHUNK_SIZE : rem_row;
                                krow_row_end = (in_row + bytes == rbytes);
                            }
                        } else {
                            const uint32_t rem_blk = blk - boff;
                            bytes = (rem_blk > abi::CHUNK_SIZE) ? abi::CHUNK_SIZE : rem_blk;
                        }
                        block_done = (boff + bytes == blk);
                        credit_u = block_done ? (blk_u + ((wr + blk == usable) ? gap_u : 0u)) : 0u;
                        run = 1u;
                        found = true;
                        break;
                    }
                }
            }
            r = (r + 1u == nrecv) ? 0u : (r + 1u);
        }

        if (!found) {
            return ACCEPT_STALL_CREDIT;
        }
        if (shared && turn > 0u && bytes > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }

        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        const uint64_t src_addr = st.pipe.dram_pos[r];
        const uint32_t dst_addr = ring_base + wr + boff;
        const uint16_t recv_xy = st.recv_noc_xy[r];
        const uint8_t cur_r = static_cast<uint8_t>(r);

        if (is_krow && krow_row_end) {
            st.pipe.dram_pos[r] += st.dram_row_stride - st.row_bytes + bytes;
        } else {
            st.pipe.dram_pos[r] += bytes;
        }

        bool last = false;
        if (block_done) {
            st.pipe.blk_off_16[r] = 0u;
            st.pipe.sent_units[r] += credit_u;
            uint32_t next_wr = wr + (sub_block ? blk : bytes);
            if (next_wr >= usable) {
                next_wr = 0u;
            }
            st.pipe.wr_off[r] = next_wr;
            if (!is_krow) {
                uint32_t next_cb = st.pipe.cur_blk[r] + run;
                if (next_cb >= total) {
                    next_cb = 0u;
                    st.pipe.dram_pos[r] = st.dram_base + r * st.dram_recv_stride;
                }
                st.pipe.cur_blk[r] = static_cast<uint16_t>(next_cb);
            }
            const uint32_t new_done = st.pipe.blocks_done[r] + run;
            st.pipe.blocks_done[r] = static_cast<uint16_t>(new_done);
            if (new_done == total) {
                volatile uint32_t* sslot =
                    reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
                sslot[0] = st.pipe.sent_units[r];
                sslot[1] = next_wr;
                ++st.pipe.done_recv;
                if (st.pipe.done_recv == nrecv) {
                    finish_pipe_stream(st, client, st.pipe.wr_off[0]);
                    last = true;
                }
            }
        } else {
            st.pipe.blk_off_16[r] = static_cast<uint16_t>((boff + bytes) >> 4);
        }

        r = (r + 1u == nrecv) ? 0u : (r + 1u);
        st.pipe.next_r = static_cast<uint8_t>(r);

        t.dst.local_addr = dst_addr;
        t.dst.noc_xy_addr = recv_xy;
        t.l1_addr = extent.addr;
        t.payload_bytes = bytes;
        t.alloc_bytes = extent.alloc_bytes;
        t.last_of_cmd = last;
        t.client_slot = static_cast<uint8_t>(slot);
        t.dma_read_pending = true;
        t.noc_read_pending = false;
        t.dma_write = false;
        t.stream_recv = cur_r;
        t.sent_credits = credit_u;
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_r << credit_slot_shift);
        t.stream_fan = 1u;
        t.krow_rows = 0u;
        if constexpr (noc_index != 0) {
            t.stream_noc = st.stream_noc;
        }
        experimental::dma_async_read<false>(dma_read_stream, src_addr, extent.addr, bytes);
        dma.read_started = true;
        ++dma.reads;
        ++client.inflight;
        turn += bytes;
        if (last) {
            return ACCEPT_CMD_DONE;
        }
        if (shared && turn >= abi::CHUNK_SIZE) {
            return ACCEPT_TURN_END;
        }
    }
    return ACCEPT_STALL_PIPE;
}

// Issues a single-receiver stream transaction's data on NoC `noc`, then its credits. Returns false while the command
// buffer is busy, and the next call resumes after the packets already issued.
template <uint32_t noc>
FORCE_INLINE bool issue_stream_write(Transaction& t, TransactionRing& txn_ring) {
    if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
        if (noc_try_posted_write_packet(t.l1_addr, t.dst, t.payload_bytes, noc) == 0) {
            return false;
        }
    } else {
        const uint32_t total_len = t.payload_bytes;
        uint32_t done = txn_ring.write_issued_bytes();
        while (done < total_len) {
            const uint32_t n =
                noc_try_posted_write_packet(t.l1_addr + done, t.dst.at_offset(done), total_len - done, noc);
            if (n == 0) {
                txn_ring.add_write_issued_bytes(done - txn_ring.write_issued_bytes());
                return false;
            }
            done += n;
        }
    }
    t.posted_sent_target = noc_posted_writes_num_issued[noc];
    if (t.sent_credits != 0u) {
        noc_inc_sent_credit(static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.sent_credits, noc);
    }
    txn_ring.mark_write_issued();
    return true;
}

// Out of line, so the NoC1 copy's registers don't spill main()'s hot path.
__attribute__((noinline, optimize("Os"))) static bool issue_stream_write_noc1(
    Transaction& t, TransactionRing& txn_ring) {
    return issue_stream_write<1>(t, txn_ring);
}
