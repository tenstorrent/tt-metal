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
    volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.desc.dram_layer_blocks);
    cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = st.desc.recv_l1_base + next_wr;
    client.carve.state = CARVE_IDLE;
    ++client.accepted;
}

// KRowMajor multi-receiver / multi-row posted-write + SENT atomic emitter on the unified TransactionRing.
// Checks write_reg_cmd_buf non-blockingly on entry; once started, drains this transaction's posted packets tightly
// (bounded hardware NIU latency, never waits on consumer credits). When wait_posted_depart is true (2-slot 48 KB
// chunk where BounceArena cannot fit another chunk until this chunk retires), waits ~30..68 cycles for the last
// posted packet to depart local L1 so retire_transactions() frees the slot on try #1 and accept launches DMA i+1
// with zero arena_stalls and zero mid-scatter yields.
FORCE_INLINE bool issue_krow_scatter_write(
    uint32_t trid, Transaction& t, TransactionRing& txn_ring, bool wait_posted_depart) {
    const uint32_t s_noc = (noc_index == 0) ? 0u : t.stream_noc;
    volatile uint32_t* const cb = noc_cmd_buf_base(s_noc, write_reg_cmd_buf);
    if (cb[cmd_buf_reg(NOC_CMD_CTRL)] != NOC_CTRL_STATUS_READY) {
        return false;
    }
    const uint32_t rbytes = t.scatter_blk_bytes;
    const uint32_t count = t.stream_fan;
    const uint32_t cur_rows = t.krow_rows;
    if (rbytes != last_pwrite_len[s_noc]) {
        cb[cmd_buf_reg(NOC_AT_LEN_BE)] = rbytes;
        last_pwrite_len[s_noc] = rbytes;
    }
    const uint32_t row_stride = (cur_rows > 1u) ? (count * rbytes) : 0u;
    uint32_t src_k = t.l1_addr;
    const uint32_t dst_base = static_cast<uint32_t>(t.dst.local_addr);
    uint32_t posted_issued = noc_posted_writes_num_issued[s_noc];
    const uint16_t* const xys = krow_scatter_xy[trid] + t.stream_recv;
    for (uint32_t k = 0u; k < count; ++k) {
        if (k != 0u) {
            while (cb[cmd_buf_reg(NOC_CMD_CTRL)] != NOC_CTRL_STATUS_READY);
        }
        cb[cmd_buf_reg(NOC_RET_ADDR_COORDINATE)] = xys[k];
        uint32_t src = src_k;
        uint32_t dst = dst_base;
        for (uint32_t j = 0u; j < cur_rows; ++j) {
            if (j != 0u) {
                while (cb[cmd_buf_reg(NOC_CMD_CTRL)] != NOC_CTRL_STATUS_READY);
            }
            cb[cmd_buf_reg(NOC_TARG_ADDR_LO)] = src;
            cb[cmd_buf_reg(NOC_RET_ADDR_LO)] = dst;
            cb[cmd_buf_reg(NOC_CMD_CTRL)] = NOC_CTRL_SEND_REQ;
            ++posted_issued;
            src += row_stride;
            dst += rbytes;
        }
        src_k += rbytes;
    }
    noc_posted_writes_num_issued[s_noc] = posted_issued;
    t.posted_sent_target = posted_issued;
    if (t.stream_blocks != 0u) {
        volatile uint32_t* const at_cb = noc_cmd_buf_base(s_noc, write_at_cmd_buf);
        uint32_t sent_addr = t.stream_sent_l1_addr;
        while (at_cb[cmd_buf_reg(NOC_CMD_CTRL)] != NOC_CTRL_STATUS_READY);
        at_cb[cmd_buf_reg(NOC_AT_LEN_BE)] = NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) |
                                            NOC_AT_IND_32((sent_addr >> 2) & 0x3) | NOC_AT_IND_32_SRC(0);
        if (t.stream_blocks != last_sent_delta[s_noc]) {
            at_cb[cmd_buf_reg(NOC_AT_DATA)] = t.stream_blocks;
            last_sent_delta[s_noc] = t.stream_blocks;
        }
        for (uint32_t m = 0u; m < count; ++m) {
            if (m != 0u) {
                while (at_cb[cmd_buf_reg(NOC_CMD_CTRL)] != NOC_CTRL_STATUS_READY);
            }
            at_cb[cmd_buf_reg(NOC_TARG_ADDR_LO)] = sent_addr;
            at_cb[cmd_buf_reg(NOC_TARG_ADDR_COORDINATE)] = xys[m];
            at_cb[cmd_buf_reg(NOC_CMD_CTRL)] = NOC_CTRL_SEND_REQ;
            sent_addr += credit_slot_bytes;
        }
        noc_nonposted_atomics_acked[s_noc] += count;
        last_sent_addr[s_noc] = ~0u;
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

__attribute__((noinline, optimize("Os"))) static void krow_switch_plan(StreamState& st, uint32_t want_plan) {
    if (want_plan != 0u) {
        st.pipe.krow_chunk_rows = st.pipe.krow_plan[1].rows;
        st.pipe.krow_chunk_recv = st.pipe.krow_plan[1].recv;
        st.dma_read_cap = static_cast<uint8_t>(st.pipe.krow_plan[1].dma_cap);
        st.pipe.krow_chunk_bytes = st.pipe.krow_plan_chunk_bytes[1];
        st.pipe.krow_boff_step = st.pipe.krow_plan_boff_step[1];
    } else {
        st.pipe.krow_chunk_rows = st.pipe.krow_plan[0].rows;
        st.pipe.krow_chunk_recv = st.pipe.krow_plan[0].recv;
        st.dma_read_cap = static_cast<uint8_t>(st.pipe.krow_plan[0].dma_cap);
        st.pipe.krow_chunk_bytes = st.pipe.krow_plan_chunk_bytes[0];
        st.pipe.krow_boff_step = st.pipe.krow_plan_boff_step[0];
    }
    st.pipe.krow_active_plan = static_cast<uint16_t>(want_plan);
}

__attribute__((noinline, optimize("Os"))) static void finish_pipe_krow(StreamState& st, Client& client, uint32_t wr) {
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t sent_delta = st.pipe.krow_reserved_units;
    for (uint32_t r = 0u; r < nrecv; ++r) {
        st.pipe.sent_units[r] += sent_delta;
        st.pipe.wr_off[r] = wr;
        volatile uint32_t* sslot =
            reinterpret_cast<volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
        sslot[0] = st.pipe.sent_units[r];
        sslot[1] = wr;
    }
    st.pipe.krow_reserved_units = 0u;
    finish_pipe_stream(st, client, wr);
}

// Transaction's byte fields, from client_slot to the end, as words.
constexpr uint32_t flags_offset = offsetof(Transaction, client_slot);
constexpr uint32_t flag_words = (sizeof(Transaction) - flags_offset) / sizeof(uint32_t);
constexpr uint32_t flag_word(uint32_t field_offset) { return (field_offset - flags_offset) / sizeof(uint32_t); }
constexpr uint32_t flag_shift(uint32_t field_offset) { return 8u * (field_offset % sizeof(uint32_t)); }
static_assert(flags_offset % sizeof(uint32_t) == 0);
static_assert(
    flag_shift(offsetof(Transaction, client_slot)) == 0 && flag_shift(offsetof(Transaction, stream_noc)) == 0);
static_assert(
    flag_word(offsetof(Transaction, stream_recv)) == flag_word(offsetof(Transaction, client_slot)) &&
    flag_word(offsetof(Transaction, stream_fan)) == flag_word(offsetof(Transaction, client_slot)));
static_assert(
    flag_word(offsetof(Transaction, last_of_cmd)) == flag_word(offsetof(Transaction, stream_noc)) &&
    flag_word(offsetof(Transaction, dma_read_pending)) == flag_word(offsetof(Transaction, stream_noc)));

// Unified KRowMajor contiguous-row/receiver carver on BounceArena (<= 48 KB sole / <= 24 KB shared) + TransactionRing.
// Reads StreamState fields directly from local RAM.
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
        const uint32_t cur_blk = st.pipe.krow_block;
        if (__builtin_expect(cur_blk >= st.desc.total_blocks, 0)) {
            return ACCEPT_CMD_DONE;
        }
        const uint32_t cur_row = st.pipe.krow_row;
        const uint32_t cur_recv = st.pipe.krow_recv;
        const bool at_blk_start = (cur_row | cur_recv) == 0u;
        if (at_blk_start) {
            const uint32_t want_plan = shared ? 1u : 0u;
            if (__builtin_expect(want_plan != st.pipe.krow_active_plan, 0)) {
                krow_switch_plan(st, want_plan);
            }
        }
        if (dma.reads >= st.dma_read_cap) {
            return ACCEPT_STALL_PIPE;
        }

        const uint32_t rpc_rows = st.pipe.krow_chunk_rows;
        const uint32_t rpc_recv = st.pipe.krow_chunk_recv;
        const uint32_t rows_per_block = st.pipe.krow_rows_per_block;
        const uint32_t nrecv = st.desc.num_receivers;
        const uint32_t rem_rows = rows_per_block - cur_row;
        const uint32_t cur_rows = (rem_rows < rpc_rows) ? rem_rows : rpc_rows;
        const uint32_t rem_recv = nrecv - cur_recv;
        const uint32_t count = (rem_recv < rpc_recv) ? rem_recv : rpc_recv;
        const uint32_t rbytes = st.pipe.krow_row_bytes;
        const uint32_t bytes = __builtin_expect(cur_rows == rpc_rows && count == rpc_recv, 1)
                                   ? st.pipe.krow_chunk_bytes
                                   : ((cur_rows == 1u) ? (count * rbytes) : (cur_rows * st.desc.dram_recv_stride));

        if (shared && turn > 0u && bytes > abi::CHUNK_SIZE - turn) {
            return ACCEPT_TURN_END;
        }
        const uint32_t wr = st.pipe.wr_off[0];
        const uint32_t blk = st.desc.block_bytes;
        const uint32_t usable = st.pipe.usable_bytes;
        const uint32_t need_u = st.pipe.blk_units + ((wr + blk == usable) ? st.pipe.gap_units : 0u);
        if (at_blk_start && __builtin_expect(st.pipe.krow_free_units < need_u, 0)) {
            if (!krow_refresh_space(st, need_u)) {
                return ACCEPT_STALL_CREDIT;
            }
        }
        BounceArena::Allocation extent;
        if (!bounce_arena.try_alloc(bytes, extent)) {
            return ACCEPT_STALL_PIPE;
        }
        if (at_blk_start) {
            st.pipe.krow_free_units -= need_u;
            st.pipe.krow_reserved_units += need_u;
        }

        const uint32_t cur_boff = st.pipe.krow_boff;
        const uint32_t chunk_src = st.pipe.krow_dram_pos;
        st.pipe.krow_dram_pos = chunk_src + bytes;

        const bool rows_end = (cur_row + cur_rows == rows_per_block);
        uint32_t next_recv = cur_recv + count;
        uint32_t next_blk = cur_blk;
        uint32_t next_wr = wr;
        if (next_recv == nrecv) {
            next_recv = 0u;
            const uint32_t next_row = cur_row + cur_rows;
            if (next_row == rows_per_block) {
                st.pipe.krow_row = 0u;
                st.pipe.krow_boff = 0u;
                next_blk = cur_blk + 1u;
                st.pipe.krow_block = static_cast<uint16_t>(next_blk);
                next_wr = wr + blk;
                if (next_wr >= usable) {
                    next_wr = 0u;
                }
                st.pipe.wr_off[0] = next_wr;
            } else {
                st.pipe.krow_row = static_cast<uint16_t>(next_row);
                st.pipe.krow_boff = cur_boff + ((cur_rows == rpc_rows) ? st.pipe.krow_boff_step : (cur_rows * rbytes));
            }
        }
        st.pipe.krow_recv = static_cast<uint16_t>(next_recv);

        const bool last = (next_blk == st.desc.total_blocks);
        const uint32_t trid = txn_ring.claim_trid();
        Transaction& t = transactions[trid];
        t.dst.local_addr = st.desc.recv_l1_base + wr + cur_boff;
        t.l1_addr = extent.addr;
        t.payload_bytes = bytes;
        t.alloc_bytes = extent.alloc_bytes;
        t.stream_blocks = rows_end ? need_u : 0u;
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_recv << credit_slot_shift);
        t.scatter_blk_bytes = rbytes;
        // The byte fields from client_slot on, written as whole words; the ones not named here are 0.
        uint32_t flags[flag_words];
        flags[flag_word(offsetof(Transaction, client_slot))] =
            slot | (cur_recv << flag_shift(offsetof(Transaction, stream_recv))) |
            (count << flag_shift(offsetof(Transaction, stream_fan)));
        flags[flag_word(offsetof(Transaction, stream_noc))] =
            ((noc_index != 0) ? st.stream_noc : 0u) |
            (static_cast<uint32_t>(last) << flag_shift(offsetof(Transaction, last_of_cmd))) |
            (1u << flag_shift(offsetof(Transaction, dma_read_pending)));
        if (count > 1u) {
            flags[flag_word(offsetof(Transaction, krow_rows))] = cur_rows
                                                                 << flag_shift(offsetof(Transaction, krow_rows));
            static_assert(sizeof(krow_scatter_xy[trid]) == sizeof(st.desc.recv_noc_xy));
            static_assert(sizeof(st.desc.recv_noc_xy) == 4 * sizeof(uint32_t));
            static_assert(offsetof(abi::StreamDesc, recv_noc_xy) % sizeof(uint32_t) == 0);
            const uint32_t* const src_xy = reinterpret_cast<const uint32_t*>(st.desc.recv_noc_xy);
            uint32_t* const dst_xy = reinterpret_cast<uint32_t*>(krow_scatter_xy[trid]);
            dst_xy[0] = src_xy[0];
            dst_xy[1] = src_xy[1];
            dst_xy[2] = src_xy[2];
            dst_xy[3] = src_xy[3];
        } else {
            t.dst.noc_xy_addr = st.desc.recv_noc_xy[cur_recv];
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

// Cold PrefetcherPipe control states (WAIT_SIG / DRAIN / RESIZE) kept out-of-line at -Os so accept_pipe_stream
// stays compact and register-lean on the hot data path.
__attribute__((noinline, optimize("Os"))) AcceptOutcome
accept_pipe_control(uint32_t slot, uint32_t& done_changed, bool& continue_run) {
    Client& client = clients[slot];
    CarveCursor& carve = client.carve;
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;
    continue_run = false;

    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.desc.recv_sent_l1_addr);
        if (static_cast<int32_t>(cur - st.desc.block_bytes) < 0) {
            return ACCEPT_STALL_CREDIT;
        }
        if (st.desc.window_blocks != 0u) {
            const uint32_t s_noc = (noc_index == 0) ? 0u : st.stream_noc;
            const abi::NocEndpoint fdst{st.desc.recv_sent_l1_addr, static_cast<uint16_t>(st.desc.window_blocks)};
            if (noc_try_posted_write_packet(st.desc.recv_sent_l1_addr, fdst, sizeof(uint32_t), s_noc) == 0u) {
                return ACCEPT_STALL_PIPE;
            }
        }
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        done_changed |= 1u << slot;
        return ACCEPT_CMD_DONE;
    }

    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        for (uint32_t r = 0; r < nrecv; ++r) {
            const uint32_t sent =
                *reinterpret_cast<const volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
            if (acked != sent) {
                return ACCEPT_STALL_CREDIT;
            }
        }
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        done_changed |= 1u << slot;
        return ACCEPT_CMD_DONE;
    }

    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        const uint32_t blk = st.desc.block_bytes;
        const uint32_t ring_base = st.desc.recv_l1_base;
        const uint32_t ring_bytes = st.desc.window_blocks;
        const uint32_t ring_u = st.pipe.ring_units;
        const uint32_t usable = st.pipe.usable_bytes;
        for (uint32_t r = st.pipe.next_r; r < nrecv; ++r) {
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
                const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
                const uint32_t out_u = st.pipe.sent_units[r] - acked;
                const uint32_t free_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
                if (free_u < adj_units) {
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
                    st.desc.recv_noc_xy[r],
                    st.pipe.remote_sent_base + (r << credit_slot_shift),
                    adj_units,
                    (noc_index == 0) ? 0u : st.stream_noc);
            }
        }
        volatile uint32_t* cfg = reinterpret_cast<volatile uint32_t*>(st.desc.dram_layer_blocks);
        cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE] = blk;
        cfg[PREFETCHER_PIPE_CFG_FIFO_PTR_CHECKPOINT] = ring_base + st.pipe.wr_off[0];
        st.pipe.next_r = 0u;
        st.pipe.sub_state = PIPE_SUB_RUN;
    }
    if (st.desc.total_blocks == 0u) {
        if (client.inflight != 0u) {
            return ACCEPT_STALL_CREDIT;
        }
        while (!ncrisc_noc_nonposted_atomics_flushed((noc_index == 0) ? 0u : st.stream_noc));
        carve.state = CARVE_IDLE;
        ++client.accepted;
        ++client.completed;
        done_changed |= 1u << slot;
        return ACCEPT_CMD_DONE;
    }
    continue_run = true;
    return ACCEPT_STALL_PIPE;
}

// Real PrefetcherPipe protocol accept loop (out-of-line so main()'s hot path has zero extra spills).
// Supports: RecvContig (batched + streaming rotation, block_bytes <= 32 KB coalescing & > 32 KB sub-block
// chunking), fallback KRowMajor, fractional-ring trailing gaps, mid-flight page_size_switch, DRAIN, and WAIT_SIGNAL.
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
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;

    if (__builtin_expect(st.pipe.sub_state != PIPE_SUB_RUN || st.desc.total_blocks == 0u, 0)) {
        bool continue_run = false;
        const AcceptOutcome ctrl = accept_pipe_control(slot, done_changed, continue_run);
        if (!continue_run) {
            return ctrl;
        }
        if (st.stream_mode == STREAM_MODE_PIPE_KROW) {
            return ACCEPT_STALL_PIPE;
        }
    }

    const uint32_t blk = st.desc.block_bytes;
    const uint32_t ring_base = st.desc.recv_l1_base;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t usable = st.pipe.usable_bytes;
    const uint32_t total = st.desc.total_blocks;

    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t max_coal = st.desc.max_coalesce;
    const bool is_krow = (st.pipe.flags & abi::STREAM_PIPE_KROW) != 0u;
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
                    const uint32_t acked =
                        *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
                    const uint32_t out_u = st.pipe.sent_units[r] - acked;
                    const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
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
                        const uint32_t acked =
                            *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
                        const uint32_t out_u = st.pipe.sent_units[r] - acked;
                        const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
                        const uint32_t nu = blk_u + ((wr + blk == usable) ? gap_u : 0u);
                        ok = (avail_u >= nu);
                    }
                    if (ok) {
                        if (is_krow) {
                            const uint32_t rbytes = st.pipe.krow_row_bytes;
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
        const uint16_t recv_xy = st.desc.recv_noc_xy[r];
        const uint8_t cur_r = static_cast<uint8_t>(r);

        if (is_krow && krow_row_end) {
            st.pipe.dram_pos[r] += st.desc.dram_recv_stride - st.pipe.krow_row_bytes + bytes;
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
                    st.pipe.dram_pos[r] = static_cast<uint32_t>(st.desc.dram_src_base) + r * st.desc.dram_recv_stride;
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
        t.stream_blocks = credit_u;
        t.stream_sent_l1_addr = st.pipe.remote_sent_base + (cur_r << credit_slot_shift);
        t.stream_fan = 1u;
        t.scatter_idx = 0u;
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

// Helper for NOC1 single-receiver CMD_STREAM writes on drisc_service_noc1.elf (kept out-of-line so main()'s
// NIU0 stream path stays identical in register pressure and codegen to drisc_service_noc0.elf).
__attribute__((noinline, optimize("Os"))) static bool issue_stream_write_noc1(
    Transaction& t, TransactionRing& txn_ring) {
    if (txn_ring.write_issued_bytes() == 0 && t.payload_bytes <= NOC_MAX_BURST_SIZE) {
        if (noc_try_posted_write_packet_niu<1>(t.l1_addr, t.dst, t.payload_bytes) == 0) {
            return false;
        }
    } else {
        while (txn_ring.write_issued_bytes() < t.payload_bytes) {
            const uint32_t done = txn_ring.write_issued_bytes();
            const uint32_t n =
                noc_try_posted_write_packet_niu<1>(t.l1_addr + done, t.dst.at_offset(done), t.payload_bytes - done);
            if (n == 0) {
                break;
            }
            txn_ring.add_write_issued_bytes(n);
        }
        if (txn_ring.write_issued_bytes() < t.payload_bytes) {
            return false;
        }
    }
    t.posted_sent_target = noc_posted_writes_num_issued[1];
    if (t.stream_blocks != 0u) {
        noc_inc_sent_credit_niu<1>(static_cast<uint16_t>(t.dst.noc_xy_addr), t.stream_sent_l1_addr, t.stream_blocks);
    }
    txn_ring.mark_write_issued();
    return true;
}
