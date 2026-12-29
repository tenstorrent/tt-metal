// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// CMD_STREAM: per-client stream state, loading a descriptor into it, and whether its receivers have room. Part of
// drisc_service.cpp's translation unit.

#include <algorithm>
#include <cstdint>

#include "hostdev/drisc_service/abi.hpp"
#include "hostdev/remote_dfb_config_layout.h"
#include "l1_layout.hpp"
#include "service_state.hpp"

enum PipeSubState : uint8_t {
    PIPE_SUB_RUN = 0,
    PIPE_SUB_RESIZE = 1,
    PIPE_SUB_DRAIN = 2,
    PIPE_SUB_WAIT_SIG = 3,
    PIPE_SUB_REFUSED = 4,  // malformed; stays in the cursor, sending nothing, until the client detaches
};

// PrefetcherPipe credits: one counter slot per receiver, counting units of ring space.
constexpr uint32_t credit_slot_shift = 4;
constexpr uint32_t credit_slot_bytes = 1u << credit_slot_shift;
static_assert(credit_slot_bytes == L1_ALIGNMENT);
constexpr uint32_t credit_unit_bytes = L1_ALIGNMENT;  // REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE

// GDDR reads in flight at which one bank reaches its peak bandwidth.
constexpr uint32_t dma_inflight_target_bytes = 24 * 1024;

// Blocks up to this size are coalesced, several to a transaction of at most this size, and larger ones are split into
// pieces of at most abi::CHUNK_SIZE. A third of the bounce buffer, so one transaction is read while others are written.
constexpr uint32_t max_coalesced_bytes = l1::BOUNCE_BUFFER_SIZE / 3u;

// How a KRowMajor scatter cuts its blocks into chunks, one transaction each.
struct KrowPlan {
    uint32_t chunk_bytes;
    uint16_t rows;       // per chunk
    uint16_t recv;       // per chunk
    uint16_t boff_step;  // bytes a full chunk advances in each receiver's block
    uint16_t dma_cap;    // most reads in flight
};

struct alignas(256) StreamState {
    // From the client's StreamDesc.
    uint32_t dram_base;  // bank-local GDDR offset
    union {
        uint32_t dram_recv_stride;  // RecvContig
        uint32_t dram_row_stride;   // KRowMajor
    };
    uint32_t config_page_addr;
    uint32_t row_bytes;  // KRowMajor: one receiver's part of a row
    uint32_t block_bytes;
    uint32_t total_blocks;
    uint32_t signal_addr;
    uint32_t wait_value;
    uint32_t signal_forward_noc_xy;
    // From the pipe's config page.
    uint32_t ring_base;
    uint32_t ring_bytes;
    uint32_t ack_base;
    uint16_t recv_noc_xy[abi::STREAM_MAX_RECV];
    uint8_t num_receivers;

    uint8_t kind;           // abi::StreamKind
    bool krow_scatter;      // KRowMajor whose receivers all advance together (accept_pipe_krow)
    uint8_t stream_noc;     // NIU index for CMD_STREAM posted writes & SENT atomics (0 on noc0; 0 or 1 on noc1)
    uint8_t dma_read_cap;   // most of the stream's DMA reads in flight, 1..dma_read_queue_depth
    uint16_t max_coalesce;  // RecvContig: most blocks one transaction carries
    struct {
        uint32_t ring_units;
        uint32_t usable_bytes;
        uint32_t blk_units;
        uint32_t gap_units;
        uint32_t local_sent_base;
        uint32_t remote_sent_base;
        uint32_t sent_units[abi::STREAM_MAX_RECV];
        uint32_t wr_off[abi::STREAM_MAX_RECV];  // KRowMajor scatter: only [0] advances until the command ends
        union {
            // One receiver at a time.
            struct {
                uint32_t dram_pos[abi::STREAM_MAX_RECV];
                uint16_t blocks_done[abi::STREAM_MAX_RECV];
                uint16_t cur_blk[abi::STREAM_MAX_RECV];
                uint16_t blk_off_16[abi::STREAM_MAX_RECV];  // offset in the current block, in 16 B units
            };
            // krow_scatter: every receiver together.
            struct {
                uint32_t dram_pos;
                uint32_t boff;            // offset in each receiver's current block
                uint32_t free_units;      // ring space at the slowest receiver: last scan, less what was reserved since
                uint32_t reserved_units;  // credit units reserved at every receiver since the command started
                KrowPlan plan;            // the active one of `plans`
                KrowPlan plans[2];        // [0] for a client alone on the seat, [1] for a shared seat
                uint16_t rows_per_block;
                uint16_t block;
                uint16_t row;
                uint16_t recv;
                uint16_t active_plan;
            } krow;
        };
        uint8_t next_r;
        uint8_t done_recv;
        uint8_t sub_state;
    } pipe;
};
static_assert(sizeof(StreamState) == 256, "StreamState must be power-of-two sized for shift indexing");
static_assert((abi::STREAM_MAX_BLOCK_BYTES - abi::LOCAL_SIZE_ALIGN) >> 4 <= 0xFFFF, "blk_off_16 must hold any offset");

StreamState streams[abi::MAX_CLIENTS];

// Receiver r's counter in the credit slots at `base`: what it was sent, or what it has acked.
FORCE_INLINE uint32_t read_credits(uint32_t base, uint32_t r) {
    return *reinterpret_cast<const volatile uint32_t*>(base + (r << credit_slot_shift));
}

// Ring space free at a receiver, in credit units, given the totals sent to it and acked by it.
FORCE_INLINE uint32_t free_ring_units(uint32_t ring_units, uint32_t sent_units, uint32_t acked_units) {
    const uint32_t outstanding = sent_units - acked_units;
    return (outstanding >= ring_units) ? 0u : (ring_units - outstanding);
}

// Every receiver has acked all it was sent.
__attribute__((noinline, optimize("Os"))) bool all_credits_acked(const StreamState& st) {
    for (uint32_t r = 0; r < st.num_receivers; ++r) {
        if (read_credits(st.ack_base, r) != read_credits(st.pipe.local_sent_base, r)) {
            return false;
        }
    }
    return true;
}

// How many reads of eff_chunk bytes to keep in flight: enough to keep the GDDR bank busy (dma_inflight_target_bytes),
// while leaving bounce buffer room for chunks still being written out. allow_2slot_cap2 is for a KRowMajor client alone
// on the seat: its chunks take half the buffer each, so it uses all of it, to read one chunk while the last is written.
__attribute__((noinline, optimize("Os"))) static uint8_t compute_dma_read_cap(
    uint32_t eff_chunk, bool allow_2slot_cap2) {
    const uint32_t aligned = align_power_of_2(eff_chunk, DRAM_ALIGNMENT);
    uint32_t slots = 0u;
    for (uint32_t rem = l1::BOUNCE_BUFFER_SIZE; rem >= aligned && slots < 8u; rem -= aligned) {
        ++slots;
    }
    uint32_t hi;
    if (slots >= 4u) {
        hi = slots - 2u;
    } else if (slots == 2u && allow_2slot_cap2) {
        hi = 2u;
    } else {
        hi = (slots > 1u) ? (slots - 1u) : 1u;
    }
    if (hi > dma_read_queue_depth) {
        hi = dma_read_queue_depth;
    }
    const uint32_t need = (dma_inflight_target_bytes + eff_chunk - 1u) / eff_chunk;
    uint32_t cap = (need > 2u) ? need : 2u;
    if (cap > hi) {
        cap = hi;
    }
    return static_cast<uint8_t>(cap);
}

// Chunks of at most max_chunk bytes: as many whole rows as fit, or, when not even one does, an even split of a row's
// receivers. `alone`: the plan for a client alone on the seat.
__attribute__((noinline, optimize("Os"))) static void make_krow_plan(
    const StreamState& st, uint32_t max_chunk, bool alone, KrowPlan& plan) {
    const uint32_t full_row_bytes = st.dram_row_stride;
    const uint32_t num_recv = st.num_receivers;
    uint32_t rows = 1u;
    uint32_t recv = num_recv;
    if (full_row_bytes <= max_chunk) {
        rows = std::min(std::min<uint32_t>(max_chunk / full_row_bytes, st.pipe.krow.rows_per_block), 255ul);
    } else {
        const uint32_t max_recv = std::min(max_chunk / st.row_bytes, num_recv);
        const uint32_t num_groups = (num_recv + max_recv - 1u) / max_recv;
        recv = (num_recv + num_groups - 1u) / num_groups;
    }
    plan.chunk_bytes = rows * recv * st.row_bytes;
    plan.rows = static_cast<uint16_t>(rows);
    plan.recv = static_cast<uint16_t>(recv);
    plan.boff_step = static_cast<uint16_t>(rows * st.row_bytes);
    plan.dma_cap = compute_dma_read_cap(plan.chunk_bytes, alone);
}

// Not optimized for size: that would turn the copy into a memcpy call, which this kernel does not link.
__attribute__((noinline)) static void krow_switch_plan(StreamState& st, uint32_t want_plan) {
    st.pipe.krow.plan = st.pipe.krow.plans[want_plan];
    st.pipe.krow.active_plan = static_cast<uint16_t>(want_plan);
    st.dma_read_cap = static_cast<uint8_t>(st.pipe.krow.plan.dma_cap);
}

__attribute__((noinline, optimize("Os"))) void refuse_stream(
    StreamState& st, uint32_t slot, abi::StreamRefusal reason) {
    st.pipe.sub_state = PIPE_SUB_REFUSED;
    command_block->header.stream_refused = (slot << abi::STREAM_REFUSED_SLOT_SHIFT) | reason;
}

// Why the kernel cannot run the stream in `st`.
__attribute__((noinline, optimize("Os"))) abi::StreamRefusal check_stream_blocks(const StreamState& st) {
    constexpr uint32_t align_mask = abi::LOCAL_SIZE_ALIGN - 1;
    const uint32_t blk = st.block_bytes;
    if (blk == 0u || (blk & align_mask) != 0u || blk > st.ring_bytes || blk > abi::STREAM_MAX_BLOCK_BYTES) {
        return abi::STREAM_REFUSED_BLOCK_BYTES;
    }
    if (st.total_blocks > abi::STREAM_MAX_BLOCKS) {
        return abi::STREAM_REFUSED_BLOCK_COUNT;
    }
    if (st.kind == abi::STREAM_KROW) {
        const uint32_t row_bytes = st.row_bytes;
        if (row_bytes == 0u || (row_bytes & align_mask) != 0u || blk % row_bytes != 0u) {
            return abi::STREAM_REFUSED_ROW_BYTES;
        }
    }
    return abi::STREAM_ACCEPTED;
}

// Reads the pipe's ring, receivers and credit counters from its config page. False if it has too few or many receivers.
__attribute__((noinline, optimize("Os"))) static bool load_pipe_config(StreamState& st) {
    const uint32_t cfg_addr = st.config_page_addr;
    const volatile uint32_t* cfg = reinterpret_cast<const volatile uint32_t*>(cfg_addr);
    const uint32_t num_recv = cfg[REMOTE_DFB_CFG_NUM_RECEIVERS];
    if (num_recv == 0u || num_recv > abi::STREAM_MAX_RECV) {
        return false;
    }
    st.num_receivers = static_cast<uint8_t>(num_recv);
    st.ring_base = cfg[REMOTE_DFB_CFG_FIFO_START];
    st.ring_bytes = cfg[REMOTE_DFB_CFG_FIFO_SIZE];
    st.ack_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET];
    st.pipe.local_sent_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET];
    st.pipe.remote_sent_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET];
    const volatile uint32_t* xy =
        reinterpret_cast<const volatile uint32_t*>(cfg_addr + cfg[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET]);
    for (uint32_t r = 0; r < num_recv; ++r) {
        const uint32_t x = xy[2u * r];
        const uint32_t y = xy[2u * r + 1u];
        st.recv_noc_xy[r] = static_cast<uint16_t>(abi::noc_xy(x, y));
        const volatile uint32_t* sslot =
            reinterpret_cast<const volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
        st.pipe.sent_units[r] = sslot[0];
        st.pipe.wr_off[r] = sslot[1];
    }
    return true;
}

// A KRowMajor stream's receivers can all advance together: each row is contiguous in GDDR, one receiver's part of it
// fits a packet, and every receiver is at the same place in its ring.
__attribute__((noinline, optimize("Os"))) static bool can_krow_scatter(const StreamState& st) {
    if (st.row_bytes > NOC_MAX_BURST_SIZE || st.dram_row_stride != st.num_receivers * st.row_bytes ||
        st.block_bytes / st.row_bytes > 0xFFFFu) {
        return false;
    }
    for (uint32_t r = 1u; r < st.num_receivers; ++r) {
        if (st.pipe.wr_off[r] != st.pipe.wr_off[0]) {
            return false;
        }
    }
    return true;
}

__attribute__((noinline, optimize("Os"))) static void start_krow_scatter(StreamState& st) {
    auto& krow = st.pipe.krow;
    krow.rows_per_block = static_cast<uint16_t>(st.block_bytes / st.row_bytes);
    make_krow_plan(st, l1::BOUNCE_BUFFER_SIZE / 2u, true, krow.plans[0]);
    make_krow_plan(st, abi::CHUNK_SIZE, false, krow.plans[1]);
    // Start on the plan for a client alone; accept_pipe_krow switches plans at a block start.
    krow_switch_plan(st, 0u);
    krow.dram_pos = st.dram_base;
    krow.boff = 0u;
    krow.free_units = 0u;
    krow.reserved_units = 0u;
    krow.block = 0u;
    krow.row = 0u;
    krow.recv = 0u;
}

// Starts a stream that carves one receiver at a time. `start_block` is null for KRowMajor.
__attribute__((noinline, optimize("Os"))) static void start_per_receiver(
    StreamState& st, const volatile uint16_t* start_block) {
    const uint32_t blk = st.block_bytes;
    const bool is_krow = start_block == nullptr;
    uint32_t dram_pos = st.dram_base;
    for (uint32_t r = 0; r < st.num_receivers; ++r) {
        const uint16_t first = is_krow ? 0u : start_block[r];
        st.pipe.dram_pos[r] = dram_pos + first * blk;
        st.pipe.cur_blk[r] = first;
        st.pipe.blocks_done[r] = 0u;
        st.pipe.blk_off_16[r] = 0u;
        dram_pos += is_krow ? st.row_bytes : st.dram_recv_stride;
    }

    uint32_t chunk;
    uint32_t coalesce = 1u;
    if (!is_krow && blk <= max_coalesced_bytes) {
        coalesce = max_coalesced_bytes / blk;
        chunk = std::clamp<uint32_t>(st.total_blocks, 1u, coalesce) * blk;
    } else {
        const uint32_t unit = is_krow ? st.row_bytes : blk;
        const uint32_t pieces = (unit + abi::CHUNK_SIZE - 1u) / abi::CHUNK_SIZE;
        chunk = (unit + pieces - 1u) / pieces;
    }
    st.max_coalesce = static_cast<uint16_t>(coalesce);
    st.dma_read_cap = compute_dma_read_cap(chunk, false);
}

// Loads the StreamDesc at `desc_addr` (0 = the slot's first) into `st`, ready to carve, or refuses it.
__attribute__((noinline, optimize("Os"))) void load_stream_desc(StreamState& st, uint32_t slot, uint32_t desc_addr) {
    const volatile abi::StreamDesc* src =
        reinterpret_cast<const volatile abi::StreamDesc*>(desc_addr != 0u ? desc_addr : l1::stream_desc_addr(slot, 0));
    st.kind = src->kind;
    st.krow_scatter = false;
    st.stream_noc =
        (noc_index == 0 || ((src->stream_opts & abi::STREAM_OPT_NOC0) != 0u && niu0_stream_enabled)) ? 0u : noc_index;
    if (st.kind == abi::STREAM_WAIT_SIG) {
        st.signal_addr = src->signal_addr;
        st.wait_value = src->wait_value;
        st.signal_forward_noc_xy = src->signal_forward_noc_xy;
        st.pipe.sub_state = PIPE_SUB_WAIT_SIG;
        return;
    }
    if (st.kind != abi::STREAM_RECV_CONTIG && st.kind != abi::STREAM_KROW && st.kind != abi::STREAM_DRAIN) {
        refuse_stream(st, slot, abi::STREAM_REFUSED_KIND);
        return;
    }
    st.config_page_addr = src->config_page_addr;
    if (!load_pipe_config(st)) {
        refuse_stream(st, slot, abi::STREAM_REFUSED_RECEIVERS);
        return;
    }
    if (st.kind == abi::STREAM_DRAIN) {
        st.pipe.sub_state = PIPE_SUB_DRAIN;
        return;
    }
    st.dram_base = static_cast<uint32_t>(src->dram_src_base);
    st.dram_recv_stride = src->dram_recv_stride;  // KRowMajor: the same word is dram_row_stride
    st.row_bytes = src->row_bytes;
    st.block_bytes = src->block_bytes;
    st.total_blocks = src->total_blocks;
    const abi::StreamRefusal refusal = check_stream_blocks(st);
    if (refusal != abi::STREAM_ACCEPTED) {
        refuse_stream(st, slot, refusal);
        return;
    }
    const uint32_t gap_bytes = st.ring_bytes % st.block_bytes;
    st.pipe.usable_bytes = st.ring_bytes - gap_bytes;
    st.pipe.ring_units = st.ring_bytes / credit_unit_bytes;
    st.pipe.blk_units = st.block_bytes / credit_unit_bytes;
    st.pipe.gap_units = gap_bytes / credit_unit_bytes;
    st.pipe.next_r = 0u;
    st.pipe.done_recv = 0u;
    if (st.kind == abi::STREAM_RECV_CONTIG) {
        start_per_receiver(st, src->start_block);
    } else if (can_krow_scatter(st)) {
        st.krow_scatter = true;
        start_krow_scatter(st);
    } else {
        start_per_receiver(st, nullptr);
    }
    const volatile uint32_t* cfg = reinterpret_cast<const volatile uint32_t*>(st.config_page_addr);
    st.pipe.sub_state =
        (cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE] == st.block_bytes) ? PIPE_SUB_RUN : PIPE_SUB_RESIZE;
}

// Recounts krow.free_units, the ring space free at every receiver. Reads every receiver's ack word, so callers use it
// only when the last count no longer covers a block.
__attribute__((noinline, optimize("Os"))) bool krow_refresh_space(StreamState& st, uint32_t need_u) {
    const uint32_t nrecv = st.num_receivers;
    const uint32_t ack_base = st.ack_base;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t sent_delta = st.pipe.krow.reserved_units;
    uint32_t min_avail = ring_u;
    for (uint32_t r = 0u; r < nrecv; ++r) {
        const uint32_t avail_u = free_ring_units(ring_u, st.pipe.sent_units[r] + sent_delta, read_credits(ack_base, r));
        if (avail_u < min_avail) {
            min_avail = avail_u;
        }
    }
    st.pipe.krow.free_units = min_avail;
    return min_avail >= need_u;
}

__attribute__((noinline, optimize("Os"))) bool pipe_carve_ready(uint32_t slot) {
    const Client& client = clients[slot];
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.num_receivers;
    const uint32_t ack_base = st.ack_base;
    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            return false;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.signal_addr);
        return static_cast<int32_t>(cur - st.wait_value) >= 0;
    }
    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        return client.inflight == 0u && all_credits_acked(st);
    }
    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        return client.inflight == 0u;
    }
    if (st.pipe.sub_state == PIPE_SUB_REFUSED) {
        return false;
    }
    const uint32_t total = st.total_blocks;
    if (total == 0u) {
        return client.inflight == 0u;
    }
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t blk = st.block_bytes;
    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t usable = st.pipe.usable_bytes;
    if (st.krow_scatter) {
        if (st.pipe.krow.block >= total) {
            return false;
        }
        if (st.pipe.krow.row != 0u || st.pipe.krow.recv != 0u) {
            return true;
        }
        const uint32_t need_u = blk_u + ((st.pipe.wr_off[0] + blk == usable) ? gap_u : 0u);
        return (st.pipe.krow.free_units >= need_u) || krow_refresh_space(st, need_u);
    }
    uint32_t r = st.pipe.next_r;
    for (uint32_t tries = 0; tries < nrecv; ++tries) {
        if (st.pipe.blocks_done[r] < total) {
            if (st.pipe.blk_off_16[r] != 0u) {
                st.pipe.next_r = static_cast<uint8_t>(r);
                return true;
            }
            const uint32_t avail_u = free_ring_units(ring_u, st.pipe.sent_units[r], read_credits(ack_base, r));
            const uint32_t need_u = blk_u + ((st.pipe.wr_off[r] + blk == usable) ? gap_u : 0u);
            if (avail_u >= need_u) {
                st.pipe.next_r = static_cast<uint8_t>(r);
                return true;
            }
        }
        r = (r + 1u == nrecv) ? 0u : (r + 1u);
    }
    return false;
}
