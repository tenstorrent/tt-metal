// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// CMD_STREAM: per-client stream state, loading a descriptor into it, and whether its receivers have room. Part of
// drisc_service.cpp's translation unit.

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
    PIPE_SUB_REFUSED = 4,  // not runnable; stays in the cursor, sending nothing, until the client detaches
};

enum StreamMode : uint8_t {
    STREAM_MODE_PIPE = 2,       // PrefetcherPipe RecvContig/Streaming
    STREAM_MODE_PIPE_KROW = 3,  // PrefetcherPipe KRowMajor scatter
};

// PrefetcherPipe credits: one counter slot per receiver, counting units of ring space.
constexpr uint32_t credit_slot_shift = 4;
constexpr uint32_t credit_slot_bytes = 1u << credit_slot_shift;
static_assert(credit_slot_bytes == L1_ALIGNMENT);
constexpr uint32_t credit_unit_bytes = L1_ALIGNMENT;  // REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE

// GDDR reads in flight at which one bank reaches its peak bandwidth.
constexpr uint32_t dma_inflight_target_bytes = 24 * 1024;

struct alignas(256) StreamState {
    abi::StreamDesc desc;
    uint32_t ack_base;
    uint8_t stream_mode;   // StreamMode
    uint8_t stream_noc;    // NIU index for CMD_STREAM posted writes & SENT atomics (0 on noc0; 0 or 1 on noc1)
    uint8_t dma_read_cap;  // 1..4 in load_stream_desc() (0 in desc -> auto for Pipe)
    struct {
        uint32_t ring_units;
        uint32_t usable_bytes;
        uint32_t blk_units;
        uint32_t gap_units;
        uint32_t local_sent_base;
        uint32_t remote_sent_base;
        uint32_t krow_row_bytes;
        // Per receiver, except in the krow_* overlays: a KRowMajor scatter (STREAM_MODE_PIPE_KROW) moves every receiver
        // together. Plan [0] is for a client alone on the seat (48 KB chunks), plan [1] for a shared seat (24 KB
        // chunks).
        union {
            uint32_t dram_pos[abi::STREAM_MAX_RECV];
            struct {
                uint32_t krow_dram_pos;
                uint32_t krow_chunk_bytes;  // active plan
                uint32_t krow_boff_step;    // active plan: bytes a full chunk advances in each receiver's block
                uint32_t krow_boff;         // offset in each receiver's current block
                uint32_t
                    krow_free_units;  // ring space at the slowest receiver: last scan, less what was reserved since
                uint32_t krow_reserved_units;  // credit units reserved at every receiver since the command started
                uint32_t krow_plan_chunk_bytes[2];
            };
        };
        uint32_t sent_units[abi::STREAM_MAX_RECV];
        uint32_t wr_off[abi::STREAM_MAX_RECV];  // KRowMajor scatter: only [0] advances until the command ends
        union {
            uint16_t blocks_done[abi::STREAM_MAX_RECV];
            struct {
                uint16_t rows;  // per chunk
                uint16_t recv;  // per chunk
                uint16_t dma_cap;
            } krow_plan[2];
        };
        union {
            uint16_t cur_blk[abi::STREAM_MAX_RECV];
            struct {
                uint16_t krow_rows_per_block;
                uint16_t krow_chunk_rows;  // active plan
                uint16_t krow_chunk_recv;  // active plan
                uint16_t krow_block;
                uint16_t krow_row;
                uint16_t krow_recv;
                uint16_t krow_active_plan;
            };
        };
        union {
            uint16_t blk_off_16[abi::STREAM_MAX_RECV];  // offset in the current block, in 16 B units
            uint16_t krow_plan_boff_step[2];
        };
        uint8_t next_r;
        uint8_t done_recv;
        uint8_t flags;
        uint8_t sub_state;
    } pipe;
};
static_assert(sizeof(StreamState) == 256, "StreamState must be power-of-two sized for shift indexing");
static_assert((abi::STREAM_MAX_BLOCK_BYTES - abi::LOCAL_SIZE_ALIGN) >> 4 <= 0xFFFF, "blk_off_16 must hold any offset");

StreamState streams[abi::MAX_CLIENTS];

// Auto DMA read-depth cap (when caller leaves dma_read_cap == 0):
// BH GDDR6 1-bank probe hits peak (63.8 GB/s) at ~24 KB in flight and saturates by cap=4; keep >= 2 arena
// slots free for in-flight NoC writes when >= 4 slots fit, 1 free slot for 3-slot chunks, and allow cap=2 on
// 2-slot sole KRowMajor chunks so DMA i+1 overlaps with chunk i's NIU scatter drain.
__attribute__((noinline, optimize("Os"))) static uint8_t compute_auto_dma_cap(
    uint32_t eff_chunk, bool allow_2slot_cap2) {
    if (eff_chunk == 0u) {
        return dma_read_queue_depth;
    }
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

__attribute__((noinline, optimize("Os"))) static void compute_krow_plan(
    uint32_t cap,
    uint32_t row_bytes,
    uint32_t rows_per_block,
    uint32_t rbytes,
    uint32_t num_recv,
    uint16_t& out_rpc_rows,
    uint16_t& out_rpc_recv,
    uint32_t& out_eff_chunk,
    uint16_t& out_boff_step) {
    uint32_t rpc_rows = 1u;
    uint32_t rpc_recv = num_recv;
    uint32_t eff_chunk;
    if (row_bytes <= cap) {
        rpc_rows = cap / row_bytes;
        if (rpc_rows > rows_per_block) {
            rpc_rows = rows_per_block;
        }
        if (rpc_rows > 255u) {
            rpc_rows = 255u;
        }
        eff_chunk = rpc_rows * row_bytes;
    } else {
        uint32_t max_rpc = cap / rbytes;
        if (max_rpc > num_recv) {
            max_rpc = num_recv;
        }
        const uint32_t num_groups = (num_recv + max_rpc - 1u) / max_rpc;
        rpc_recv = (num_recv + num_groups - 1u) / num_groups;
        eff_chunk = rpc_recv * rbytes;
    }
    out_rpc_rows = static_cast<uint16_t>(rpc_rows);
    out_rpc_recv = static_cast<uint16_t>(rpc_recv);
    out_eff_chunk = eff_chunk;
    out_boff_step = static_cast<uint16_t>(rpc_rows * rbytes);
}

__attribute__((noinline, optimize("Os"))) void refuse_stream(
    StreamState& st, uint32_t slot, abi::StreamRefusal reason) {
    st.pipe.sub_state = PIPE_SUB_REFUSED;
    command_block->header.stream_refused = (slot << abi::STREAM_REFUSED_SLOT_SHIFT) | reason;
}

// Why the kernel cannot run the pipe stream in `st.desc` through a ring of `ring_bytes`.
__attribute__((noinline, optimize("Os"))) abi::StreamRefusal check_stream_blocks(
    const StreamState& st, uint32_t ring_bytes) {
    constexpr uint32_t align_mask = abi::LOCAL_SIZE_ALIGN - 1;
    const uint32_t blk = st.desc.block_bytes;
    if (blk == 0u || (blk & align_mask) != 0u || blk > ring_bytes || blk > abi::STREAM_MAX_BLOCK_BYTES) {
        return abi::STREAM_REFUSED_BLOCK_BYTES;
    }
    if (st.desc.total_blocks > abi::STREAM_MAX_BLOCKS) {
        return abi::STREAM_REFUSED_BLOCK_COUNT;
    }
    if ((st.pipe.flags & abi::STREAM_PIPE_KROW) != 0u) {
        const uint32_t row_bytes = st.desc.recv_sent_l1_addr;
        if (row_bytes == 0u || (row_bytes & align_mask) != 0u || blk % row_bytes != 0u) {
            return abi::STREAM_REFUSED_ROW_BYTES;
        }
    }
    return abi::STREAM_ACCEPTED;
}

__attribute__((noinline, optimize("Os"))) void load_stream_desc(StreamState& st, uint32_t slot, uint32_t desc_addr) {
    const volatile abi::StreamDesc* src =
        reinterpret_cast<const volatile abi::StreamDesc*>(desc_addr != 0u ? desc_addr : l1::stream_desc_addr(slot, 0));
    st.desc.dram_src_base = src->dram_src_base;
    st.desc.dram_recv_stride = src->dram_recv_stride;
    st.desc.dram_layer_blocks = src->dram_layer_blocks;
    st.desc.recv_l1_base = src->recv_l1_base;
    st.desc.recv_sent_l1_addr = src->recv_sent_l1_addr;
    st.desc.block_bytes = src->block_bytes;
    st.desc.window_blocks = src->window_blocks;
    st.desc.total_blocks = src->total_blocks;
    st.desc.num_receivers = src->num_receivers;
    st.desc.max_coalesce = src->max_coalesce;
    st.desc.pipe_flags = src->pipe_flags;
    st.desc.stream_opts = src->stream_opts;
    st.desc.dma_read_cap = src->dma_read_cap;
    const uint32_t raw_cap = st.desc.dma_read_cap;
    st.dma_read_cap =
        static_cast<uint8_t>((raw_cap == 0u || raw_cap > dma_read_queue_depth) ? dma_read_queue_depth : raw_cap);
    if constexpr (noc_index == 0) {
        st.stream_noc = 0u;
    } else {
        st.stream_noc = ((st.desc.stream_opts & abi::STREAM_OPT_NOC0) != 0u && niu0_stream_enabled) ? 0u : noc_index;
    }

    if (st.desc.pipe_flags != 0u) {
        st.stream_mode = STREAM_MODE_PIPE;
        st.pipe.flags = st.desc.pipe_flags;
        if (st.pipe.flags & abi::STREAM_PIPE_WAIT_SIG) {
            st.pipe.sub_state = PIPE_SUB_WAIT_SIG;
            return;
        }
        const uint32_t cfg_addr = st.desc.dram_layer_blocks;
        const volatile uint32_t* cfg = reinterpret_cast<const volatile uint32_t*>(cfg_addr);
        const uint32_t num_recv = cfg[REMOTE_DFB_CFG_NUM_RECEIVERS];
        if (num_recv == 0u || num_recv > abi::STREAM_MAX_RECV) {
            refuse_stream(st, slot, abi::STREAM_REFUSED_RECEIVERS);
            return;
        }
        const uint32_t ring_base = cfg[REMOTE_DFB_CFG_FIFO_START];
        const uint32_t ring_bytes = cfg[REMOTE_DFB_CFG_FIFO_SIZE];
        const uint32_t applied_entry = cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE];
        const uint32_t noc_xy_ptr = cfg_addr + cfg[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET];
        const uint32_t local_sent_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET];
        st.ack_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET];
        st.pipe.local_sent_base = local_sent_base;
        st.pipe.remote_sent_base = cfg_addr + cfg[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET];
        st.desc.num_receivers = static_cast<uint16_t>(num_recv);
        st.desc.recv_l1_base = ring_base;
        st.desc.window_blocks = ring_bytes;
        if (st.pipe.flags & abi::STREAM_PIPE_DRAIN) {
            st.pipe.sub_state = PIPE_SUB_DRAIN;
            return;
        }
        const abi::StreamRefusal refusal = check_stream_blocks(st, ring_bytes);
        if (refusal != abi::STREAM_ACCEPTED) {
            refuse_stream(st, slot, refusal);
            return;
        }
        const uint32_t blk = st.desc.block_bytes;
        const uint32_t gap_bytes = ring_bytes % blk;
        st.pipe.usable_bytes = ring_bytes - gap_bytes;
        st.pipe.ring_units = ring_bytes / credit_unit_bytes;
        st.pipe.blk_units = blk / credit_unit_bytes;
        st.pipe.gap_units = gap_bytes / credit_unit_bytes;
        st.pipe.krow_row_bytes = st.desc.recv_sent_l1_addr;
        const bool is_krow = (st.pipe.flags & abi::STREAM_PIPE_KROW) != 0u;
        const bool is_streaming = (st.pipe.flags & abi::STREAM_PIPE_STREAMING) != 0u;

        const volatile uint32_t* xy_ptr = reinterpret_cast<const volatile uint32_t*>(noc_xy_ptr);
        uint32_t dslab = static_cast<uint32_t>(st.desc.dram_src_base);
        const uint32_t rstep = is_krow ? st.pipe.krow_row_bytes : st.desc.dram_recv_stride;
        for (uint32_t r = 0; r < num_recv; ++r) {
            const uint32_t rx = xy_ptr[2u * r];
            const uint32_t ry = xy_ptr[2u * r + 1u];
            st.desc.recv_noc_xy[r] = static_cast<uint16_t>((ry << abi::NOC_COORD_BITS) | rx);
            const volatile uint32_t* sslot =
                reinterpret_cast<const volatile uint32_t*>(local_sent_base + (r << credit_slot_shift));
            st.pipe.sent_units[r] = sslot[0];
            st.pipe.wr_off[r] = sslot[1];
            st.pipe.blocks_done[r] = 0u;
            st.pipe.blk_off_16[r] = 0u;
            const uint16_t cb = is_streaming ? src->recv_noc_xy[r] : 0u;
            st.pipe.cur_blk[r] = cb;
            st.pipe.dram_pos[r] = (cb != 0u) ? (dslab + cb * blk) : dslab;
            dslab += rstep;
        }

        uint32_t mc = 1u;
        uint32_t eff_chunk = 0u;
        bool krow_contig = false;
        if (is_krow) {
            const uint32_t rbytes = st.pipe.krow_row_bytes;
            if (!is_streaming && num_recv >= 1u && rbytes > 0u && rbytes <= NOC_MAX_BURST_SIZE && blk >= rbytes) {
                const uint32_t rows_per_block = blk / rbytes;
                const uint32_t blk_rem = blk % rbytes;
                const uint32_t row_bytes = st.desc.dram_recv_stride;
                bool same_wr = true;
                for (uint32_t r = 1u; r < num_recv; ++r) {
                    if (st.pipe.wr_off[r] != st.pipe.wr_off[0]) {
                        same_wr = false;
                        break;
                    }
                }
                if (blk_rem == 0u && rows_per_block > 0u && rows_per_block <= 0xFFFFu &&
                    row_bytes == num_recv * rbytes && same_wr) {
                    krow_contig = true;
                    st.stream_mode = STREAM_MODE_PIPE_KROW;
                    compute_krow_plan(
                        l1::BOUNCE_BUFFER_SIZE / 2u,
                        row_bytes,
                        rows_per_block,
                        rbytes,
                        num_recv,
                        st.pipe.krow_plan[0].rows,
                        st.pipe.krow_plan[0].recv,
                        st.pipe.krow_plan_chunk_bytes[0],
                        st.pipe.krow_plan_boff_step[0]);
                    compute_krow_plan(
                        abi::CHUNK_SIZE,
                        row_bytes,
                        rows_per_block,
                        rbytes,
                        num_recv,
                        st.pipe.krow_plan[1].rows,
                        st.pipe.krow_plan[1].recv,
                        st.pipe.krow_plan_chunk_bytes[1],
                        st.pipe.krow_plan_boff_step[1]);
                    const uint8_t sole_cap = (raw_cap == 0u)
                                                 ? compute_auto_dma_cap(st.pipe.krow_plan_chunk_bytes[0], true)
                                                 : st.dma_read_cap;
                    const uint8_t shared_cap = (raw_cap == 0u)
                                                   ? compute_auto_dma_cap(st.pipe.krow_plan_chunk_bytes[1], false)
                                                   : st.dma_read_cap;
                    st.pipe.krow_plan[0].dma_cap = sole_cap;
                    st.pipe.krow_plan[1].dma_cap = shared_cap;
                    // Start active plan on sole (48 KB); accept_pipe_krow switches plans at a block start.
                    st.pipe.krow_rows_per_block = static_cast<uint16_t>(rows_per_block);
                    st.pipe.krow_chunk_rows = st.pipe.krow_plan[0].rows;
                    st.pipe.krow_chunk_recv = st.pipe.krow_plan[0].recv;
                    st.pipe.krow_block = 0u;
                    st.pipe.krow_row = 0u;
                    st.pipe.krow_recv = 0u;
                    st.pipe.krow_active_plan = 0u;
                    st.pipe.krow_dram_pos = static_cast<uint32_t>(st.desc.dram_src_base);
                    st.pipe.krow_chunk_bytes = st.pipe.krow_plan_chunk_bytes[0];
                    st.pipe.krow_boff_step = st.pipe.krow_plan_boff_step[0];
                    st.pipe.krow_boff = 0u;
                    st.pipe.krow_free_units = 0u;
                    st.pipe.krow_reserved_units = 0u;
                    st.dma_read_cap = sole_cap;
                    eff_chunk = st.pipe.krow_plan_chunk_bytes[0];
                }
            }
        }
        constexpr uint32_t pipe_max_chunk = l1::BOUNCE_BUFFER_SIZE / 3u;
        if (!is_krow && blk <= pipe_max_chunk) {
            mc = 0u;
            for (uint32_t rem = pipe_max_chunk; rem >= blk; rem -= blk) {
                ++mc;
            }
            if (st.desc.max_coalesce != 0u && mc > st.desc.max_coalesce) {
                mc = st.desc.max_coalesce;
            }
            if (mc == 0u) {
                mc = 1u;
            }
            const uint32_t cap_blocks =
                (st.desc.total_blocks > 0u && st.desc.total_blocks < mc) ? st.desc.total_blocks : mc;
            eff_chunk = cap_blocks * blk;
        } else if (!krow_contig) {
            const uint32_t unit = is_krow ? st.pipe.krow_row_bytes : blk;
            if (unit <= abi::CHUNK_SIZE) {
                eff_chunk = unit;
            } else {
                const uint32_t n_sub = (unit + abi::CHUNK_SIZE - 1u) / abi::CHUNK_SIZE;
                eff_chunk = (unit + n_sub - 1u) / n_sub;
            }
        }
        st.desc.max_coalesce = static_cast<uint16_t>(mc);
        if (!krow_contig && raw_cap == 0u && eff_chunk > 0u) {
            st.dma_read_cap = compute_auto_dma_cap(eff_chunk, false);
        }
        st.pipe.next_r = 0u;
        st.pipe.done_recv = 0u;
        st.pipe.sub_state = (applied_entry == blk) ? PIPE_SUB_RUN : PIPE_SUB_RESIZE;
        return;
    }
    refuse_stream(st, slot, abi::STREAM_REFUSED_FLAGS);
}

// Shared KRowMajor all-receiver credit watermark refresh (only scans all receivers when krow_free_units runs dry).
__attribute__((noinline, optimize("Os"))) bool krow_refresh_space(StreamState& st, uint32_t need_u) {
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t sent_delta = st.pipe.krow_reserved_units;
    uint32_t min_avail = ring_u;
    for (uint32_t r = 0u; r < nrecv; ++r) {
        const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
        const uint32_t out_u = (st.pipe.sent_units[r] + sent_delta) - acked;
        const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
        if (avail_u < min_avail) {
            min_avail = avail_u;
        }
    }
    st.pipe.krow_free_units = min_avail;
    return min_avail >= need_u;
}

__attribute__((noinline, optimize("Os"))) bool pipe_carve_ready(uint32_t slot) {
    const Client& client = clients[slot];
    StreamState& st = streams[slot];
    const uint32_t nrecv = st.desc.num_receivers;
    const uint32_t ack_base = st.ack_base;
    if (st.pipe.sub_state == PIPE_SUB_WAIT_SIG) {
        if (client.inflight != 0u) {
            return false;
        }
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t*>(st.desc.recv_sent_l1_addr);
        return static_cast<int32_t>(cur - st.desc.block_bytes) >= 0;
    }
    if (st.pipe.sub_state == PIPE_SUB_DRAIN) {
        if (client.inflight != 0u) {
            return false;
        }
        for (uint32_t r = 0; r < nrecv; ++r) {
            const uint32_t sent =
                *reinterpret_cast<const volatile uint32_t*>(st.pipe.local_sent_base + (r << credit_slot_shift));
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
            if (acked != sent) {
                return false;
            }
        }
        return true;
    }
    if (st.pipe.sub_state == PIPE_SUB_RESIZE) {
        return client.inflight == 0u;
    }
    if (st.pipe.sub_state == PIPE_SUB_REFUSED) {
        return false;
    }
    const uint32_t total = st.desc.total_blocks;
    if (total == 0u) {
        return client.inflight == 0u;
    }
    const uint32_t ring_u = st.pipe.ring_units;
    const uint32_t blk = st.desc.block_bytes;
    const uint32_t blk_u = st.pipe.blk_units;
    const uint32_t gap_u = st.pipe.gap_units;
    const uint32_t usable = st.pipe.usable_bytes;
    if (st.stream_mode == STREAM_MODE_PIPE_KROW) {
        if (st.pipe.krow_block >= total) {
            return false;
        }
        if (st.pipe.krow_row != 0u || st.pipe.krow_recv != 0u) {
            return true;
        }
        const uint32_t need_u = blk_u + ((st.pipe.wr_off[0] + blk == usable) ? gap_u : 0u);
        return (st.pipe.krow_free_units >= need_u) || krow_refresh_space(st, need_u);
    }
    uint32_t r = st.pipe.next_r;
    for (uint32_t tries = 0; tries < nrecv; ++tries) {
        if (st.pipe.blocks_done[r] < total) {
            if (st.pipe.blk_off_16[r] != 0u) {
                st.pipe.next_r = static_cast<uint8_t>(r);
                return true;
            }
            const uint32_t acked = *reinterpret_cast<const volatile uint32_t*>(ack_base + (r << credit_slot_shift));
            const uint32_t out_u = st.pipe.sent_units[r] - acked;
            const uint32_t avail_u = (out_u >= ring_u) ? 0u : (ring_u - out_u);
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
