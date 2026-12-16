// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// DRISC service gate/up weight streaming (svc_gu):
//   Option 1 — Unified CMD_STREAM (loads[] + contiguous scatter, shared 96 KB BounceArena, descriptor dma_read_cap).
//   Lead core posts 1 CMD_STREAM + 64B StreamDesc + loads[] per seat per call;
//   every receiver pushes cumulative (call_base + *grant) via 4B posted NoC0 write to DRISC L1.
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"

namespace gate_up_svc {
constexpr uint32_t cmd_trid = 15;  // x forwarding uses 1.., weight reads 8..
constexpr uint32_t cmd_stream_tag = 3u << 12;
constexpr uint32_t abi_max_recv = 8;
constexpr uint32_t abi_max_loads = 32;  // matches drisc_service::abi::STREAM_MAX_LOADS
constexpr uint32_t default_dma_cap = 3u;  // MoE posts 3 in StreamDesc::dma_read_cap (byte 63)
}  // namespace gate_up_svc

struct GateUpSvcReads {
    uint32_t base = 0, chunk = 0, blk = 0, per_e = 0, land = 0, n_load = 0;
    uint32_t total = 0;
    uint64_t q_noc = 0, bell_noc = 0, desc_noc = 0, loads_noc = 0, ack_noc = 0;
    uint32_t desc_l1 = 0, loads_l1 = 0, staging = 0;
    uint32_t call_base = 0, sent_grant = 0, grant_push_idx = 0;
    volatile tt_l1_ptr uint32_t* grant = nullptr;
    volatile tt_l1_ptr uint32_t* data = nullptr;
    const volatile tt_l1_ptr uint32_t* loads = nullptr;

    inline void push_grant_if_needed() {
        const uint32_t raw_g = *grant;
        const uint32_t g = (raw_g < total) ? raw_g : total;
        if (g > sent_grant) {
            sent_grant = g;
            const uint32_t slot_addr = staging + 256u + ((grant_push_idx++ & 3u) << 4);
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
            *p = call_base + g;
            (void)*p;
            asm volatile("fence" ::: "memory");
            noc_async_write_one_packet_with_trid</*update_counter=*/true, /*posted=*/true>(
                slot_addr, ack_noc, 4, gate_up_svc::cmd_trid, write_reg_cmd_buf, noc_index);
        }
    }

    void init(
        uint32_t a0,
        uint32_t svc_at,
        uint32_t blk_bytes,
        uint32_t per_e_,
        uint32_t n_load_,
        const volatile tt_l1_ptr uint32_t* list,  // [n_load, loads...]
        volatile tt_l1_ptr uint32_t* grant_,
        volatile tt_l1_ptr uint32_t* data_) {
        base = moe_block_args::arg(a0) + moe_block_args::arg(a0 + 2);
        chunk = moe_block_args::arg(a0 + 3);
        land = moe_block_args::arg(a0 + 4);
        blk = blk_bytes;
        per_e = per_e_;
        n_load = n_load_;
        loads = list + 1;
        grant = grant_;
        data = data_;
        total = n_load * per_e;

        const uint32_t sx = moe_block_args::arg(svc_at);
        const uint32_t sy = moe_block_args::arg(svc_at + 1);
        q_noc = get_noc_addr(sx, sy, moe_block_args::arg(svc_at + 2));
        bell_noc = get_noc_addr(sx, sy, moe_block_args::arg(svc_at + 3));
        desc_l1 = moe_block_args::arg(svc_at + 4);
        desc_noc = get_noc_addr(sx, sy, desc_l1);
        staging = moe_block_args::arg(svc_at + 8);
        if constexpr (flat_options::schedule_scratch_bytes >= 1024u) {
            // Page 1 of this core's NCRISC scratch holds [loads, ids..., entries, x...].
            // Page 2 is private until finish() drains all writes. Only call_base and seq persist.
            constexpr uint32_t mailbox_words = 2 + flat_options::max_experts + schedule_page::kMaxEntries;
            static_assert(sizeof(uint32_t) * mailbox_words <= flat_options::schedule_scratch_bytes);
            static_assert(320u <= flat_options::schedule_scratch_bytes);
            staging = reinterpret_cast<uint32_t>(list) + flat_options::schedule_scratch_bytes;
        }
        invalidate_l1_cache();

        if (total == 0) {
            return;
        }

        const uint32_t n_recv = moe_block_args::arg(svc_at + 9);
        const uint32_t fan = moe_block_args::arg(svc_at + 10 + gate_up_svc::abi_max_recv);
        loads_l1 = moe_block_args::arg(svc_at + 11 + gate_up_svc::abi_max_recv);
        loads_noc = get_noc_addr(sx, sy, loads_l1);
        ack_noc = get_noc_addr(sx, sy, moe_block_args::arg(svc_at + 12 + gate_up_svc::abi_max_recv));
        const uint32_t persist_addr = moe_block_args::arg(svc_at + 13 + gate_up_svc::abi_max_recv);
        const uint32_t dma_cap = moe_block_args::arg(svc_at + 15 + gate_up_svc::abi_max_recv);

        // Per-SvcSeats monotonic state in its dedicated 64B L1 page (zeroed at attach alongside DRISC stream_ack=0):
        //   persist[0] = call_base (advances by total on every receiver in lockstep; wraps cleanly mod 2^32)
        //   persist[1] = seq       (advances by 1 on the lead core, matching DRISC doorbell)
        volatile tt_l1_ptr uint32_t* persist = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(persist_addr);
        call_base = persist[0];
        persist[0] = call_base + total;
        (void)persist[0];

        if (n_recv != 0) {
            post_cmd_stream(svc_at, n_recv, fan, dma_cap, persist);
        }
        push_grant_if_needed();
    }

    void post_cmd_stream(
        uint32_t svc_at,
        uint32_t n_recv,
        uint32_t fan,
        uint32_t dma_cap,
        volatile tt_l1_ptr uint32_t* persist) {
        const uint32_t seq = persist[1];
        persist[1] = seq + 1u;
        (void)persist[1];

        // Guard against silent Tensix staging / DRISC L1 loads[] overflow and zero-load ABI violations.
        ASSERT(n_load > 0 && per_e > 0);
        ASSERT(n_load <= 2u * gate_up_svc::abi_max_loads);
        constexpr uint32_t ring = flat_options::gate_up_weight_ring_blocks;
        constexpr bool stream_ring = ring % flat_options::gate_up_blocks_per_expert != 0;
        const bool packed = n_load > gate_up_svc::abi_max_loads;
        ASSERT(n_recv <= gate_up_svc::abi_max_recv);

        // 1. 64B StreamDesc at staging + 0
        volatile tt_l1_ptr uint32_t* sd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging);
        sd[0] = base;                              // dram_src_base lo
        sd[1] = 0u;                                // dram_src_base hi
        sd[2] = chunk;                             // dram_recv_stride = chunk_stride
        sd[3] = loads_l1;                          // dram_layer_blocks = loads_l1_addr
        sd[4] = land;                              // recv_l1_base
        sd[5] = reinterpret_cast<uint32_t>(data);  // recv_sent_l1_addr = DATA sem
        sd[6] = blk;                               // block_bytes
        sd[7] = 0u;                                // window_blocks = 0 -> direct cumulative GRANT mode
        sd[8] = total;                             // total_blocks
        sd[9] = n_recv | (stream_ring ? ring << 16 : 0u);
        volatile tt_l1_ptr uint16_t* xy16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging + 40u);
        for (uint32_t r = 0; r < gate_up_svc::abi_max_recv; ++r) {
            xy16[r] = r < n_recv ? static_cast<uint16_t>(moe_block_args::arg(svc_at + 10 + r)) : 0u;
        }
        sd[14] = (per_e & 0xFFFFu) | ((n_load & 0xFFFFu) << 16);
        // ABI STREAM_OPT_MOE_RING and STREAM_OPT_MOE_PACKED.
        const uint32_t opts = (stream_ring ? 2u : 0u) | (packed ? 4u : 0u);
        sd[15] = (fan & 0xFFu) | (opts << 16) | ((dma_cap & 0xFFu) << 24);

        // 2. 24B KernelCommand (CMD_STREAM) at staging + 64 + (q_off & 15) so src % 16 == dst % 16 on Blackhole NoC.
        const uint32_t desc_slot_off = (seq & 3u) * 64u;
        const uint32_t q_off = (seq & 7u) * 24u;
        const uint32_t kc_l1 = staging + 64u + (q_off & 15u);
        volatile tt_l1_ptr uint32_t* kc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(kc_l1);
        kc[0] = desc_l1 + desc_slot_off;            // src_addr lo = StreamDesc L1 addr
        kc[1] = 0u;                                 // src_addr hi
        kc[2] = call_base;                          // dst_addr lo = init_seq
        kc[3] = 0u;                                 // dst_addr hi
        kc[4] = 0u;                                 // size = 0
        kc[5] = gate_up_svc::cmd_stream_tag << 16;  // src_noc_xy=0 | (CMD_STREAM<<12)<<16

        // 3. Copy loads[0..n_load-1] to 16B-aligned staging + 96 (kc_l1 + 24 <= 96 always).
        volatile tt_l1_ptr uint32_t* ld = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(staging + 96u);
        const uint32_t words = packed ? (n_load + 1u) / 2u : n_load;
        if (packed) {
            for (uint32_t i = 0; i < n_load; i += 2) {
                const uint32_t high = i + 1u < n_load ? loads[i + 1u] << 16 : 0u;
                ld[i / 2u] = (loads[i] & 0xffffu) | high;
            }
        } else {
            for (uint32_t i = 0; i < n_load; ++i) {
                ld[i] = loads[i];
            }
        }
        (void)ld[0];
        asm volatile("fence" ::: "memory");

        const uint32_t loads_bytes = ((words * 4u) + 15u) & ~15u;
        // Publish all three pieces before ringing the doorbell. This runs
        // before X forwarding starts, so no pipelined X writes need draining.
        noc_async_write_one_packet(staging + 96u, loads_noc, loads_bytes);
        noc_async_write_one_packet(staging, desc_noc + desc_slot_off, 64u);
        noc_async_write_one_packet(kc_l1, q_noc + q_off, 24u);
        noc_async_write_barrier();
        noc_inline_dw_write(bell_noc, seq + 1u);
    }

    bool step() {
        push_grant_if_needed();
        return *data >= total;
    }

    void finish() {
        noc_async_write_set_trid(0);
        noc_async_posted_writes_flushed();
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
};
