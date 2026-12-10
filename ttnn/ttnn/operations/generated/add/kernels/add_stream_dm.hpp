// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The stream's reader (regimes interleaved_stream and number_operand; kernel reader_a / reader_b, or the one reader of
// both rings): explicit-sync polled reads, with the fixed cost before the first read and the cost of each read
// cut down.
//
// The hart's entries go out in groups of up to G (the NEO's handshake quantum) of one ring counter, in the order the
// NEOs take them: round q, the q-th group of each of the hart's NEOs r, r+R, ... (counter m = NEO r + mR; a NEO's last
// group may be short; the first NEO without a q-th group ends the run). Every read of group k is tagged with user
// transaction id trid0 + k % T, one id per group in flight (WG <= T). Each pass of the loop posts, in order, every
// group whose id has no read outstanding, then issues the next groups while the window has room and the group's counter
// has room for its unposted entries and the group. Nothing blocks on one counter while another's group has landed.
//
// What differs from a reader written with DataflowBuffer and the Noc API, and why:
// - No DataflowBuffer object. Its constructor (dfb_ensure_ready) makes five uncached loads, waiting for the ring's
//   producers, i.e. this kernel's own harts, whose firmware set up and published their tile counters before
//   kernel_main, and for DM0's ISR, which serves implicit-sync rings only; the stream's rings are explicit sync. The
//   producer reads its ring's geometry from g_dfb_interface (cached, local) and posts on its tile counters itself
//   (overlay::fast_llk_intf_inc_posted, what DataflowBuffer::push_back does for an explicit-sync ring); the NEO's own
//   constructor still waits for the producers' signals before it reads a counter.
//   DataflowBuffer has no form that skips dfb_ensure_ready for a producer whose counters its own firmware set up.
// - No accessor read of the Noc API per page (a trid write and a wait on the id's free transactions, which on Quasar
//   number 65,535 and here at most 2 G are outstanding; seven command-buffer writes; the issued-reads counter in L1):
//   here the request VC, response VC and length are written once, the id once per group, and a read is the page's
//   node, its address, the slot and the issue (ncrisc_noc_read_set_state / _with_state). The slot is a cursor stepped
//   by the ring's stride and wrapped at the counter's limit, not a modulo by the depth.
//   Noc::async_read has no stateful form (fixed length and VCs, a trid per group).
// Kept: the free-space read before every group (skipping it while a counter's taken entries fit its capacity is no
// faster).
//
// The hart's first group goes out straight from the top, before the counters' ids are
// loaded, the loop is entered or the free space is read (the rings are empty at the kernel's start and a counter holds
// at least 2 G entries, entries_per_neo()). On this part a DM kernel runs its code cold from L1, so every instruction
// before the first DRAM read is on the call's critical path, and every one after it overlaps the read. Only the first
// group goes out this way: the first tile is what the NEO waits for, and a second read issued with it shares its
// landing. For the same reason the tile range is derived from the cluster's coordinates (add_reader.cpp,
// derive_start) where it can be, instead of loaded from two uncached runtime args.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"

namespace add_stream {

inline uint32_t noc_l1(uint32_t addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    if (addr >= MEM_L1_UNCACHED_BASE) {
        addr -= MEM_L1_UNCACHED_BASE;  // the NoC addresses the cached view of L1
    }
#endif
    return addr;
}

// One tile counter of a ring this hart fills: its slots (NoC view of L1), its next slot, its ids.
struct Counter {
    uint32_t cur = 0;
    uint32_t base = 0;
    uint32_t lim = 0;
    uint8_t tensix = 0;
    uint8_t tc = 0;

    void load(const LocalDFBInterface& ring, uint32_t m) {
        const DFBTCSlot& s = ring.tc_slots[m];
        base = noc_l1(s.base_addr);
        cur = base;
        lim = base + (s.limit - s.base_addr);
        tensix = dfb::get_tensix_id(s.packed_tile_counter);
        tc = dfb::get_counter_id(s.packed_tile_counter);
    }
    uint32_t next(uint32_t stride) {
        const uint32_t slot = cur;
        cur += stride;
        if (cur >= lim) {
            cur = base;
        }
        return slot;
    }
    uint32_t free_space() const { return static_cast<uint32_t>(overlay::fast_llk_intf_get_free_space(tensix, tc)); }
    void post(uint32_t n) const { overlay::fast_llk_intf_inc_posted(tensix, tc, n); }
};

// One read of a page into a slot; the command buffer's VCs and length are set (read_state()).
template <class Acc>
inline __attribute__((always_inline)) void read_page(uint8_t noc, const Acc& acc, uint32_t page, uint32_t slot) {
    const uint64_t src = acc.get_noc_addr(page, 0, noc);
    ncrisc_noc_read_set_state<noc_mode, false, false>(noc, read_cmd_buf, src);
    ncrisc_noc_read_with_state<noc_mode, false, true>(noc, read_cmd_buf, static_cast<uint32_t>(src), slot);
}

inline void read_state(uint32_t bytes) {
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8,
                                         NOC_UNICAST_WRITE_VC);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8,
                                         NOC_OVERLAY_RD_RESP_VC);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8,
                                         bytes);
}

// Hart r of R fills its counters of ring_a (and ring_b with `both`, the same pages of acc_b into the same slots of
// ring_b) with the cluster's tiles start_id + i * page_stride, i < num_tiles; NEO t takes tiles t, t + C, ...
template <uint32_t R, uint32_t C, uint32_t G, uint32_t WG, uint32_t T, uint32_t page_stride, bool both, class AccA,
          class AccB>
inline void stream_read(uint8_t noc, uint32_t ring_a, uint32_t ring_b, const AccA& acc_a, const AccB& acc_b,
                        uint32_t num_tiles, uint32_t start_id, uint32_t trid0, uint32_t r) {
    constexpr uint32_t TCS = C / R;
    static_assert(C % R == 0, "R divides C");
    static_assert(WG >= 1 && WG <= 32, "read_window");
    static_assert(T >= 1 && T <= 8, "read_trids: the user transaction ids are 0 .. 7");
    static_assert(WG <= T, "polled reads: one transaction id per group in flight");
    const LocalDFBInterface& ia = g_dfb_interface[ring_a];
    const uint32_t bytes = ia.entry_size << cb_addr_shift;
    const uint32_t stride = ia.stride_size << cb_addr_shift;
    uint32_t unposted[TCS] = {};
    uint8_t sizes[WG];
    uint32_t issued = 0, posted = 0, gq = 0, gm = 0;
    bool done = false;
    // The first group, group 0 of counter 0 (NEO r's tiles r, r + C, ...), straight from the top: the rings are empty
    // (the firmware sets up the tile counters of each program) and a counter holds at least two groups, so it fits
    // without reading the free space, into the counter's first slots.
    read_state(bytes);
    {
        const uint32_t n = num_tiles / C + (r < num_tiles % C ? 1u : 0u);
        if (n == 0) {
            done = true;  // the first NEO without a group ends the run, as in the loop below
        } else {
            const uint32_t g = n < G ? n : G;
            noc_async_read_set_trid(trid0, noc);
            const uint32_t slot_a = noc_l1(ia.tc_slots[0].base_addr);
            [[maybe_unused]] uint32_t slot_b = 0;
            if constexpr (both) {
                slot_b = noc_l1(g_dfb_interface[ring_b].tc_slots[0].base_addr);
            }
            for (uint32_t e = 0; e < g; ++e) {
                const uint32_t page = start_id + (r + e * C) * page_stride;
                read_page(noc, acc_a, page, slot_a + e * stride);
                if constexpr (both) {
                    read_page(noc, acc_b, page, slot_b + e * stride);
                }
            }
            while (!noc_cmd_buf_ready(noc, read_cmd_buf)) {
            }  // as in the loop below (compiles to nothing on Quasar)
            unposted[0] = g;
            sizes[0] = static_cast<uint8_t>(g);
            issued = 1;
            if (++gm == TCS) {
                gm = 0;
                ++gq;
            }
        }
    }
    Counter ca[TCS];
    Counter cb[both ? TCS : 1];
    for (uint32_t m = 0; m < TCS; ++m) {
        ca[m].load(ia, m);
        if constexpr (both) {
            cb[m].load(g_dfb_interface[ring_b], m);
        }
    }
    ca[0].cur += unposted[0] * stride;  // past the first group's slots (no wrap: the counter holds 2 G at least)
    if constexpr (both) {
        cb[0].cur += unposted[0] * stride;
    }
#if defined(ADD_REV_RING)
    // The reversed rings: this hart is the ring's declared consumer, and the NEO's pack
    // firmware reset and sized the counters it posts on. Before its first post it waits for the NEO's published
    // producer signal, while the first group is in flight.
    // Only the ring's producer-signal bytes (the signal region's offset, the ring's expected mask, each producer's
    // byte), not dfb_ensure_ready's ISR gate (it serves implicit-sync rings; these are explicit).
    {
        const uintptr_t cfg = g_dfb_config_base_addr;
        const uint32_t sig = *dfb_l1_uncached_u32_ptr(cfg + offsetof(dfb_global_header_t, dfb_signal_region_off));
        constexpr uint32_t kStride = ::dfb::MAX_PRODUCERS_PER_DFB;
        constexpr uint32_t kExpected = static_cast<uint32_t>(::dfb::NUM_DFBS) * kStride;
        for (uint32_t ring : {ring_a, ring_b}) {
            uint32_t left = *dfb_l1_uncached_u32_ptr(cfg + sig + kExpected + ring * sizeof(uint32_t));
            while (left != 0) {
                const uint32_t bit = __builtin_ctz(left);
                if (*dfb_l1_uncached_byte_ptr(cfg + sig + ring * kStride + bit) != 0) {
                    left &= left - 1;
                }
            }
            if constexpr (!both) {
                break;
            }
        }
    }
#endif
    while (true) {
        while (posted < issued && ncrisc_noc_read_with_transaction_id_flushed(noc, trid0 + posted % T)) {
            const uint32_t g = sizes[posted % WG];
            const uint32_t m = posted % TCS;
            ca[m].post(g);
            if constexpr (both) {
                cb[m].post(g);
            }
            unposted[m] -= g;
            ++posted;
        }
        while (!done && issued - posted < WG) {
            const uint32_t t = r + gm * R;
            const uint32_t n = num_tiles / C + (t < num_tiles % C ? 1u : 0u);
            if (n <= gq * G) {
                done = true;
                break;
            }
            const uint32_t g = n - gq * G < G ? n - gq * G : G;
            uint32_t room = ca[gm].free_space();
            if constexpr (both) {
                // the NEO may release a's entry before b's: a slot is reused only where both counters have room
                const uint32_t room_b = cb[gm].free_space();
                room = room_b < room ? room_b : room;
            }
            if (room < unposted[gm] + g) {
                break;
            }
            noc_async_read_set_trid(trid0 + issued % T, noc);
            for (uint32_t e = 0; e < g; ++e) {
                const uint32_t page = start_id + (t + (gq * G + e) * C) * page_stride;
                read_page(noc, acc_a, page, ca[gm].next(stride));
                if constexpr (both) {
                    read_page(noc, acc_b, page, cb[gm].next(stride));
                }
            }
            while (!noc_cmd_buf_ready(noc, read_cmd_buf)) {
            }  // the issue reached the NIU before its id's count is read (as the barrier orders it; on Quasar a
               // command buffer stalls the hart until ready, and this compiles to nothing)
            unposted[gm] += g;
            sizes[issued % WG] = g;
            ++issued;
            if (++gm == TCS) {
                gm = 0;
                ++gq;
            }
        }
        if (done && posted == issued) {
            break;
        }
    }
}

}  // namespace add_stream
