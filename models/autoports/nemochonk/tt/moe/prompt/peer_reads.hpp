// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prompt_rows.hpp"

// Split the activation reads between the two dedicated NoCs. The writer
// remains the sole producer of CB0. It lends the weight reader a subset
// of the bank stripes only between reserve and push. Both use the same
// CB24 per-source counters, CB16 producer ring and bank-indexed offsets.
namespace peer_reads {
static_assert(NEMO_PEER_READS == 1 || NEMO_PEER_READS == 2);
constexpr bool tagged = NEMO_PEER_READS == 2;
#ifdef NEMO_PEER_LOW
// The low plane has one producer for the entire worker lifetime.
// Both movers use the same logical bank and lane order.
static_assert(tagged && NEMO_PEER_LOW > 0 && NEMO_PEER_LOW <= 0xffffff && NEMO_LANE_REUSE == 96);
inline bool writer_low(uint32_t bank, uint32_t lane) { return (NEMO_PEER_LOW >> (3 * bank + lane)) & 1; }
#endif
constexpr uint32_t width = get_compile_time_arg_val(0);
constexpr uint32_t stripe = width / 8 * 2048;
constexpr uint32_t slots = 196608 / stripe;
static_assert(noc_mode == DM_DEDICATED_NOC && MOE_LANES == 3 && MOE_GROUP == 32 && MOE_AHEAD == 8);
static_assert(MOE_PAYLOAD && NEMO_LANE_REUSE && NEMO_LANE_PLAN == 3 && NEMO_PREFER_LANE == 4);
static_assert(get_compile_time_arg_val(1) == prompt_rows::groups && get_compile_time_arg_val(2) == prompt_rows::local);
static_assert((width == 24 && slots == 32) || (width == 32 && slots == 24));
static_assert(!MOE_ASSEMBLE_UP && !MOE_PAIRS && !MOE_LATENT_PUSH && !MOE_DEFER_SCATTER && !NEMO_TIMING_MASK);

// CB31 contains at most 592 record offsets, 592 links and 512 heads.
// Its last 128 bytes hold two local semaphores and the immutable peer
// list. Only the writer touches the list before semaphore 2.
constexpr uint32_t offset = 8192 - 128;
static_assert((2 * 592 + 512) * sizeof(uint32_t) <= offset);
inline auto mailbox() { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(31) + offset); }
inline auto request() { return mailbox(); }
inline auto complete() { return mailbox() + 4; }
inline uint32_t assigned() { return mailbox()[8]; }

inline void init(uint32_t tiles) {
    noc_semaphore_set(request(), 0);
    noc_semaphore_set(complete(), 0);
    mailbox()[8] = get_arg_val<uint32_t>(34);
    mailbox()[9] = tiles;
    for (uint32_t c = 0; c < 8; ++c) {
        mailbox()[12 + c] = get_arg_val<uint32_t>(4 + c);
    }
}

// Publish both the reservation and its address with one monotone word.
// The next request cannot overwrite it before the reader acknowledges
// this group and the writer hands the completed CB0 slot to UNPACK.
constexpr uint32_t unit = 1u << 21;
static_assert(MEM_L1_BASE + MEM_L1_SIZE <= unit && 592u < (1u << 11));
inline void reserve(uint32_t g) {
    cb_reserve_back(0, width);
    noc_semaphore_set(request(), (g + 1) * unit + get_write_ptr(0));
}

#ifdef NEMO_GATHER_WINDOW
// The two outstanding grants may coalesce into one store observed by
// NCRISC. Both carry the same physical CB0 base. Each RISC supplies
// the offset for the group it is actually gathering.
static_assert(tagged && prompt_rows::local == 4096 && NEMO_LANE_REUSE == 96);
static_assert(NEMO_GATHER_WINDOW == 2 || (NEMO_GATHER_WINDOW == 3 && width == 32));
constexpr uint32_t inputs = 96 / width;
constexpr uint32_t input_offset(uint32_t g) { return g % inputs * width * 2048; }
constexpr uint32_t tag(uint32_t g) { return 1 + (g & 1); }

template <uint32_t cb, uint32_t pages>
inline void reserve_pair(uint32_t g) {
    if (!g) {
        cb_reserve_back(cb, pages);
    } else {
        // The older, as yet unpublished group occupies one slot. Probe
        // both slots across wrap without advancing either CB pointer.
        while (!cb_pages_reservable_at_back(cb, 2 * pages)) {
            invalidate_l1_cache();
        }
    }
}
#endif

template <bool reader>
inline void issue(uint32_t order, uint32_t g, uint32_t base, uint32_t dst) {
    const uint32_t src = base + (g % slots) * stripe;
#ifdef NEMO_TOP_FACES
    static_assert(get_compile_time_arg_val(2) == 4096 && NEMO_PEER_READS == 2);
    // CB31 is immutable from the semaphore-2 handoff to the final read.
    // Both movers see the same permuted group at CB20[order[g]].
    const auto order_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(31));
    const auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const bool half = records[order_ptr[g] + 1] <= 16;
#endif
#ifdef NEMO_LANE_TILER
    if constexpr (width == 24) {
        // One lane tiler advertises all eight W2 stripes in counter 0.
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24)), g + 1);
    }
#endif
#ifdef NEMO_READY_FIRST
    static_assert(tagged && prompt_rows::local == 4096 && NEMO_LANE_REUSE == 96);
    // Each monotone counter has a single producer. An observed release
    // remains valid while later producers publish their own stripes.
    // Rebuild the pending list with a stop bit on each pass, including
    // bank zero. No CB can advance until the original barriers complete.
    while (order > 1) {
        uint32_t pending = 1;
        invalidate_l1_cache();
        for (; order > 1; order >>= 3) {
            const uint32_t c = order & 7;
            const auto count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + c * 16);
            if (*count < g + 1) {
                pending = (pending << 3) | c;
                continue;
            }
            const uint32_t xy = reader ? mailbox()[12 + c] : get_arg_val<uint32_t>(4 + c);
            noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, src), dst + c * stripe, stripe);
        }
        order = pending;
    }
#else
    // The stop bit preserves every zero bank, including a final one.
    for (; order > 1; order >>= 3) {
        const uint32_t c = order & 7;
        const uint32_t xy = reader ? mailbox()[12 + c] : get_arg_val<uint32_t>(4 + c);
#ifdef NEMO_LANE_TILER
        if constexpr (width == 32) {
            auto count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + c * 16);
            noc_semaphore_wait_min(count, g + 1);
        }
#else
        auto count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + c * 16);
        noc_semaphore_wait_min(count, g + 1);
#endif
#ifdef NEMO_TOP_FACES
        if (half) {
            // Retain every 2048-byte tile stride. UNPACK consumes the
            // two upper faces only. No lower face can reach a live row.
            const auto origin = get_noc_addr(xy >> 16, xy & 65535, src);
            for (uint32_t off = 0; off < stripe; off += 2048) {
                noc_async_read_one_packet(origin + off, dst + c * stripe + off, 1024);
            }
            continue;
        }
#endif
        noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, src), dst + c * stripe, stripe);
    }
#endif
}

#ifdef NEMO_EARLY_GATHER
// Try only sources already released into the producer ring. The
// pending order retains a stop bit even when bank zero is last.
inline uint32_t begin(uint32_t order, uint32_t g, uint32_t base, uint32_t dst) {
    static_assert(tagged && prompt_rows::local == 4096 && NEMO_LANE_REUSE == 96);
    const uint32_t src = base + (g % slots) * stripe;
    uint32_t pending = 1;
    invalidate_l1_cache();
    for (; order > 1; order >>= 3) {
        const uint32_t c = order & 7;
        const auto count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + c * 16);
        if (*count < g + 1) {
            pending = (pending << 3) | c;
        } else {
            const auto xy = get_arg_val<uint32_t>(4 + c);
            noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, src), dst + c * stripe, stripe);
        }
    }
    return pending;
}
#endif

template <typename Stalls>
inline void assist(uint32_t order, uint32_t g, Stalls& waits) {
    noc_semaphore_wait_min(request(), (g + 1) * unit);
#ifdef NEMO_GATHER_WINDOW
    const uint32_t dst = (*request() & (unit - 1)) + input_offset(g);
#else
    const uint32_t dst = *request() & (unit - 1);
#endif
    waits.charge(3);
    if constexpr (tagged) {
        noc_async_read_set_trid(1);
    }
#ifdef NEMO_PEER_SHIFT
    static_assert(tagged && NEMO_EXPERT_VC && 1 <= NEMO_PEER_SHIFT && NEMO_PEER_SHIFT <= 3);
    // The dedicated read command retains the weight VC across ordinary
    // packets. Change it just for the tagged peer reads. No weight
    // request can be issued on this RISC during assist().
    const auto saved = NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL);
    const auto first = mailbox()[12 + (order & 7)];
    const auto src = get_noc_addr(first >> 16, first & 65535, mailbox()[9]);
    const auto vc = (get_arg_val<uint32_t>(16) + NEMO_PEER_SHIFT) & 3;
    noc_async_read_one_packet_set_state<true>(src, stripe, vc);
#endif
    issue<true>(order, g, mailbox()[9], dst);
    waits.charge(4);
    if constexpr (tagged) {
        // Allow the writer to release CB0 and the next latent without
        // waiting on an unrelated slow DRAM response. CB1 and CB2 still
        // have their full read barrier before publication.
        noc_async_read_barrier_with_trid(1);
        noc_async_read_set_trid(0);
#ifdef NEMO_PEER_SHIFT
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL, saved);
#endif
        noc_semaphore_set(complete(), g + 1);
        waits.charge(5);
    }
}
}  // namespace peer_reads
