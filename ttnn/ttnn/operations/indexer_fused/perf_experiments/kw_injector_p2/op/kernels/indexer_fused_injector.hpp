// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Rotating multicast senders shared by the qr and [wk | wp] channels. A channel's rounds are split into classes
// (consecutive rounds landing in one receiver CB: qr K-blocks, weight K-blocks, constants); round r is sent by sender
// r % num_senders. A sender stages its m-th round of a class in its own slot m % depth of that class's CB (every
// sender declares the receivers' CBs, so the landing address of class round c is the same slot c % depth there).
// prefetch() issues the reads of the first owned rounds (up to a limit, at most one per staging slot) before any
// send, so the shared operand is read from DRAM by all senders at once at the start; send() then sends the owned
// rounds in order and keeps every staging slot filled with the next owned rounds.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#ifdef KWP_ZONES
#define KWP_ZONE(n) MaybeDeviceZoneScope(n)
#else
#define KWP_ZONE(n)
#endif

namespace indexer_fused {

// One NoC read transaction id per staging slot over all round classes of a kernel (ids 1 .. 15), so a send waits only
// for its own round's reads, not for every read prefetched into the other slots.
inline uint32_t next_read_trid = 1;

template <typename Read>
struct RoundClass {
    uint32_t first_round;  // channel round of class round 0
    uint32_t count;        // rounds in the class
    uint32_t base;         // L1 base of the class CB (staging here, landing on the receivers)
    uint32_t depth;        // slots of the class CB
    uint32_t slot_bytes;
    Read read;            // read(class round, L1 dst): issue the DRAM reads of one round (no barrier)
    uint32_t issued = 0;  // owned rounds whose reads are issued (owned round m stages in slot m % depth)
    uint32_t next_c = 0;  // class round after the last issued one
    uint32_t trid0 = 0;   // transaction id of slot 0

    // Issue the reads of owned rounds [issued, n).
    template <typename Mc>
    FORCE_INLINE void issue_upto(const Mc& mc, uint32_t n) {
        for (; next_c < count && issued < n; ++next_c) {
            if (mc.should_send(first_round + next_c)) {
                noc_async_read_set_trid(trid0 + issued % depth);
#ifdef KWP_DUALNOC
                noc_async_read_set_trid(trid0 + issued % depth, 1 - noc_index);
#endif
                read(next_c, base + (issued % depth) * slot_bytes);
                ++issued;
            }
        }
    }

    // Reads of the first min(limit, depth) owned rounds, before any send. Every send's read barrier also waits for
    // these, so a class sent later should not prefetch more than the classes before it need.
    template <typename Mc>
    FORCE_INLINE void prefetch(const Mc& mc, uint32_t limit) {
        issue_upto(mc, limit < depth ? limit : depth);
    }

    template <typename Mc>
    FORCE_INLINE void prefetch(const Mc& mc) {
        prefetch(mc, depth);
    }

    template <typename Mc, typename Pipe>
    FORCE_INLINE void send(const Mc& mc, Pipe& pipe) {
        send(mc, pipe, [] {});
    }

    template <typename Mc, typename Pipe, typename AfterFirst>
    FORCE_INLINE void send(const Mc& mc, Pipe& pipe, AfterFirst after_first) {
        uint32_t m = 0;
        for (uint32_t c = 0; c < count; ++c) {
            if (!mc.should_send(first_round + c)) {
                continue;
            }
            {
                KWP_ZONE("kw_iss");
                issue_upto(mc, m + 1);
            }
            {
                KWP_ZONE("kw_rdw");
                noc_async_read_barrier_with_trid(trid0 + m % depth);
#ifdef KWP_DUALNOC
                noc_async_read_barrier_with_trid(trid0 + m % depth, 1 - noc_index);
#endif
            }
            {
                KWP_ZONE("kw_snd");
                pipe.send(base + (m % depth) * slot_bytes, base + (c % depth) * slot_bytes, slot_bytes);
            }
            if (m == 0) {
                after_first();
            }
            // The slot just sent is free again: keep every slot filled.
            ++m;
            KWP_ZONE("kw_iss");
            issue_upto(mc, m + depth);
        }
    }
};

template <typename Read>
FORCE_INLINE RoundClass<Read> round_class(
    uint32_t first_round,
    uint32_t count,
    uint32_t cb,
    uint32_t depth,
    uint32_t slot_tiles,
    uint32_t tile_bytes,
    Read read) {
    cb_reserve_back(cb, depth * slot_tiles);
    const uint32_t trid0 = next_read_trid;
    next_read_trid += depth;
    ASSERT(next_read_trid <= 16);
    return RoundClass<Read>{first_round, count, get_write_ptr(cb), depth, slot_tiles * tile_bytes, read, 0, 0, trid0};
}

}  // namespace indexer_fused
