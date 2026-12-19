// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Rotating multicast senders shared by the qr and [wk | wp] channels. A channel's rounds are split into classes
// (the rounds landing in one receiver CB: qr K-blocks, weight K-blocks, constants; round_of maps a class round to its
// channel round); round r is sent by sender r % num_senders. A sender stages its m-th round of a class in its own slot
// m % depth of that class's CB (every sender declares the receivers' CBs, so the landing address of class round c is
// the same slot c % depth there). prefetch() issues the reads of the first owned rounds (up to a limit, at most one per
// staging slot) before any send, so the shared operand is read from DRAM by all senders at once at the start; send()
// then sends the owned rounds in order and keeps every staging slot filled with the next owned rounds.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "indexer_fused_roles.hpp"

namespace indexer_fused {

// One NoC read transaction id per staging slot over all round classes of a kernel (ids 1 .. 15), so a send waits only
// for its own round's reads, not for every read prefetched into the other slots.
inline uint32_t next_read_trid = 1;

template <typename RoundOf, typename Read>
struct RoundClass {
    RoundOf round_of;  // round_of(class round): its channel round
    uint32_t count;    // rounds in the class
    uint32_t base;     // L1 base of the class CB (staging here, landing on the receivers)
    uint32_t depth;    // slots of the class CB
    uint32_t slot_bytes;
    Read read;            // read(class round, L1 dst): issue the DRAM reads of one round (no barrier)
    uint32_t issued = 0;  // owned rounds whose reads are issued (owned round m stages in slot m % depth)
    uint32_t next_c = 0;  // class round after the last issued one
    uint32_t sent = 0;    // owned rounds sent
    uint32_t trid0 = 0;   // transaction id of slot 0

    // Issue the reads of owned rounds [issued, n).
    template <typename Mc>
    FORCE_INLINE void issue_upto(const Mc& mc, uint32_t n) {
        for (; next_c < count && issued < n; ++next_c) {
            if (mc.should_send(round_of(next_c))) {
                noc_async_read_set_trid(trid0 + issued % depth);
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

    // Sends the owned rounds among class rounds [c0, c1), in order. A sender sends its rounds of all classes in
    // channel-round order (the receivers take them in that order).
    template <typename Mc, typename Pipe>
    FORCE_INLINE void send(const Mc& mc, Pipe& pipe, uint32_t c0, uint32_t c1) {
        for (uint32_t c = c0; c < c1; ++c) {
            if (!mc.should_send(round_of(c))) {
                continue;
            }
            issue_upto(mc, sent + 1);
            noc_async_read_barrier_with_trid(trid0 + sent % depth);
            pipe.send(base + (sent % depth) * slot_bytes, base + (c % depth) * slot_bytes, slot_bytes);
            // The slot just sent is free again: keep every slot filled.
            ++sent;
            issue_upto(mc, sent + depth);
        }
    }

    template <typename Mc, typename Pipe>
    FORCE_INLINE void send(const Mc& mc, Pipe& pipe) {
        send(mc, pipe, 0, count);
    }
};

template <typename RoundOf, typename Read>
FORCE_INLINE RoundClass<RoundOf, Read> round_class(
    RoundOf round_of,
    uint32_t count,
    uint32_t cb,
    uint32_t depth,
    uint32_t slot_tiles,
    uint32_t tile_bytes,
    Read read) {
    cb_reserve_back(cb, depth * slot_tiles);
    const uint32_t trid0 = next_read_trid;
    next_read_trid += depth;
    ASSERT(next_read_trid <= NOC_MAX_TRANSACTION_ID + 1);  // transaction ids 1 .. NOC_MAX_TRANSACTION_ID
    return RoundClass<RoundOf, Read>{
        round_of, count, get_write_ptr(cb), depth, slot_tiles * tile_bytes, read, 0, 0, 0, trid0};
}

// Class round c is channel round first + c.
struct Consecutive {
    uint32_t first;
    FORCE_INLINE uint32_t operator()(uint32_t c) const { return first + c; }
};

// "kw" class round c (indexer_fused_roles.hpp, kw_block_base): K-block c % nkb of row block c / nkb, at offset `off`
// (0: wk, nkb: weights_proj) within its block.
template <uint32_t nkb, uint32_t const_rounds, uint32_t off>
struct KwRounds {
    FORCE_INLINE uint32_t operator()(uint32_t c) const {
        return kw_block_base(c / nkb, nkb, const_rounds) + off + c % nkb;
    }
};

}  // namespace indexer_fused
