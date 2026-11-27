// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Rotating multicast senders shared by the qr and [wk | wp] channels. A channel's rounds are split into classes
// (consecutive rounds landing in one receiver CB: qr K-blocks, weight K-blocks, constants); round r is sent by sender
// r % num_senders. A sender stages its m-th round of a class in its own slot m % depth of that class's CB (every
// sender declares the receivers' CBs, so the landing address of class round c is the same slot c % depth there).
// prefetch() issues the reads of every owned round whose staging slot is still unused, before any send, so the
// shared operand is read from DRAM by all senders at once at the start; send() then sends the owned rounds in order
// and refills each freed slot with the next owned round that stages in it.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace indexer_fused {

template <typename Read>
struct RoundClass {
    uint32_t first_round;  // channel round of class round 0
    uint32_t count;        // rounds in the class
    uint32_t base;         // L1 base of the class CB (staging here, landing on the receivers)
    uint32_t depth;        // slots of the class CB
    uint32_t slot_bytes;
    Read read;  // read(class round, L1 dst): issue the DRAM reads of one round (no barrier)

    template <typename Mc>
    FORCE_INLINE void prefetch(const Mc& mc) {
        uint32_t m = 0;
        for (uint32_t c = 0; c < count && m < depth; ++c) {
            if (mc.should_send(first_round + c)) {
                read(c, base + m * slot_bytes);
                ++m;
            }
        }
    }

    template <typename Mc, typename Pipe>
    FORCE_INLINE void send(const Mc& mc, Pipe& pipe) {
        uint32_t m = 0;
        for (uint32_t c = 0; c < count; ++c) {
            if (!mc.should_send(first_round + c)) {
                continue;
            }
            const uint32_t src = base + (m % depth) * slot_bytes;
            noc_async_read_barrier();
            pipe.send(src, base + (c % depth) * slot_bytes, slot_bytes);
            // The owned round depth rounds later stages in the slot just sent.
            uint32_t ahead = 0;
            for (uint32_t c2 = c + 1; c2 < count; ++c2) {
                if (mc.should_send(first_round + c2) && ++ahead == depth) {
                    read(c2, src);
                    break;
                }
            }
            ++m;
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
    return RoundClass<Read>{first_round, count, get_write_ptr(cb), depth, slot_tiles * tile_bytes, read};
}

}  // namespace indexer_fused
