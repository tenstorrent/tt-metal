// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The turn logic of the collective's sender when it serves its ready ops PACKET BY PACKET IN TURN
// (collective_sender.cpp HY4_COLLECTIVE_INTERLEAVE). Nothing here touches a device: the sender gives it an
// environment (below) and tests/host_turn.cpp another one, a model of connections whose slots come back at
// random, so that what is checked on the host is the code the kernel runs.
//
// An op in service has a cursor: `offset` = the payload bytes whose packets have gone out on every route, `route` =
// the routes of the chunk at `offset` already sent. A turn gives an op at most `burst` packets; a packet is sent
// only when env.has_space says its connection has a free slot at that moment (a test, never a wait). An op whose
// packets are all out is closed in the same turn. An op is started when it is pending, ready and not in service.
//
// Env:
//   uint32_t ready();                      the ready word: two bits an op (bit 2 k + parity)
//   void start(k, parity);                 the op's hand-over begins (its bytes are known from here on)
//   uint32_t bytes(k), chunk(k), routes(k);
//   bool has_space(k, route);              the connection of the op's route `route` takes a packet now
//   void send(k, offset, route, n, last);  one packet: n payload bytes at `offset` on that route
//   bool close(k, parity);                 every packet is out; true when the op has no further hand-over

#include <cstdint>

namespace hy4_turn {

constexpr uint32_t MAX_OPS = 16;

struct Cursor {
    uint32_t offset;
    uint32_t route;
    uint32_t parity;
};

// Serves until every op has had all its hand-overs, or (limit != 0) until nothing has moved for `limit` passes.
// Returns the mask of the ops still pending (0: all served).
template <typename Env>
inline uint32_t serve(Env& env, uint32_t num_ops, uint32_t burst, uint32_t limit) {
    Cursor cursors[MAX_OPS];
    uint32_t pending = num_ops >= 32 ? 0xFFFFFFFFu : ((1u << num_ops) - 1u);
    uint32_t active = 0, polls = 0;
    while (pending != 0) {
        const uint32_t bits = env.ready();
        bool moved = false;
        for (uint32_t k = 0; k < num_ops; ++k) {
            const uint32_t bit = 1u << k;
            if ((pending & bit) == 0 || (active & bit) != 0 || ((bits >> (2 * k)) & 3u) == 0) {
                continue;
            }
            Cursor& c = cursors[k];
            c.parity = (bits >> (2 * k + 1)) & 1u;
            c.offset = 0;
            c.route = 0;
            env.start(k, c.parity);
            active |= bit;
            moved = true;
        }
        for (uint32_t k = 0; k < num_ops; ++k) {
            const uint32_t bit = 1u << k;
            if ((active & bit) == 0) {
                continue;
            }
            Cursor& c = cursors[k];
            const uint32_t bytes = env.bytes(k), chunk = env.chunk(k), routes = env.routes(k);
            const bool sends = bytes != 0 && routes != 0;
            uint32_t left = burst;
            while (sends && c.offset < bytes && left != 0) {
                if (!env.has_space(k, c.route)) {
                    break;  // (nothing of this packet has been touched: its turn comes again)
                }
                const bool last = c.offset + chunk >= bytes;
                env.send(k, c.offset, c.route, last ? bytes - c.offset : chunk, last);
                moved = true;
                --left;
                if (++c.route == routes) {
                    c.route = 0;
                    c.offset += chunk;
                }
            }
            if (sends && c.offset < bytes) {
                continue;
            }
            if (env.close(k, c.parity)) {
                pending &= ~bit;
            }
            active &= ~bit;
            moved = true;
        }
        if (limit != 0) {
            polls = moved ? 0 : polls + 1;
            if (polls >= limit) {
                break;
            }
        }
    }
    return pending;
}

}  // namespace hy4_turn
