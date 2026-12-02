// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host test of kernels/collective_turn.hpp (the sender's turn logic under HY4_COLLECTIVE_INTERLEAVE) against a model
// of the sender's surroundings: ops whose ready bits appear at random passes (and, for an op with several
// hand-overs, again only after the hand-over before was closed), routes on shared connections, connections with 1
// to 4 slots that come back at random passes. Checked for every schedule: an op is started only when it is ready
// and not in service; a packet is sent only into a connection with a free slot; per hand-over every (chunk, route)
// goes out exactly once, chunks in order on each route, the last flag on the final chunk only; a hand-over is closed
// once, after its last packet; serve() ends with nothing pending. With a connection that never frees: serve()
// returns the ops that hang on it and every other op is complete.
//   host_turn <schedules> <seed> [stuck]     prints: schedules, packets, the longest run of idle passes

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../kernels/collective_turn.hpp"

#define CHECK(c, what)                                                      \
    do {                                                                    \
        if (!(c)) {                                                         \
            std::fprintf(stderr, "FAILED: %s (line %d)\n", what, __LINE__); \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

struct Model {
    std::mt19937 rng;
    uint32_t num_ops = 0;
    struct OpM {
        uint32_t bytes[4], chunk, routes, conn[5], handovers, done = 0, ready_at = 0;
        bool active = false, ready = false;
        uint32_t parity = 0;
        std::vector<uint32_t> next;  // per route: the next offset expected
        uint32_t sent = 0, closes = 0;
    } ops[16];
    uint32_t capacity[4], used[4];
    bool stuck[4] = {false, false, false, false};
    uint32_t pass = 0, packets = 0, idle = 0, longest_idle = 0;
    uint32_t last_space_k = 99, last_space_route = 99;

    uint32_t ready() {
        ++pass;
        for (uint32_t c = 0; c < 4; ++c) {  // slots come back
            while (used[c] && !stuck[c] && rng() % 3 == 0) {
                --used[c];
            }
        }
        uint32_t bits = 0;
        for (uint32_t k = 0; k < num_ops; ++k) {
            OpM& o = ops[k];
            if (!o.ready && !o.active && o.done < o.handovers && pass >= o.ready_at) {
                o.ready = true;
                o.parity = rng() & 1;
            }
            if (o.ready) {
                bits |= 1u << (2 * k + o.parity);
            }
        }
        last_space_k = 99;
        return bits;
    }
    void start(uint32_t k, uint32_t parity) {
        OpM& o = ops[k];
        CHECK(o.ready && !o.active, "start of an op that is not ready or is in service");
        CHECK(parity == o.parity, "parity");
        o.active = true;
        o.next.assign(o.routes, 0);
        o.sent = 0;
    }
    uint32_t bytes(uint32_t k) { return ops[k].bytes[ops[k].done]; }
    uint32_t chunk(uint32_t k) { return ops[k].chunk; }
    uint32_t routes(uint32_t k) { return ops[k].routes; }
    bool has_space(uint32_t k, uint32_t route) {
        CHECK(ops[k].active && route < ops[k].routes, "has_space");
        const uint32_t c = ops[k].conn[route];
        last_space_k = k;
        last_space_route = route;
        return used[c] < capacity[c];
    }
    void send(uint32_t k, uint32_t offset, uint32_t route, uint32_t n, bool last) {
        OpM& o = ops[k];
        CHECK(o.active, "send of an op that is not in service");
        CHECK(last_space_k == k && last_space_route == route, "send without the test of its connection before it");
        last_space_k = 99;
        const uint32_t c = o.conn[route];
        CHECK(used[c] < capacity[c], "send into a full connection");
        ++used[c];
        CHECK(offset == o.next[route], "chunks of a route out of order");
        const uint32_t total = bytes(k);
        CHECK(n != 0 && offset + n <= total && (n == o.chunk || offset + n == total), "chunk size");
        CHECK(last == (offset + n == total), "last flag");
        for (uint32_t r = 0; r < route; ++r) {
            CHECK(o.next[r] == offset + n, "a later route before an earlier one of the same chunk");
        }
        o.next[route] = offset + n;
        ++o.sent;
        ++packets;
    }
    bool close(uint32_t k, uint32_t parity) {
        OpM& o = ops[k];
        CHECK(o.active && parity == o.parity, "close");
        const uint32_t total = bytes(k);
        for (uint32_t r = 0; r < o.routes; ++r) {
            CHECK(total == 0 || o.next[r] == total, "close before the last packet");
        }
        CHECK(total != 0 || o.sent == 0, "packets of an empty hand-over");
        o.active = false;
        o.ready = false;
        ++o.closes;
        ++o.done;
        o.ready_at = pass + rng() % 6;
        return o.done == o.handovers;
    }
};

int main(int argc, char** argv) {
    const uint32_t schedules = argc > 1 ? std::strtoul(argv[1], nullptr, 0) : 1000;
    const uint32_t seed = argc > 2 ? std::strtoul(argv[2], nullptr, 0) : 1;
    const bool with_stuck = argc > 3;
    uint64_t packets = 0;
    uint32_t longest = 0;
    for (uint32_t s = 0; s < schedules; ++s) {
        Model m;
        m.rng.seed(seed * 7919u + s);
        auto pick = [&](uint32_t n) { return static_cast<uint32_t>(m.rng() % n); };
        m.num_ops = 1 + pick(16);
        for (uint32_t c = 0; c < 4; ++c) {
            m.capacity[c] = 1 + pick(4);
            m.used[c] = pick(m.capacity[c] + 1);
        }
        const uint32_t stuck = with_stuck ? pick(4) : 99;
        if (with_stuck) {
            m.stuck[stuck] = true;
            m.used[stuck] = m.capacity[stuck];
        }
        for (uint32_t k = 0; k < m.num_ops; ++k) {
            Model::OpM& o = m.ops[k];
            o.chunk = 16 * (1 + pick(772));
            o.routes = pick(6);  // 0: an op that is this chip's own copy only
            for (uint32_t r = 0; r < 5; ++r) {
                o.conn[r] = pick(4);
            }
            o.handovers = 1 + pick(3);
            for (uint32_t h = 0; h < 4; ++h) {
                o.bytes[h] = pick(8) == 0 ? 0 : 16 * (1 + pick(6400));
            }
            o.ready_at = pick(40);
        }
        const uint32_t burst = 1 + pick(3);
        const uint32_t pending = hy4_turn::serve(m, m.num_ops, burst, with_stuck ? 2000 : 0);
        for (uint32_t k = 0; k < m.num_ops; ++k) {
            const Model::OpM& o = m.ops[k];
            bool on_stuck = false;
            for (uint32_t r = 0; r < o.routes; ++r) {
                on_stuck |= with_stuck && o.conn[r] == stuck;
            }
            bool sends = false;
            for (uint32_t h = 0; h < o.handovers; ++h) {
                sends |= o.bytes[h] != 0;
            }
            if (on_stuck && sends) {
                CHECK(pending & (1u << k), "an op on the stuck connection reported as served");
            } else {
                CHECK(!(pending & (1u << k)) && o.done == o.handovers && o.closes == o.handovers, "an op not served");
            }
            CHECK(!o.active || (pending & (1u << k)), "an op left in service");
        }
        CHECK(with_stuck || pending == 0, "serve returned with ops pending");
        packets += m.packets;
        longest = m.pass > longest ? m.pass : longest;
    }
    std::printf("%u %llu %u\n", schedules, static_cast<unsigned long long>(packets), longest);
    return 0;
}
