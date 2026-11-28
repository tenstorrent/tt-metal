// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Chain roles of the rows-scattered reduce-scatter, shared by every kernel that needs them (A reader, A compute,
// A writer, port reader). Pure integer math: the same answer on every core and every chip of a TP group.
#pragma once

#include <cstdint>

namespace indexer_fused {

enum Part : uint32_t { PART_K = 0, PART_W = 1 };
enum Dir : uint32_t { FWD = 0, BWD = 1 };
enum Kind : uint32_t { START = 0, RELAY = 1, FIN = 2 };

struct Geometry {
    uint32_t G;    // TP group size
    uint32_t p;    // this chip's TP index
    uint32_t S_t;  // tile-rows per chip
    uint32_t Rb;   // tile-rows per TP rank
    bool ring;     // ring schedule (G >= 3); Linear otherwise
    uint32_t o_t;  // k rotation of this chip's rows, in tile-rows
};

struct Role {
    uint32_t kind;
    uint32_t dir;     // START / RELAY: the direction the entry travels
    bool expect_fwd;  // FIN: an arrival travelling FWD lands here
    bool expect_bwd;  // FIN: an arrival travelling BWD lands here
};

inline uint32_t destination(const Geometry& g, uint32_t part, uint32_t m) {
    if (part == PART_K) {
        uint32_t r = m + g.o_t;
        if (r >= g.S_t) {
            r -= g.S_t;
        }
        return r / g.Rb;
    }
    return m / g.Rb;
}

inline Role role_of(const Geometry& g, uint32_t part, uint32_t m) {
    const uint32_t d = destination(g, part, m);
    const uint32_t p = g.p;
    const uint32_t G = g.G;
    Role r{FIN, FWD, false, false};
    if (!g.ring) {
        if (p == d) {
            r.expect_fwd = d > 0;
            r.expect_bwd = d < G - 1;
        } else if (p < d) {
            r.kind = p == 0 ? START : RELAY;
            r.dir = FWD;
        } else {
            r.kind = p == G - 1 ? START : RELAY;
            r.dir = BWD;
        }
        return r;
    }
    const uint32_t n_fwd = (G - (m & 1)) / 2;
    const uint32_t n_bwd = G - 1 - n_fwd;
    if (p == d) {
        r.expect_fwd = n_fwd >= 1;
        r.expect_bwd = n_bwd >= 1;
        return r;
    }
    const uint32_t df = (d + G - p) % G;
    const uint32_t db = (p + G - d) % G;
    if (df >= 1 && df <= n_fwd) {
        r.kind = df == n_fwd ? START : RELAY;
        r.dir = FWD;
    } else {
        r.kind = db == n_bwd ? START : RELAY;
        r.dir = BWD;
    }
    return r;
}

// Hops the arrival of FIN row m travelling in dir has made (its chain length on that side).
inline uint32_t fin_hops(const Geometry& g, uint32_t part, uint32_t m, uint32_t dir) {
    const uint32_t d = destination(g, part, m);
    if (!g.ring) {
        return dir == FWD ? d : g.G - 1 - d;
    }
    const uint32_t n_fwd = (g.G - (m & 1)) / 2;
    return dir == FWD ? n_fwd : g.G - 1 - n_fwd;
}

// Port class of cell c in direction dir: 0 no entry, 1 only one-hop STARTs, 2 a RELAY or a START whose chain has two
// or more hops (the entries a FIN waits on last).
inline uint32_t cell_dir_class(const Geometry& g, uint32_t c, uint32_t R, uint32_t dir) {
    const uint32_t r0 = c * R;
    const uint32_t rows = r0 >= g.S_t ? 0 : (g.S_t - r0 < R ? g.S_t - r0 : R);
    uint32_t cls = 0;
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t i = 0; i < rows; ++i) {
            const Role r = role_of(g, part, r0 + i);
            if (r.kind == FIN || r.dir != dir) {
                continue;
            }
            const uint32_t k = (r.kind == RELAY || fin_hops(g, part, r0 + i, dir) >= 2) ? 2 : 1;
            cls = k > cls ? k : cls;
        }
    }
    return cls;
}

// Rank of cell c among the cells with entries in dir, class 2 first, cells ascending within a class. Rank i is
// served by link i % L at mailbox slot i / L, so the chain-critical cells spread over every link and are polled first.
inline uint32_t port_rank(const Geometry& g, uint32_t c, uint32_t num_cells, uint32_t R, uint32_t dir) {
    const uint32_t mine = cell_dir_class(g, c, R, dir);
    uint32_t i = 0;
    for (uint32_t c2 = 0; c2 < num_cells; ++c2) {
        const uint32_t k = cell_dir_class(g, c2, R, dir);
        if (k != 0 && (k > mine || (k == mine && c2 < c))) {
            ++i;
        }
    }
    return i;
}

// Send order of one A core's entries (the order compute packs them into cb_kw_send and the writer posts them):
// k STARTs, w STARTs, k RELAYs FWD, k RELAYs BWD, w RELAYs FWD, w RELAYs BWD; with early_k_relay the k RELAYs move
// ahead of the w STARTs (compute relays k before its w partial). Rows ascending within each class. Relays run FWD
// before BWD on every chip so no two chips can wait on each other's opposite direction.
// f(part, row_local, kind, dir, entry_tiles, offset_tiles) is called once per entry, in that order.
template <typename F>
inline uint32_t for_each_send(const Geometry& g, uint32_t r0, uint32_t rows, uint32_t Hw, bool early_k_relay, F&& f) {
    // class = part | kind << 1 | dir << 2
    constexpr uint32_t late[6] = {0, 1, 2, 6, 3, 7};
    constexpr uint32_t early[6] = {0, 2, 6, 1, 3, 7};
    const uint32_t* order = early_k_relay ? early : late;
    uint32_t off = 0;
    for (uint32_t c = 0; c < 6; ++c) {
        const uint32_t part = order[c] & 1;
        const uint32_t kind = (order[c] >> 1) & 1 ? RELAY : START;
        const uint32_t dir = order[c] >> 2;
        const uint32_t ntiles = part == PART_K ? 4 : Hw;
        for (uint32_t i = 0; i < rows; ++i) {
            const Role r = role_of(g, part, r0 + i);
            if (r.kind != kind || (kind == RELAY && r.dir != dir)) {
                continue;
            }
            f(part, i, kind, r.dir, ntiles, off);
            off += ntiles;
        }
    }
    return off;
}

// Arrivals one A core expects per (part, direction): a RELAY one in its direction, a FIN one per side it waits on.
struct Expected {
    uint32_t n[2][2];
};

inline Expected expected_arrivals(const Geometry& g, uint32_t r0, uint32_t rows) {
    Expected e{{{0, 0}, {0, 0}}};
    for (uint32_t part = 0; part < 2; ++part) {
        for (uint32_t i = 0; i < rows; ++i) {
            const Role r = role_of(g, part, r0 + i);
            if (r.kind == RELAY) {
                e.n[part][r.dir] += 1;
            } else if (r.kind == FIN) {
                e.n[part][FWD] += r.expect_fwd ? 1 : 0;
                e.n[part][BWD] += r.expect_bwd ? 1 : 0;
            }
        }
    }
    return e;
}

// k rotation of SP chip s: the boundary chip (kv / S) % sp starts mid-slab, kv % S rows in.
inline uint32_t rotation_tiles(uint32_t kv, uint32_t S, uint32_t sp, uint32_t s) {
    const uint32_t boundary = (kv / S) % sp;
    return s == boundary ? (kv % S) / 32 : 0;
}

// First local row of SP chip s after the KV-pad-aware rotation (update_idxt of helpers.rotated_chip_positions).
// Tile-row m carries local rows update_rows + 32 * m; that is also its row in the chip's block-cyclic RoPE table shard.
inline uint32_t update_rows(uint32_t kv, uint32_t S, uint32_t sp, uint32_t s) {
    const uint32_t slab = kv / (sp * S);
    const uint32_t boundary = (kv / S) % sp;
    if (s < boundary) {
        return (slab + 1) * S;
    }
    return s == boundary ? slab * S + kv % S : slab * S;
}

// Global position of the first row of tile-row m on SP chip s (helpers.rotated_chip_positions).
inline uint32_t row_position(uint32_t kv, uint32_t S, uint32_t sp, uint32_t s, uint32_t m) {
    const uint32_t lr = update_rows(kv, S, sp, s) + 32 * m;
    return (lr / S) * (sp * S) + s * S + lr % S;
}

}  // namespace indexer_fused
