// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// matmul_reduce_scatter — send only a core's VALID tiles over the fabric (Perf 1,
// perf_experiments/transport_balance_links), one handoff group at a time (Perf 2, perf_experiments/early_handoff).
//
// A matmul core's finished slot holds rows x cols tiles, row-major (tile (i, j) at i * cols + j). On the ragged edge
// of the owner block (or of an output chunk) only m_valid x n_valid of them are real; the rest are computed and added
// like any other tile but never written to the output.
//
// Handoff groups: the slot is handed to the port in groups of HAND_ROWS rows (group g = rows [g * hr, min(rows,
// (g + 1) * hr)), at tile offset g * hr * cols): the writer increments the port's mailbox once per group as soon as
// the compute pushed it (its fused finish pushes per subblock row group). HAND_ROWS = rows is one group per slot (the
// whole-slot handoff). The host picks the smallest multiple of the subblock height whose groups need no more packets
// than the whole slot (a packet costs more than its bytes).
// The unit walk (walk_unit, the port reader's and sender's one order): group 0 of every core of the unit, then group
// 1 of every core, ..., each pass in the unit's core order. The port starts on an entry's first packed row group (its
// later groups are still computing) instead of its whole slot, and is busy back to back from there, so every later
// unit starts earlier too. Measured on kimi_k31_o_proj (perf_experiments/early_handoff, 4 sessions): the port units
// end 2-6 us earlier, fastest chip -0.5 to -0.9 us, slowest -1.9 to -6.7 us. (A walk that sends only the first cores'
// group 0 ahead and the rest core by core lands fewer arrivals after the fused-finish decision, but its units end
// ~1.3 us later than this one's and it measured flat to worse.)
//
// The packets of a group: the trim of the group's valid rows (m_g of them, each with n_valid tiles):
//   - the prefix through the group's last valid tile ((m_g - 1) * cols + n_valid tiles from the group's first, in
//     packets of chunk_tiles; full width: the group's tiles), or
//   - per valid row, its n_valid tiles at i * cols, in packets of chunk_tiles,
//     whichever needs fewer packets; on a tie the one with fewer bytes;
//   - a group with no valid row: no packet;
//   - nothing valid in the core (past a chunk's ragged edge): one 1-tile packet in group 0, because the last packet of
//     a core carries the downstream core's arrival increment and the downstream thresholds count one per core per unit.
// A core's last packet (`last`) is in its last group with a valid row. The port reader (gather) and the port sender
// (fabric packets) both walk these lists, so their packet counts and batch boundaries stay identical. The downstream
// zone slot uses the same tile offsets; its invalid tiles keep stale bytes, which only ever feed the tile-wise adds of
// invalid tiles (never written out), so every valid output bit is unchanged.
//
// Port compile-time args appended after port_ct::COUNT (host: the port_ct list in the program descriptor).
namespace mrs_trim {

namespace ct {
enum : uint32_t {
    CORE_ROWS,
    CORE_COLS,
    GRID_N,
    BLOCK_M,
    BLOCK_N,
    CHUNK_M,
    CHUNK_N,
    N_INNER,
    M_OUTER,
    HAND_ROWS,
    COUNT
};
}  // namespace ct

struct SendList {
    uint32_t first;    // the group's first tile in the slot
    uint32_t n_valid;  // valid tiles per row
    uint32_t per_row;  // packets per row (ragged width only)
    uint32_t span;     // prefix: contiguous tiles from `first`; 0: per row
    uint32_t count;    // packets of this core in this group
    bool last;         // this group holds the core's last packet
};

// handoff groups per slot (the writer's mailbox increments per handoff)
template <uint32_t base>
constexpr uint32_t num_groups() {
    constexpr uint32_t rows = get_compile_time_arg_val(base + ct::CORE_ROWS);
    constexpr uint32_t hr = get_compile_time_arg_val(base + ct::HAND_ROWS);
    static_assert(hr >= 1 && hr <= rows, "handoff group rows");
    return (rows + hr - 1) / hr;
}

// my valid tiles past `off` in chunk ci of an axis (the writer's valid_ext)
inline uint32_t valid_ext(uint32_t blk, uint32_t chunk, uint32_t ci, uint32_t off) {
    const uint32_t c0 = ci * chunk;
    const uint32_t ext = blk - c0 < chunk ? blk - c0 : chunk;
    return ext <= off ? 0u : ext - off;
}

// core k (k = gm * grid_n + gn, the host's mm_cores order), output chunk `chunk`, handoff group g
template <uint32_t base>
inline SendList send_list(uint32_t k, uint32_t chunk, uint32_t chunk_tiles, uint32_t g) {
    constexpr uint32_t rows = get_compile_time_arg_val(base + ct::CORE_ROWS);
    constexpr uint32_t cols = get_compile_time_arg_val(base + ct::CORE_COLS);
    constexpr uint32_t grid_n = get_compile_time_arg_val(base + ct::GRID_N);
    constexpr uint32_t block_m = get_compile_time_arg_val(base + ct::BLOCK_M);
    constexpr uint32_t block_n = get_compile_time_arg_val(base + ct::BLOCK_N);
    constexpr uint32_t chunk_m = get_compile_time_arg_val(base + ct::CHUNK_M);
    constexpr uint32_t chunk_n = get_compile_time_arg_val(base + ct::CHUNK_N);
    constexpr uint32_t n_inner = get_compile_time_arg_val(base + ct::N_INNER);
    constexpr bool m_outer = get_compile_time_arg_val(base + ct::M_OUTER) != 0;
    constexpr uint32_t hr = get_compile_time_arg_val(base + ct::HAND_ROWS);
    const uint32_t gm = k / grid_n, gn = k % grid_n;
    const uint32_t im = m_outer ? chunk / n_inner : chunk % n_inner;
    const uint32_t in = m_outer ? chunk % n_inner : chunk / n_inner;
    uint32_t m_v = valid_ext(block_m, chunk_m, im, gm * rows);
    uint32_t n_v = valid_ext(block_n, chunk_n, in, gn * cols);
    m_v = m_v < rows ? m_v : rows;
    n_v = n_v < cols ? n_v : cols;
    const uint32_t r0 = g * hr;
    SendList s{};
    s.first = r0 * cols;
    if (m_v == 0 || n_v == 0) {
        s.first = 0;
        s.n_valid = 1;
        s.per_row = 1;
        s.span = 1;
        s.count = g == 0 ? 1 : 0;
        s.last = g == 0;
        return s;
    }
    const uint32_t g_rows = rows - r0 < hr ? rows - r0 : hr;
    const uint32_t m_g = m_v <= r0 ? 0u : (m_v - r0 < g_rows ? m_v - r0 : g_rows);
    s.last = m_g > 0 && (m_v - 1) / hr == g;
    if (m_g == 0) {
        s.n_valid = n_v;
        s.per_row = 1;
        s.span = 0;
        s.count = 0;
        return s;
    }
    // the prefix through the group's last valid tile, or the valid run of every valid row: the fewer packets (a
    // packet costs more than its bytes); on a tie the fewer bytes. Full width: the prefix (= the dense walk).
    const uint32_t span = (m_g - 1) * cols + n_v;
    const uint32_t span_packets = (span + chunk_tiles - 1) / chunk_tiles;
    const uint32_t per_row = (n_v + chunk_tiles - 1) / chunk_tiles;
    if (span_packets < m_g * per_row || (span_packets == m_g * per_row && span == m_g * n_v)) {
        s.n_valid = cols;
        s.per_row = 0;
        s.span = span;
        s.count = span_packets;
    } else {
        s.n_valid = n_v;
        s.per_row = per_row;
        s.span = 0;
        s.count = m_g * per_row;
    }
    return s;
}

// packet ci of a core's group: first tile (offset in the slot) and tile count
template <uint32_t cols>
inline void packet(const SendList& s, uint32_t ci, uint32_t chunk_tiles, uint32_t& off, uint32_t& n) {
    if (s.span != 0) {
        off = ci * chunk_tiles;
        n = s.span - off < chunk_tiles ? s.span - off : chunk_tiles;
    } else {
        const uint32_t i = ci / s.per_row, j = (ci % s.per_row) * chunk_tiles;
        off = i * cols + j;
        n = s.n_valid - j < chunk_tiles ? s.n_valid - j : chunk_tiles;
    }
    off += s.first;
}

// One unit's walk: visit(i, cw, grp) per (core, handoff group) in the port's order (see the header). Cores are the
// core words at cores_idx (x | y << 8 | half << 16 | k << 20) whose half is in half_mask, first_half's first; each
// core's groups are visited in order, exactly once.
template <uint32_t base, typename Visit>
inline void walk_unit(uint32_t cores_idx, uint32_t num_cores, uint32_t half_mask, uint32_t first_half, Visit&& visit) {
    for (uint32_t grp = 0; grp < num_groups<base>(); ++grp) {
        for (uint32_t walk = 0; walk < 2 * num_cores; ++walk) {
            const uint32_t hh = first_half ^ (walk >= num_cores ? 1u : 0u);
            const uint32_t i = walk >= num_cores ? walk - num_cores : walk;
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + i);
            if (!((half_mask >> hh) & 1) || ((cw >> 16) & 0xF) != hh) {
                continue;
            }
            visit(i, cw, grp);
        }
    }
}

}  // namespace mrs_trim
