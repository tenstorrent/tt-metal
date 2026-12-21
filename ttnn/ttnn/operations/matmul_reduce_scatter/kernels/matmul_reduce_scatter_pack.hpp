// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_trim.hpp"

// matmul_reduce_scatter — pack a unit's valid tiles into full fabric packets across core boundaries (Perf 2,
// perf_experiments/transport_rate), in the unit's handoff-group walk (Perf 2, perf_experiments/early_handoff).
//
// The fabric pays per packet slot: on the kimi_k31_o_proj Galaxy row, with all four ports running (both directions of
// both links), a port's stream costs ~0.60 us per 7-tile packet, ~0.52 us per 5-tile and ~0.45 us per 3-tile one (the
// link moves ~24.6 GB/s per direction; below ~6 tiles the per-packet cost binds), so a core's 12 tiles as 7 + 5 cost
// two packet slots where 1.71 would do. The unit is walked in mrs_trim::walk_unit's order (group 0 of every core, then
// group 1, ...; each pass in the unit's core order, first_half's cores first) and each (core, group)'s valid-tile runs
// (mrs_trim::send_list: the prefix through the group's last valid tile, or each valid row's run) are cut into packets
// of up to chunk_tiles tiles, a packet carrying at most two write chunks (the fabric's fused scatter write + atomic
// increment: 2 writes, then the increment) and at most one finished core (the core whose last valid tile it carries,
// in the core's last group with a valid row: its arrival increment rides as the packet's last chunk, after both
// writes, on the same router NoC VC as every earlier write to that core). A packet that would finish a second core
// ends before it. A (core, group) with nothing to send yields no chunk (the port reader still waits for its handoff
// increment at the end of the unit).
//
// The port reader (gather into the packet slots) and the port sender (one fabric packet per slot) run the same packer,
// so their packet counts, chunk offsets and batch boundaries stay identical. A unit never shares a packet with the
// next unit (the next unit's cores finish an entry later).
namespace mrs_pack {

struct Chunk {
    uint32_t cw;     // the core's word (x | y << 8 | half << 16 | k << 20)
    uint32_t i;      // the core's index in the port's core list
    uint32_t grp;    // the handoff group the chunk's tiles belong to
    uint32_t off;    // first tile, in the core's slot
    uint32_t n;      // tiles
    bool first;      // this chunk starts the (core, group): its mailbox wait / first read
};

struct Packet {
    Chunk c[2];
    uint32_t count;  // write chunks (1 or 2)
    uint32_t tiles;  // payload tiles (sum of the chunks)
    int32_t inc;     // chunk whose core this packet finishes (its arrival increment), -1: none
};

// trim_base: index of the mrs_trim compile-time args; cols: the trim CORE_COLS.
template <uint32_t trim_base, uint32_t cols>
struct UnitPacker {
    static constexpr uint32_t groups = mrs_trim::num_groups<trim_base>();
    uint32_t cores_idx, num_cores, half_mask, first_half, chunk, chunk_tiles;
    uint32_t grp = 0, walk = 0;  // the walk position (mrs_trim::walk_unit's order)
    bool have = false;
    uint32_t cw = 0, i = 0, cur_grp = 0, run = 0, run_off = 0, nruns = 0;
    mrs_trim::SendList sl{};

    UnitPacker(
        uint32_t cores_idx_,
        uint32_t num_cores_,
        uint32_t half_mask_,
        uint32_t first_half_,
        uint32_t chunk_,
        uint32_t chunk_tiles_) :
        cores_idx(cores_idx_),
        num_cores(num_cores_),
        half_mask(half_mask_),
        first_half(first_half_),
        chunk(chunk_),
        chunk_tiles(chunk_tiles_) {}

    // the next (core, group) of the unit with something to send
    bool next_visit() {
        while (grp < groups) {
            while (walk < 2 * num_cores) {
                const uint32_t w = walk++;
                const uint32_t hh = first_half ^ (w >= num_cores ? 1u : 0u);
                const uint32_t ix = w >= num_cores ? w - num_cores : w;
                const uint32_t word = get_arg_val<uint32_t>(cores_idx + ix);
                if (!((half_mask >> hh) & 1) || ((word >> 16) & 0xF) != hh) {
                    continue;
                }
                sl = mrs_trim::send_list<trim_base>(word >> 20, chunk, chunk_tiles, grp);
                if (sl.count == 0) {
                    continue;
                }
                cw = word;
                i = ix;
                cur_grp = grp;
                nruns = sl.span != 0 ? 1 : sl.count / sl.per_row;
                run = 0;
                run_off = 0;
                have = true;
                return true;
            }
            walk = 0;
            ++grp;
        }
        return false;
    }

    // the next packet of the unit; false when the unit is done
    bool next(Packet& p) {
        p.count = 0;
        p.tiles = 0;
        p.inc = -1;
        while (p.count < 2 && p.tiles < chunk_tiles) {
            if (!have && !next_visit()) {
                break;
            }
            const uint32_t rlen = sl.span != 0 ? sl.span : sl.n_valid;
            const uint32_t roff = sl.first + (sl.span != 0 ? 0 : run * cols);
            const uint32_t rem = rlen - run_off;
            const uint32_t room = chunk_tiles - p.tiles;
            const uint32_t take = rem < room ? rem : room;
            const bool finishes = sl.last && run + 1 == nruns && take == rem;
            if (finishes && p.inc >= 0) {
                break;  // one finished core per packet: this one finishes in the next
            }
            Chunk& c = p.c[p.count];
            c.cw = cw;
            c.i = i;
            c.grp = cur_grp;
            c.off = roff + run_off;
            c.n = take;
            c.first = run == 0 && run_off == 0;
            if (finishes) {
                p.inc = static_cast<int32_t>(p.count);
            }
            p.count++;
            p.tiles += take;
            run_off += take;
            if (run_off == rlen) {
                run++;
                run_off = 0;
                if (run == nruns) {
                    have = false;
                }
            }
        }
        return p.count > 0;
    }
};

}  // namespace mrs_pack
