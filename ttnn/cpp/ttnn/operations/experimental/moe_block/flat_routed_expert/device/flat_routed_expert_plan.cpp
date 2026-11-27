// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>

#include <fmt/format.h>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace plan_detail {
using Core = tt::tt_metal::CoreCoord;

constexpr uint32_t MT_MAX = 4;
// the down cores' h chains: 4 on every shape (flat us at Galaxy loads: GLM-5.3 4 / 7 / 10 chains 533.2 / 532.0 / 531.2,
// K3 3 / 4 / 7 1294.1 / 1294.1 / 1294.3, V4.1-Flash 4 / 7 634.6 / 639.0)
constexpr uint32_t D_CHAINS = 4;
constexpr int NOC_X = 17, NOC_Y = 12;  // Blackhole NoC torus

uint32_t al(uint32_t b) { return (b + 2047) / 2048 * 2048; }

// The first chip this rank drives: the plan is read from it.
tt::tt_metal::distributed::MeshCoordinate flat_reference_coord(tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto ids = mesh_device.get_device_ids();
    TT_FATAL(!ids.empty(), "flat_routed_expert: the mesh device has no local chip");
    return mesh_device.get_view().find_device(ids.front());
}
int pmod(int a, int n) { return ((a % n) + n) % n; }
// Python round(): half to even
uint32_t pyround(double v) { return static_cast<uint32_t>(std::nearbyint(v)); }

// Hops from src to dst along one NoC torus: NOC0 travels +x then +y, NOC1 -x then -y (both wrap).
int noc_hops(const Core& src, const Core& dst, int noc) {
    if (noc == 0) {
        return pmod(int(dst.x) - int(src.x), NOC_X) + pmod(int(dst.y) - int(src.y), NOC_Y);
    }
    return pmod(int(src.x) - int(dst.x), NOC_X) + pmod(int(src.y) - int(dst.y), NOC_Y);
}

// (DST tiles the gate/up sub-block may use, row passes?): fp32 DEST holds 4 tiles; row passes (NP <= 2, the x ring
// holds a sub-block's K-blocks) keep the 8-tile rows. With 16-column units (units) a block of 3 / 4 pairs' width runs
// the sub-block in a full-sync fp32 DST (8 tiles: one row tile of up to 8 tiles).
// (MEASUREMENT ONLY: FLAT_NO_ROW_PASSES=1 never takes row passes; FLAT_X_RING=n the x ring's blocks)
uint32_t exp_env(const char* name) {
    const char* v = std::getenv(name);
    return v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 10)) : 0u;
}

std::pair<uint32_t, bool> gu_dst(uint32_t np, uint32_t ht, uint32_t x_slots, bool units = false, uint32_t ks = 1) {
    // (np: the gate/up width in pairs; a units width w is w / 2 rounded up; ht: a core's K tiles (H / k split))
    if (ks > 1) {  // (K split: a core of 2 pairs, one row tile a pass; the sub-block keeps MT_MAX row tiles)
        return {MT_MAX * 2 * np, true};
    }
    if (exp_env("FLAT_NO_ROW_PASSES") == 1) {
        return {4, false};
    }
    if (np > 2 && 2 * np <= 8 && units && ht / kKBlk <= x_slots) {
        return {8, true};
    }
    const bool rp = np <= 2 && ht / kKBlk <= x_slots;
    return rp ? std::pair<uint32_t, bool>{8, true} : std::pair<uint32_t, bool>{4, false};
}

// Greedy nearest (by `noc` hops) path through `cores` (down indices), cut into n chains.
std::vector<std::vector<uint32_t>> chains(
    const std::vector<uint32_t>& ids,
    const std::vector<Core>& down,
    const std::function<Core(const Core&)>& phys,
    uint32_t n,
    int noc) {
    std::vector<uint32_t> left = ids, path;
    auto first = std::min_element(left.begin(), left.end(), [&](uint32_t a, uint32_t b) {
        const auto ka = noc == 0 ? std::make_pair(int(down[a].y), int(down[a].x))
                                 : std::make_pair(-int(down[a].y), -int(down[a].x));
        const auto kb = noc == 0 ? std::make_pair(int(down[b].y), int(down[b].x))
                                 : std::make_pair(-int(down[b].y), -int(down[b].x));
        return ka < kb;
    });
    path.push_back(*first);
    left.erase(first);
    while (!left.empty()) {
        const Core cur = phys(down[path.back()]);
        auto nxt = std::min_element(left.begin(), left.end(), [&](uint32_t a, uint32_t b) {
            return noc_hops(cur, phys(down[a]), noc) < noc_hops(cur, phys(down[b]), noc);
        });
        path.push_back(*nxt);
        left.erase(nxt);
    }
    const uint32_t L = path.size() / n;
    std::vector<std::vector<uint32_t>> out;
    for (uint32_t i = 0; i < n; ++i) {
        const auto b = path.begin() + i * L;
        out.emplace_back(b, i + 1 < n ? b + L : path.end());
    }
    return out;
}
}  // namespace plan_detail
using namespace plan_detail;

uint32_t FlatRoutedExpertPlan::down_k_block_tiles(uint32_t columns, uint32_t intermediate_tiles) {
    for (uint32_t k : {8u, 4u, 2u, 1u}) {
        if (k * columns <= 16 && intermediate_tiles % k == 0) {
            return k;
        }
    }
    TT_THROW("flat_routed_expert: no down K-block for {} columns", columns);
}

uint32_t FlatRoutedExpertPlan::rectangle_of(const Core& c) const {
    for (uint32_t i = 0; i < gate_up_rectangles.size(); ++i) {
        const auto [x0, x1, y0, y1] = gate_up_rectangles[i];
        if (x0 <= c.x && c.x <= x1 && y0 <= c.y && c.y <= y1) {
            return i;
        }
    }
    TT_THROW("flat_routed_expert: core ({}, {}) in no gate/up rectangle", c.x, c.y);
}

std::vector<Core> FlatRoutedExpertPlan::arena_cores() const {
    std::vector<Core> out = gate_up_cores;
    for (const auto* l : {&down_cores, &relay_cores, &idle_gate_up_cores}) {
        out.insert(out.end(), l->begin(), l->end());
    }
    return out;
}

std::vector<Core> FlatRoutedExpertPlan::work_cores() const {
    std::vector<Core> out = gate_up_cores;
    for (const auto* l : {&down_cores, &relay_cores}) {
        out.insert(out.end(), l->begin(), l->end());
    }
    return out;
}

std::vector<FlatRoutedExpertPlan::FreeL1> FlatRoutedExpertPlan::free_l1(uint32_t arena_end) const {
    auto a64 = [](uint32_t x) { return (x + 63u) & ~63u; };
    const uint32_t tail = a64(dynamic_counts_offset + dynamic_counts_bytes);
    std::vector<FreeL1> out;
    auto add = [&](std::vector<Core> cores, const std::vector<std::pair<uint32_t, uint32_t>>& spans) {
        std::vector<std::pair<uint32_t, uint32_t>> ok;
        for (auto [b, e] : spans) {
            b = a64(b);
            if (e > b) {
                ok.emplace_back(b, e);
            }
        }
        if (!cores.empty() && !ok.empty()) {
            out.push_back({std::move(cores), std::move(ok)});
        }
    };
    const uint32_t nr =
        static_cast<uint32_t>(gate_up_rectangles.size());  // (relay_cores 0 .. nr - 1: the primaries, then helpers)
    add(gate_up_cores, {{gate_up_arena_bytes, schedule_page_offset}, {tail, arena_end}});
    add(down_cores, {{tail, arena_end}});
    add(std::vector<Core>(relay_cores.begin(), relay_cores.begin() + std::min<size_t>(nr, relay_cores.size())),
        {{0, relay_landing_offset}, {relay_arena_bytes, schedule_page_offset}, {tail, arena_end}});
    if (relay_cores.size() > nr) {
        add(std::vector<Core>(relay_cores.begin() + nr, relay_cores.end()),
            {{relay_landing_offset, schedule_page_offset}, {tail, arena_end}});
    }
    add(idle_gate_up_cores, {{0, arena_end}});
    return out;
}

tt::tt_metal::CoreRangeSet rect_ranges(const std::vector<Core>& cores) {
    std::set<std::pair<uint32_t, uint32_t>> left;
    for (const auto& c : cores) {
        left.insert({c.x, c.y});
    }
    std::vector<std::pair<uint32_t, uint32_t>> order(left.begin(), left.end());
    std::sort(order.begin(), order.end(), [](auto a, auto b) {
        return std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first);
    });
    std::vector<tt::tt_metal::CoreRange> rects;
    for (const auto& [x0, y0] : order) {
        if (!left.contains({x0, y0})) {
            continue;
        }
        uint32_t x1 = x0, y1 = y0;
        while (left.contains({x1 + 1, y0})) {
            ++x1;
        }
        auto row_full = [&](uint32_t y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                if (!left.contains({x, y})) {
                    return false;
                }
            }
            return true;
        };
        while (row_full(y1 + 1)) {
            ++y1;
        }
        for (uint32_t x = x0; x <= x1; ++x) {
            for (uint32_t y = y0; y <= y1; ++y) {
                left.erase({x, y});
            }
        }
        rects.emplace_back(Core(x0, y0), Core(x1, y1));
    }
    return tt::tt_metal::CoreRangeSet(rects);
}

namespace plan_detail {
// The plan at at most mt_max row tiles a sub-block and hbuf_max down-core h buffers, its arena under `budget` bytes a
// core where it can (the caller checks the arena against the budget).
FlatRoutedExpertPlan make_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const FlatRoutedExpertConfig& cfg,
    uint32_t budget,
    uint32_t mt_max,
    uint32_t hbuf_max,
    uint32_t x_ring = 0) {
    auto* device = &mesh_device;
    FlatRoutedExpertPlan p;
    p.hidden = cfg.hidden;
    p.intermediate = cfg.intermediate;
    p.experts_per_chip = cfg.experts_per_chip;
    p.global_experts = cfg.num_global_experts;
    p.max_tokens_per_expert = cfg.max_tokens;
    TT_FATAL(
        p.hidden % 256 == 0 && p.intermediate % 32 == 0 && p.max_tokens_per_expert % 32 == 0,
        "flat_routed_expert: H % 256, I % 32, m % 32");
    TT_FATAL(
        p.max_tokens_per_expert >= 256,
        "flat_routed_expert: the op is built for >= 256 tokens per expert (helper relays)");
    TT_FATAL(p.experts_per_chip >= 1 && p.experts_per_chip <= 64, "flat_routed_expert: 1..64 local experts");
    p.hidden_tiles = p.hidden / 32;
    p.intermediate_tiles = p.intermediate / 32;
    p.weight_tile_bytes = cfg.weights_bf8 ? kBf8Tile : 576;
    p.x_tile_bytes = cfg.layout.x_tile();  // (x after the tilize: bfp8, or bf16 with layout.x_bf16)
    p.h_tile_bytes = cfg.layout.h_tile();  // (h after gate/up: bfp8, or bf16 with layout.h_bf16)
    p.dram_banks = device->dram_grid_size().x;
    const auto phys = [device](const Core& c) { return device->worker_core_from_logical_core(c); };

    const auto grid = device->compute_with_storage_grid_size();
    TT_FATAL(grid.y >= 10, "flat_routed_expert: laid out for a 10-row Blackhole grid (got {} rows)", grid.y);
    constexpr uint32_t row0 = 0, row1 = 9, nrows = 10;
    // The banks' anchors: each DRAM bank's optimal worker core, in columns 0 and E (E = 6 on a p150's 11 x 10, 7 on
    // a Galaxy chip's 12 x 10). Queried before the rectangles are sized: the rectangles stay off the anchor columns
    // and the columns east of them (1, E + 1: the x relays).
    std::vector<Core> opt;
    {
        const auto by_bank = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(
            tt::tt_metal::NOC::NOC_0, flat_reference_coord(mesh_device));
        opt.reserve(by_bank.size());
        // (in bank id order: an unordered map)
        for (uint32_t b = 0; b < by_bank.size(); ++b) {  // NOLINT(modernize-loop-convert)
            opt.push_back(by_bank.at(b));
        }
    }
    uint32_t east0 = 0;
    for (const auto& c : opt) {
        east0 = std::max<uint32_t>(east0, c.x);
    }
    TT_FATAL(east0 >= 6, "flat_routed_expert: east bank anchors in column {} (expected >= 6)", east0);
    // The gate/up rectangles: the fixed 4 x 10 west (columns 2..5) and 3 x 8 east, or (shaped below) the columns
    // between and beyond the anchor / relay column pairs: west from column 2 up to E - 1, east from E + 2 to the
    // grid's edge (at most 4 wide).
    const uint32_t a_x0 = 2u, b_x0 = east0 + 2;
    TT_FATAL(
        grid.x > b_x0,
        "flat_routed_expert: no column east of the east anchor and relay columns on a {}-wide grid",
        grid.x);
    const uint32_t hb_max = std::min(nrows, 8u);
    p.gate_up_rectangles = {{2, 5, row0, row1}, {8, 10, row0, row0 + hb_max - 1}};
    // even split: the 2 It weight tiles a K row ([gate | up] 16-column units) over at most 64 gate/up cores, the fewest
    // tiles a core that divide them evenly over a multiple of the DRAM banks (one weight slot a bank: every bank holds
    // and serves the same share of each expert's gate/up weights); whole gate / up tile pairs (NP = tiles / 2) where
    // they give the same tiles a core, else 16-column units. GLM-5.3 / -Flash, K2.7: 64 cores x 2 (pairs); K3, M3
    // (I 3072): 64 x 3 units; V4.1-Flash (I 2304): 48 x 3 units (64 cores would leave the slowest with 3 as well);
    // I 640: 40 x 1 unit
    bool found = false;
    const uint32_t tiles = 2 * p.intermediate_tiles, slots = p.dram_banks;
    TT_FATAL(slots >= 1, "flat_routed_expert: no DRAM banks");
    // (MEASUREMENT / WIP: FLAT_KS=2 - the K split, gate_up_k_split; pairs only)
    const uint32_t ks = std::max(1u, exp_env("FLAT_KS"));
    TT_FATAL(ks == 1 || ks == 2, "flat_routed_expert: k split {} (1 or 2)", ks);
    p.gate_up_k_split = ks;
    const uint32_t kt_core = p.hidden_tiles / ks;  // (a core's K tiles)
    TT_FATAL(
        p.hidden_tiles % (ks * kKBlk) == 0, "flat_routed_expert: H tiles {} over a k split {}", p.hidden_tiles, ks);
    for (uint32_t per = (tiles * ks + 63) / 64; per <= 8 && !found; ++per) {
        if (tiles % per != 0 || (tiles / per) % slots != 0) {
            continue;
        }
        const uint32_t np = per / 2;
        const bool pairs = per % 2 == 0 && p.intermediate_tiles % np == 0 && (p.intermediate_tiles / np) % slots == 0;
        if (ks > 1 && (!pairs || np % ks != 0)) {
            continue;  // (the K split: whole pairs, each part ending with np / k_split h tiles)
        }
        // (x_ring: a given ring size - the plan search grows the ring past a sub-block, below)
        std::vector<uint32_t> ring_sizes = {24u, 16u, 12u};
        if (x_ring != 0) {
            ring_sizes = {x_ring};
        }
        for (uint32_t xs : ring_sizes) {
            const uint32_t dst =
                pairs ? gu_dst(np, kt_core, xs, false, ks).first : gu_dst((per + 1) / 2, kt_core, xs, true).first;
            const uint32_t mt_ = std::min(dst / per, mt_max);
            // (a gate/up core's arena: the weight ring and the x ring)
            if (mt_ >= 1 && 2 * kt_core * per * p.weight_tile_bytes + xs * mt_ * kKBlk * p.x_tile_bytes <= budget) {
                p.gate_up_pairs_per_core = pairs ? np : 0;
                p.units_per_core = pairs ? 0 : per;
                p.half_width_gate_up = !pairs;
                p.x_ring_blocks = xs;
                found = true;
                break;
            }
        }
    }
    TT_FATAL(
        found,
        "flat_routed_expert: no even gate/up split for I {} ({} weight tiles a K row over at most 64 cores, a multiple "
        "of the {} DRAM banks)",
        p.intermediate,
        2 * p.intermediate_tiles,
        slots);
    p.gate_up_weight_tiles_per_row = p.units_per_core ? p.units_per_core : 2 * p.gate_up_pairs_per_core;
    p.h_tiles_per_core = p.units_per_core ? (p.units_per_core + 1) / 2 : p.gate_up_pairs_per_core / ks;
    p.column_groups = p.units_per_core ? 2 * p.intermediate_tiles / p.units_per_core
                                       : p.intermediate_tiles / p.gate_up_pairs_per_core;
    // A split of fewer gate/up cores than the fixed rectangles' 64 (V4.1-Flash: 48), or units not exactly 64: shape the
    // rectangles to the split, so the cores left over do down work
    const bool auto_shape = p.column_groups * ks < 64 || (p.units_per_core && p.column_groups != 64);
    if (auto_shape) {  // rectangles of exactly the split's cores (aw columns x hA + bw columns x hB)
        const uint32_t aw_max = east0 - a_x0, bw_cap = std::min<uint32_t>(4u, uint32_t(grid.x) - b_x0);
        const uint32_t want = p.column_groups * ks;
        bool shaped = false;
        int best = 1 << 30;
        for (uint32_t aw = 4; aw <= aw_max; ++aw) {
            for (uint32_t bw = 1; bw <= bw_cap; ++bw) {
                for (uint32_t hb = 1; hb <= hb_max; ++hb) {
                    if (want < bw * hb || (want - bw * hb) % aw || (want - bw * hb) / aw > nrows ||
                        want - bw * hb == 0) {
                        continue;
                    }
                    const int ha = (want - bw * hb) / aw;
                    const int imb = std::abs(int(aw) * ha - int(bw * hb));
                    if (imb < best) {
                        best = imb;
                        // west anchored against the east anchor column; east in p150 columns (shifted by E - 6 below)
                        p.gate_up_rectangles = {
                            {east0 - aw, east0 - 1, row0, row0 + ha - 1},
                            {b_x0 - (east0 - 6), b_x0 - (east0 - 6) + bw - 1, row0, row0 + hb - 1}};
                        shaped = true;
                    }
                }
            }
        }
        TT_FATAL(shaped, "flat_routed_expert: no rectangle pair of {} gate/up cores in {} rows", want, nrows);
    }
    // (MEASUREMENT ONLY, FLAT_EVEN_RECTS=1: two 4 x 8 rectangles - west columns 2..5, east E + 1.. E + 4 - instead of
    // 4 x 10 + 3 x 8; the east relays in the anchor column E)
    const bool even_rects = !auto_shape && exp_env("FLAT_EVEN_RECTS") == 1;
    if (even_rects) {
        p.gate_up_rectangles = {{2, 5, row0, row0 + 7}, {7, 10, row0, row0 + 7}};
    }
    std::tie(p.gate_up_dst_tiles, p.gate_up_row_passes) =
        gu_dst((p.gate_up_weight_tiles_per_row + 1) / 2, kt_core, p.x_ring_blocks, p.units_per_core != 0, ks);
    const uint32_t mt_cap = std::min(p.gate_up_dst_tiles / p.gate_up_weight_tiles_per_row, MT_MAX);
    p.row_tiles_per_sub_block = std::min({mt_cap, mt_max, std::max(1u, p.max_tokens_per_expert / 32)});
    // the pieces a gate/up weight block is read as: the most (1 / 2 / 4) of at least 6 KB each. bfp4 16-column-unit
    // blocks of 3 tiles a row (13.5 KB: K3, V4.1-Flash, M3) as 2 pieces, pair blocks (9 KB: GLM-5.3 / -Flash, K2.7)
    // whole (flat us at Galaxy loads, 1 / 2 / 4 pieces: K3 1328.3 / 1294.1 / 1347.5, V4.1-Flash 634.6 / 609.3 / -,
    // GLM-5.3 532.0 / 569.1 / 596.3, GLM-5.3-Flash 407.4 / 435.6 / -)
    const uint32_t block_bytes = kKBlk * p.gate_up_weight_tiles_per_row * p.weight_tile_bytes;
    p.gate_up_block_pieces = 1;
    for (uint32_t k : {4u, 2u}) {
        if (block_bytes / k >= 6 * 1024 && (kKBlk * p.gate_up_weight_tiles_per_row) % k == 0) {
            p.gate_up_block_pieces = k;
            break;
        }
    }
    // wide gate/up blocks (gwt > 4) with row passes: gate/up in a full-sync DST
    p.gate_up_full_sync = p.gate_up_weight_tiles_per_row > 4 && p.gate_up_row_passes &&
                          p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row > 4;
    // (MEASUREMENT ONLY: FLAT_GU_FULL_SYNC=1 - a row-pass sub-block in one pass, in a full-sync fp32 DST)
    if (exp_env("FLAT_GU_FULL_SYNC") == 1 && p.gate_up_row_passes &&
        p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row <= 8) {
        p.gate_up_full_sync = true;
    }
    TT_FATAL(
        p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row <= p.gate_up_dst_tiles,
        "flat_routed_expert: sub-block split");
    const uint32_t m_pad = (p.max_tokens_per_expert + p.row_tiles_per_sub_block * 32 - 1) /
                           (p.row_tiles_per_sub_block * 32) * p.row_tiles_per_sub_block * 32;
    p.helper_relays_per_primary = 1;
    p.relay_landing_slots = 2;  // (two landing rings a primary: the helpers feed both)
    if (const uint32_t forced = exp_env("FLAT_RELAY_LANDING"); forced != 0) {  // (MEASUREMENT ONLY)
        p.relay_landing_slots = forced;
    }
    // the down weight ring: two whole experts with pinning (the pinned schedule's regions), else 1.5
    p.down_weight_ring_experts = cfg.pin ? 2.0f : 1.5f;
    if (const char* e = std::getenv("FLAT_DOWN_RING"); e != nullptr) {  // (MEASUREMENT ONLY)
        p.down_weight_ring_experts = std::strtof(e, nullptr);
    }

    // ---- layout ----
    p.bank_anchor_cores = opt;
    std::set<uint32_t> rcols;
    for (const auto& c : p.bank_anchor_cores) {
        rcols.insert(c.x);
    }
    // The bank anchors in a west column 0 and an east column E (Blackhole p150 11 x 10: E = 6; a Galaxy chip's
    // 12 x 10, one column less harvested: E = 7), the x relays in the columns east of them (1, E + 1). The layout is
    // written for E = 6 and moved east by E - 6: the east gate/up rectangle and the east relays; a wider west block
    // leaves its extra column to the down cores (as are all columns east of the east rectangle).
    const uint32_t east = rcols.size() == 2 ? *rcols.rbegin() : 0;
    TT_FATAL(
        rcols.size() == 2 && *rcols.begin() == 0 && east >= 6 && grid.x >= 11 + (east - 6),
        "flat_routed_expert: laid out for Blackhole grids with the DRAM banks' anchor cores in columns 0 and E "
        "(E >= 6) and room for the east rectangle; got a {} x {} grid with anchors in columns {}",
        grid.x,
        grid.y,
        [&] {  // (as text: a vector has no fmt formatter in every unity batch)
            std::string cols;
            for (const auto c : rcols) {
                cols += (cols.empty() ? "" : ", ") + std::to_string(c);
            }
            return cols;
        }());
    const uint32_t shift = east - 6;
    for (auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
        if (x0 > 6) {  // the east rectangle
            x0 += shift;
            x1 += shift;
        }
    }
    std::vector<Core> gu_all;
    for (const auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
        for (uint32_t y = y0; y <= y1; ++y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                gu_all.emplace_back(x, y);
            }
        }
    }
    std::set<std::pair<uint32_t, uint32_t>> taken;
    for (const auto& c : gu_all) {
        taken.insert({c.x, c.y});
    }
    auto first_free = [&](uint32_t x, std::initializer_list<uint32_t> ys) {
        for (uint32_t y : ys) {
            if (y >= row0 && y <= row1 && !taken.contains({x, y})) {
                return Core(x, y);
            }
        }
        for (uint32_t y = row0; y <= row1; ++y) {
            if (!taken.contains({x, y})) {
                return Core(x, y);
            }
        }
        // the column is full: the free core nearest to it
        int best = 1 << 30;
        Core bc(0, 0);
        for (uint32_t y = row0; y <= row1; ++y) {
            for (uint32_t xx = 0; xx < grid.x; ++xx) {
                const int d = 2 * std::abs(int(xx) - int(x)) + std::abs(int(y) - int(row0 + row1) / 2);
                if (!taken.contains({xx, y}) && d < best) {
                    best = d;
                    bc = Core(xx, y);
                }
            }
        }
        TT_FATAL(best < (1 << 30), "flat_routed_expert: no free relay core near column {}", x);
        return bc;
    };
    const uint32_t rx_w = 1, rx_e = even_rects ? east : east + 1;
    p.relay_cores = {first_free(rx_w, {4, 5, 3, 6, 2, 7}), first_free(rx_e, {3, 4, 2, 5, 1, 6})};
    for (const auto& c : p.relay_cores) {
        taken.insert({c.x, c.y});
    }
    {  // the helpers: relay NR + k is rectangle k's
        Core a = first_free(rx_w, {5, 3, 6, 2, 7, 1, 8, 0, 9});
        Core b = first_free(rx_e, {4, 2, 5, 1, 6, 0, 7, 8, 9});
        p.relay_cores.push_back(a);
        p.relay_cores.push_back(b);
        taken.insert({a.x, a.y});
        taken.insert({b.x, b.y});
    }
    // MEASUREMENT ONLY (never commit): FLAT_RELAY_HN=1 - each helper one row north of its primary (its NOC0 writes
    // into its own primary one hop south, not around the column); FLAT_X_NOC1=2 - also the relays in the column east
    // of their rectangle (the NOC1 snake's head is on the east edge: the primary's NOC1 injection one hop west)
    if (const char* xn = std::getenv("FLAT_X_NOC1"), *hn = std::getenv("FLAT_RELAY_HN");
        (xn != nullptr && xn[0] == '2') || (hn != nullptr && hn[0] == '1')) {
        const bool east_relays = xn != nullptr && xn[0] == '2';
        const uint32_t nr = p.gate_up_rectangles.size();
        TT_FATAL(p.relay_cores.size() == 2 * nr, "FLAT relay override: {} relays for {} rectangles", p.relay_cores.size(), nr);
        for (const auto& c : p.relay_cores) {
            taken.erase({c.x, c.y});
        }
        for (uint32_t k = 0; k < nr; ++k) {
            const auto [x0, x1, y0, y1] = p.gate_up_rectangles[k];
            const uint32_t x = east_relays ? x1 + 1 : p.relay_cores[k].x;
            const uint32_t py = p.relay_cores[k].y;
            TT_FATAL(x < grid.x && py >= row0 + 1 && py <= row1, "FLAT relay override: no room at column {} row {}", x, py);
            TT_FATAL(
                !taken.contains({x, py}) && !taken.contains({x, py - 1}),
                "FLAT relay override: ({}, {}) / ({}, {}) taken",
                x,
                py,
                x,
                py - 1);
            p.relay_cores[k] = Core(x, py);
            p.relay_cores[nr + k] = Core(x, py - 1);
            taken.insert({x, py});
            taken.insert({x, py - 1});
        }
        log_info(
            tt::LogOp,
            "flat_routed_expert: MEASUREMENT relays {} helpers north: primaries ({}, {}) ({}, {}), helpers ({}, {}) ({}, "
            "{})",
            east_relays ? "east of the rectangles," : "west,",
            p.relay_cores[0].x,
            p.relay_cores[0].y,
            p.relay_cores[1].x,
            p.relay_cores[1].y,
            p.relay_cores[2].x,
            p.relay_cores[2].y,
            p.relay_cores[3].x,
            p.relay_cores[3].y);
    }
    // (MEASUREMENT ONLY, FLAT_PRIMARY_AT="x,y;x,y": the primaries at these logical cores - e.g. one NOC1 hop from their
    // rectangles' NOC1 multicast start corners; the down cores take the rest)
    if (const char* e = std::getenv("FLAT_PRIMARY_AT"); e != nullptr && e[0] != 0) {
        std::string s(e);
        uint32_t k = 0;
        for (size_t i = 0; i < s.size() && k < p.gate_up_rectangles.size(); ++k) {
            size_t j = s.find(';', i);
            j = j == std::string::npos ? s.size() : j;
            const std::string xy = s.substr(i, j - i);
            i = j + 1;
            const size_t c = xy.find(',');
            const uint32_t x = std::stoul(xy.substr(0, c)), y = std::stoul(xy.substr(c + 1));
            taken.erase({p.relay_cores[k].x, p.relay_cores[k].y});
            TT_FATAL(
                !taken.contains({x, y}) && x < grid.x && y >= row0 && y <= row1,
                "FLAT_PRIMARY_AT: ({}, {}) taken",
                x,
                y);
            p.relay_cores[k] = Core(x, y);
            taken.insert({x, y});
        }
        // (FLAT_HELPER_AT="x,y;x,y": the helpers too, relay NR + k rectangle k's)
        if (const char* h = std::getenv("FLAT_HELPER_AT"); h != nullptr && h[0] != 0) {
            std::string hs(h);
            const uint32_t nr = p.gate_up_rectangles.size();
            uint32_t q = 0;
            for (size_t i = 0; i < hs.size() && q < nr; ++q) {
                size_t j = hs.find(';', i);
                j = j == std::string::npos ? hs.size() : j;
                const std::string xy = hs.substr(i, j - i);
                i = j + 1;
                const size_t c = xy.find(',');
                const uint32_t x = std::stoul(xy.substr(0, c)), y = std::stoul(xy.substr(c + 1));
                taken.erase({p.relay_cores[nr + q].x, p.relay_cores[nr + q].y});
                TT_FATAL(
                    !taken.contains({x, y}) && x < grid.x && y >= row0 && y <= row1,
                    "FLAT_HELPER_AT: ({}, {}) taken",
                    x,
                    y);
                p.relay_cores[nr + q] = Core(x, y);
                taken.insert({x, y});
            }
        }
        log_info(
            tt::LogOp,
            "flat_routed_expert: MEASUREMENT primaries at ({}, {}) ({}, {})",
            p.relay_cores[0].x,
            p.relay_cores[0].y,
            p.relay_cores[1].x,
            p.relay_cores[1].y);
    }
    for (uint32_t y = row0; y <= row1; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (!taken.contains({x, y})) {
                p.down_cores.emplace_back(x, y);
            }
        }
    }
    {  // the anchor cores and their east neighbours last: a down-core cap takes the other cores first
        std::set<std::pair<uint32_t, uint32_t>> rd;
        for (const auto& c : p.bank_anchor_cores) {
            rd.insert({c.x, c.y});
            rd.insert({c.x + 1, c.y});
        }
        std::stable_partition(
            p.down_cores.begin(), p.down_cores.end(), [&](const Core& c) { return !rd.contains({c.x, c.y}); });
    }
    // NOC0 hops from bank b's anchor to a core: the direction its read responses travel
    const auto ref_coord = flat_reference_coord(mesh_device);
    auto bank_hops = [&](uint32_t b, const Core& c) {
        return static_cast<uint32_t>(tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
            &mesh_device, ref_coord, opt.at(b), c, tt::tt_metal::NOC::NOC_0));
    };
    const uint32_t nbanks = opt.size();
    // integer caps summing to `total`, even over the banks (the first total % banks one more)
    auto even_caps = [&](uint32_t total) {
        std::vector<uint32_t> c(nbanks, total / nbanks);
        for (uint32_t b = 0; b < total % nbanks; ++b) {
            ++c[b];
        }
        return c;
    };
    // A/B ONLY (never commit): FLAT_DOWN_PICK_NEAREST=1 restores 2d632ec6b61's down-core pick - the down cores chosen
    // together with their DRAM banks, nearest NOC0 hops first - in place of the raster pick below.
    if (const char* e = std::getenv("FLAT_DOWN_PICK_NEAREST"); e != nullptr && e[0] == '1' && !p.down_cores.empty()) {
        const uint32_t n = std::min<uint32_t>(32u, p.down_cores.size());
        const uint32_t per = (p.hidden_tiles + n - 1) / n;
        const uint32_t want = std::min<uint32_t>(
            std::min<uint32_t>(p.down_cores.size(), (p.hidden_tiles + per - 1) / per), p.hidden_tiles);
        const auto capb = even_caps(want * nbanks);
        std::vector<uint32_t> load(nbanks, 0), got(p.down_cores.size(), 0);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;
        for (uint32_t b = 0; b < nbanks; ++b) {
            for (uint32_t c = 0; c < p.down_cores.size(); ++c) {
                pairs.emplace_back(bank_hops(b, p.down_cores[c]), b, c);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        uint32_t chosen = 0;
        for (const auto& [h, b, c] : pairs) {
            if (load[b] == capb[b] || (got[c] == 0 && chosen == want)) {
                continue;
            }
            chosen += got[c] == 0;
            const uint32_t take = std::min(nbanks - got[c], capb[b] - load[b]);
            got[c] += take;
            load[b] += take;
        }
        std::vector<Core> first, rest;
        for (uint32_t c = 0; c < p.down_cores.size(); ++c) {
            (got[c] > 0 ? first : rest).push_back(p.down_cores[c]);
        }
        first.insert(first.end(), rest.begin(), rest.end());
        p.down_cores = std::move(first);
        log_info(tt::LogOp, "flat_routed_expert A/B: FLAT_DOWN_PICK_NEAREST=1 (down cores picked by DRAM bank distance)");
    }
    // The down cores stay the free cores in raster order, the bank anchors and their east neighbours last (above); each
    // then reads from the bank(s) nearest it (the bank patterns below). Picking the down cores by their distance to the
    // banks instead would take exactly those anchor-side cores and leave the combine's ports - on the cores the flat
    // expert leaves free - one or two columns to share.
    uint32_t ND = p.down_cores.size();
    const uint32_t n_slots = p.dram_banks;  // (weight slot r: bank r)
    p.gate_up_weight_slots = n_slots;
    p.sub_blocks_per_expert = m_pad / (p.row_tiles_per_sub_block * 32);
    p.sub_blocks_per_chip = p.experts_per_chip * p.sub_blocks_per_expert;
    p.gate_up_k_blocks = p.hidden_tiles / kKBlk / p.gate_up_k_split;
    p.weight_block_tiles = kKBlk * p.gate_up_weight_tiles_per_row;
    p.column_groups_per_weight_slot = p.column_groups / p.gate_up_weight_slots;
    p.gate_up_cores_per_weight_slot = p.column_groups_per_weight_slot * p.gate_up_k_split;
    TT_FATAL(
        p.column_groups % p.gate_up_weight_slots == 0,
        "flat_routed_expert: {} gate/up column groups over {} weight slots",
        p.column_groups,
        p.gate_up_weight_slots);
    // gate/up weight ring: 2 expert slices (with pinning: the pinned expert's and one cycling)
    p.gate_up_weight_ring_blocks = 2 * p.gate_up_k_blocks;
    // each gate/up core writes its h slice to every chain head, the chains forward it
    p.down_chains = D_CHAINS;
    p.down_output_columns = p.hidden_tiles;
    // even split: the output tile columns over at most 32 down cores, the fewest cores with the fewest columns a core
    // (GLM-5.3 / M3 32 x 6, K2.7 32 x 7, GLM-5.3-Flash 32 x 4, V4.1-Flash 32 x 5, K3 28 x 4; K3 at M 2048, us per
    // expert: 26 down 5 columns max 409, 28 / 30 at 4 384, 32 at 4 400); the rest of the cores are left to the combine
    if (!p.down_cores.empty()) {
        const uint32_t n = std::min<uint32_t>(32u, p.down_cores.size());
        const uint32_t per = (p.down_output_columns + n - 1) / n;
        p.down_cores.resize(std::min<size_t>(p.down_cores.size(), (p.down_output_columns + per - 1) / per));
        ND = p.down_cores.size();
    }
    if (ND > p.down_output_columns) {
        // more down cores than output tile columns (small H on a wide grid): keep the first rem_cols (ordered nearest
        // first); the rest stay idle
        p.down_cores.resize(p.down_output_columns);
        ND = p.down_cores.size();
    }
    const uint32_t base_p = p.down_output_columns / ND, extra = p.down_output_columns % ND;
    p.down_columns_per_core.resize(ND);
    p.down_first_columns.resize(ND);
    for (uint32_t d = 0; d < ND; ++d) {
        p.down_columns_per_core[d] = base_p + (d < extra ? 1 : 0);
    }
    for (uint32_t d = 0, c0 = 0; d < ND; ++d) {
        p.down_first_columns[d] = c0;
        c0 += p.down_columns_per_core[d];
    }
    const uint32_t pcd = *std::max_element(p.down_columns_per_core.begin(), p.down_columns_per_core.end());
    TT_FATAL(
        pcd <= 16 && *std::min_element(p.down_columns_per_core.begin(), p.down_columns_per_core.end()) >= 1,
        "flat_routed_expert: down columns");
    const uint32_t x_bytes = p.row_tiles_per_sub_block * kKBlk * p.x_tile_bytes;
    p.down_h_buffer_tiles = p.intermediate_tiles * p.row_tiles_per_sub_block;  // one down h buffer: a sub-block
    const uint32_t out_tiles = p.row_tiles_per_sub_block * pcd;

    // gate/up cores per weight slot (every gate/up core reads its own blocks on NOC0): each slot's cores by the NOC0
    // hops from its bank's anchor (the bank's optimal worker core, next to its endpoint) to the core, the direction its
    // reads' responses travel (exact on this chip: harvesting- and routing-aware); all pairs (slot, core) taken nearest
    // first rather than round-robin nearest (which left the last slots 15-21 hops)
    // Placement units: a core, or with the K split (gate_up_k_split 2) a partner pair - horizontal neighbours across a
    // rectangle's column pairs, vertical ones in an odd last column - placed together (one weight slot, one bank), in
    // K part order. A unit's hops: its cores' sum. (per_slot holds unit indices.)
    std::vector<std::vector<uint32_t>> units;
    if (p.gate_up_k_split == 1) {
        for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
            units.push_back({ci});
        }
    } else {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> at;
        for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
            at[{gu_all[ci].x, gu_all[ci].y}] = ci;
        }
        for (const auto& [x0, x1, y0, y1] : p.gate_up_rectangles) {
            const uint32_t w = x1 - x0 + 1;
            for (uint32_t i = 0; i < w / 2; ++i) {
                const uint32_t x = x0 + 2 * i;
                for (uint32_t y = y0; y <= y1; ++y) {
                    units.push_back({at.at({x, y}), at.at({x + 1, y})});
                }
            }
            if (w % 2 == 1) {
                for (uint32_t y = y0; y + 1 <= y1; y += 2) {
                    units.push_back({at.at({x1, y}), at.at({x1, y + 1})});
                }
            }
        }
    }
    const uint32_t units_per_slot = p.column_groups_per_weight_slot;
    std::vector<std::vector<uint32_t>> per_slot(n_slots);
    std::vector<bool> placed(units.size(), false);
    {
        const auto coord = flat_reference_coord(mesh_device);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;  // (hops, slot, core)
        for (uint32_t r = 0; r < n_slots; ++r) {
            const Core anchor = opt.at(r);
            for (uint32_t u = 0; u < units.size(); ++u) {
                uint32_t h = 0;
                for (uint32_t ci : units[u]) {
                    h += tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                        &mesh_device, coord, anchor, gu_all[ci], tt::tt_metal::NOC::NOC_0);
                }
                pairs.emplace_back(h, r, u);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, r, ci] : pairs) {
            if (!placed[ci] && per_slot[r].size() < units_per_slot) {
                per_slot[r].push_back(ci);
                placed[ci] = true;
            }
        }
        // Then min-max: swap a core of the worst slot (the highest mean hops) with one of another slot while that
        // lowers the higher of the two slots' means below the worst's. Each bank serves 1/banks of every expert and
        // every core waits for the whole expert, so the slowest bank paces the call, and nearest-first leaves the last
        // bank all the far cores the other banks did not take; min-max shares them out. The slots keep their cores'
        // count, so the weight layout does not change - only which core reads which slot.
        std::vector<std::vector<uint32_t>> H(n_slots, std::vector<uint32_t>(units.size()));
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t u = 0; u < units.size(); ++u) {
                for (uint32_t ci : units[u]) {
                    H[r][u] += bank_hops(r, gu_all[ci]);
                }
            }
        }
        auto sum = [&](uint32_t r) {
            uint32_t s = 0;
            for (uint32_t ci : per_slot[r]) {
                s += H[r][ci];
            }
            return s;
        };
        for (uint32_t it = 0; it < 4096; ++it) {
            uint32_t w = 0;
            double wm = -1;
            for (uint32_t r = 0; r < n_slots; ++r) {
                const double m = per_slot[r].empty() ? 0.0 : double(sum(r)) / per_slot[r].size();
                if (m > wm) {
                    wm = m;
                    w = r;
                }
            }
            double best = wm;
            int bi = -1, bs = -1, bj = -1;
            const uint32_t sw = sum(w);
            for (uint32_t i = 0; i < per_slot[w].size(); ++i) {
                const uint32_t a = per_slot[w][i];
                for (uint32_t s = 0; s < n_slots; ++s) {
                    if (s == w) {
                        continue;
                    }
                    const uint32_t ss = sum(s);
                    for (uint32_t j = 0; j < per_slot[s].size(); ++j) {
                        const uint32_t b = per_slot[s][j];
                        const double mw = double(sw - H[w][a] + H[w][b]) / per_slot[w].size();
                        const double ms = double(ss - H[s][b] + H[s][a]) / per_slot[s].size();
                        if (std::max(mw, ms) + 1e-9 < best) {
                            best = std::max(mw, ms);
                            bi = i;
                            bs = s;
                            bj = j;
                        }
                    }
                }
            }
            if (bi < 0) {
                break;
            }
            std::swap(per_slot[w][bi], per_slot[bs][bj]);
        }
    }
    std::vector<bool> used(gu_all.size(), false);
    for (uint32_t r = 0; r < n_slots; ++r) {
        for (uint32_t u : per_slot[r]) {
            for (uint32_t ci : units[u]) {  // (K part order: core j of the slot is part j % k_split)
                p.gate_up_cores.push_back(gu_all[ci]);
                used[ci] = true;
            }
        }
    }
    for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
        if (!used[ci]) {
            p.idle_gate_up_cores.push_back(gu_all[ci]);
        }
    }

    // ---- arena (per-role layout, 2 KB aligned) ----
    p.x_ring_offset = al(p.gate_up_weight_ring_blocks * p.weight_block_tiles * p.weight_tile_bytes);
    p.h_local_offset =
        p.x_ring_offset + al(p.x_ring_blocks * x_bytes);  // gate/up: weight ring, x ring, then h_local and the pack CB
    uint32_t dn_ring_max = 0;
    for (uint32_t d = 0; d < ND; ++d) {
        const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(p.down_columns_per_core[d], p.intermediate_tiles);
        const uint32_t k_blocks = p.intermediate_tiles / kd;  // (kd divides the intermediate tiles)
        dn_ring_max =
            std::max(dn_ring_max, pyround(p.down_weight_ring_experts * k_blocks) * kd * p.down_columns_per_core[d]);
    }
    p.down_h_offset = al(dn_ring_max * p.weight_tile_bytes);
    const uint32_t out_bytes = al(2 * out_tiles * kBf8Tile);
    uint32_t dyn_half = 512;  // as the program factory: CB 7 holds 4 halves of the counts / regions / ids
    while (dyn_half < (p.global_experts * 4 + 63) / 64 * 64 + (4 * p.experts_per_chip + 63) / 64 * 64) {
        dyn_half *= 2;
    }
    p.down_h_buffers =
        hbuf_max >= 3 && p.down_h_offset + al(3 * p.down_h_buffer_tiles * p.h_tile_bytes) + out_bytes + 2048 <= budget
            ? 3
            : 2;
    p.down_output_offset = p.down_h_offset + al(p.down_h_buffers * p.down_h_buffer_tiles * p.h_tile_bytes);
    const uint32_t dn_bytes = std::min(p.down_output_offset + out_bytes + 2048, budget);
    TT_FATAL(
        p.down_output_offset + al(pcd * 2048) + 2048 <= budget, "flat_routed_expert: down core arena does not fit");
    // gate/up: h_local (CB 3: hbuf x MT x hpc h tiles) and the pack CB (16: one bf16 tile) after the x ring
    p.pack_cb_offset =
        p.h_local_offset + al(p.down_h_buffers * p.row_tiles_per_sub_block * p.h_tiles_per_core * p.h_tile_bytes);
    p.partial_offset = p.pack_cb_offset + al(2048);
    const uint32_t partial_bytes = p.gate_up_k_split > 1 ? 3 * al(p.partial_slots * 2 * 2048) : 0;
    const uint32_t gu_bytes = p.partial_offset + partial_bytes;
    {  // (CBs 6 / 7, as the program factory sizes them: schedule_page_bytes, 4 x schedule_scratch_bytes)
        const uint32_t se_max_e = p.experts_per_chip <= 16 ? 16 : (p.experts_per_chip <= 32 ? 32 : 64);
        p.schedule_page_bytes = se_max_e == 16 ? 512 : (se_max_e == 32 ? 1024 : 2048);
        p.dynamic_counts_bytes = 4 * dyn_half;
        p.static_l1_bytes = 0;  // (every CB is in the arena)
    }
    if (x_ring != 0 && gu_bytes > budget) {  // (a ring the search tries: too large, quietly - an arena past budget)
        p.arena_tiles = budget / 2048 + 1;
        return p;
    }
    TT_FATAL(gu_bytes <= budget, "flat_routed_expert: gate/up core arena does not fit");
    for (uint32_t t : {32u, 16u, 8u}) {
        if (p.hidden_tiles % t == 0 && t % kKBlk == 0) {
            p.super_block_tiles = t;
            break;
        }
    }
    p.row_segment_bytes = p.super_block_tiles * 64;
    p.super_blocks = p.hidden_tiles / p.super_block_tiles;
    p.super_block_offset = al(kRmChunks * 32 * p.row_segment_bytes);
    p.relay_landing_offset =
        p.super_block_offset + al(kSbSlots * p.row_tiles_per_sub_block * p.super_block_tiles * p.x_tile_bytes);
    // x read once by the helpers: two rectangles full of gate/up cores on the snakes, one helper each - each helper
    // reads / tilizes half of x (super-blocks g % 2 == k) and writes every super-block into both primaries' landing
    // rings (2 slots each); the primaries read nothing and feed only their own snake. x leaves DRAM once and no relay
    // sends more than a primary did before (GLM-5.3 / GLM-Flash / K3 / K2.7 at Galaxy loads 522 / 380 / 1216 / 807 ->
    // 483 / 355 / 1181 / 749 us, never slower at M 32..1024 or under six routings)
    for (uint32_t k = 0; k < 2; ++k) {
        const auto [x0, x1, y0, y1] = p.gate_up_rectangles[k];
        uint32_t n = 0;
        for (const auto& c : p.gate_up_cores) {
            n += p.rectangle_of(c) == k;
        }
        TT_FATAL(
            n == (x1 - x0 + 1) * (y1 - y0 + 1),
            "flat_routed_expert: gate/up rectangle {} is not full ({} of {} cores): the x snakes need full rectangles",
            k,
            n,
            (x1 - x0 + 1) * (y1 - y0 + 1));
    }
    const uint32_t relay_bytes = p.relay_landing_offset + al(2 * p.relay_landing_slots * p.row_tiles_per_sub_block *
                                                             p.super_block_tiles * p.x_tile_bytes);
    TT_FATAL(relay_bytes <= budget, "flat_routed_expert: relay arena does not fit");
    // CBs 6 / 7 at one offset on every arena core, past every role's bytes (in arena_tiles: the caller's fit to the
    // budget counts them)
    p.schedule_page_offset = al(std::max({gu_bytes, dn_bytes, relay_bytes}));
    p.dynamic_counts_offset = p.schedule_page_offset + al(p.schedule_page_bytes);
    p.arena_tiles = (p.dynamic_counts_offset + al(p.dynamic_counts_bytes) + 2047) / 2048;
    // (MEASUREMENT ONLY, FLAT_PSEUDO_PORTS: 16 KB more arena - the pseudo combine's y writer words, at its old end)
    if (exp_env("FLAT_PSEUDO_PORTS") > 0) {
        p.arena_tiles += 8;
    }
    // (MEASUREMENT ONLY, FLAT_BANK_PACE set: one tile more - the gate/up bank pacing words, at its old end)
    if (std::getenv("FLAT_BANK_PACE") != nullptr) {
        p.arena_tiles += 1;
    }
    p.gate_up_arena_bytes = gu_bytes;
    p.down_arena_bytes = dn_bytes;
    p.relay_arena_bytes = relay_bytes;
    p.relay_stride = 1 + p.helper_relays_per_primary;
    p.gate_up_weight_region_bytes = p.experts_per_chip * p.gate_up_k_blocks * p.gate_up_cores_per_weight_slot *
                                    p.weight_block_tiles * p.weight_tile_bytes;
    // The down cores' weight blocks: each core's dram_banks positions (block k at position k % banks) in the bank(s)
    // nearest it, every bank the same down bytes (columns x positions). The down reads' rate is set by their NOC0
    // distance to the bank, not by how many cores share a bank. Two passes over the (hops, bank, core) pairs, nearest
    // first. 1: whole cores, at most ND / banks a bank; 2: the cores left, a pair giving the core's next positions to
    // the bank while the bank has room (each bank: the columns x positions of an even share). Positions left (uneven
    // columns) go to the least loaded banks. Every bank then holds its whole cores' regions from slot 0 and the split
    // cores' at one level: the DRAM footprint is that of every core rotating over all banks.
    {
        const uint32_t banks = p.dram_banks;
        TT_FATAL(banks >= 1 && banks <= 8 && banks == nbanks, "flat_routed_expert: down bank patterns hold 8 banks");
        std::vector<std::vector<uint32_t>> pat(ND, std::vector<uint32_t>(banks, 0));
        uint32_t total = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            total += p.down_columns_per_core[d] * banks;
        }
        const auto capb = even_caps(total);
        const uint32_t whole = ND / banks;
        std::vector<uint32_t> load(banks, 0), next(ND, 0), cores_in(banks, 0);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;
        for (uint32_t b = 0; b < banks; ++b) {
            for (uint32_t d = 0; d < ND; ++d) {
                pairs.emplace_back(bank_hops(b, p.down_cores[d]), b, d);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, b, d] : pairs) {
            const uint32_t w = p.down_columns_per_core[d] * banks;
            if (next[d] == 0 && cores_in[b] < whole && load[b] + w <= capb[b]) {
                std::fill(pat[d].begin(), pat[d].end(), b);
                next[d] = banks;
                load[b] += w;
                ++cores_in[b];
            }
        }
        for (const auto& [h, b, d] : pairs) {
            const uint32_t w = p.down_columns_per_core[d];
            while (next[d] < banks && load[b] + w <= capb[b]) {
                pat[d][next[d]++] = b;
                load[b] += w;
            }
        }
        for (uint32_t d = 0; d < ND; ++d) {
            while (next[d] < banks) {
                uint32_t b = 0;  // (the bank furthest under its cap)
                for (uint32_t bb = 1; bb < banks; ++bb) {
                    if (int(capb[bb]) - int(load[bb]) > int(capb[b]) - int(load[b])) {
                        b = bb;
                    }
                }
                pat[d][next[d]++] = b;
                load[b] += p.down_columns_per_core[d];
            }
        }
        // Regions of one position's blocks (a core's ceil(blocks / banks) blocks, the widest core's): a core with c
        // positions in a bank takes c consecutive regions (slots) there, from one slot u in all of its banks.
        // Single-bank cores first, each bank filled from slot 0.
        p.down_bank_pattern.assign(ND, 0);
        p.down_weight_slot.assign(ND, 0);
        uint32_t region_tiles = 0;
        for (uint32_t d = 0; d < ND; ++d) {
            const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(
                               p.down_columns_per_core[d], p.intermediate_tiles),
                           nb = p.experts_per_chip * (p.intermediate_tiles / kd);
            region_tiles = std::max(region_tiles, (nb + banks - 1) / banks * kd * p.down_columns_per_core[d]);
            uint32_t v = 0;
            for (uint32_t j = 0; j < banks; ++j) {
                v |= pat[d][j] << (4 * j);
            }
            p.down_bank_pattern[d] = v;
        }
        std::vector<uint32_t> fill(banks, 0), order(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            order[d] = d;
        }
        auto banks_of = [&](uint32_t d) { return std::set<uint32_t>(pat[d].begin(), pat[d].end()).size(); };
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return banks_of(a) < banks_of(b); });
        for (const uint32_t d : order) {
            std::map<uint32_t, uint32_t> count;  // positions a bank
            for (const uint32_t b : pat[d]) {
                ++count[b];
            }
            uint32_t u = 0;
            for (const auto& [b, c] : count) {
                u = std::max(u, fill[b]);
            }
            for (const auto& [b, c] : count) {
                fill[b] = std::max(fill[b], u + c);
            }
            p.down_weight_slot[d] = u;
            p.down_weight_slot_count = std::max(p.down_weight_slot_count, *std::max_element(fill.begin(), fill.end()));
        }
        p.down_weight_region_bytes = region_tiles * p.weight_tile_bytes;
    }
    p.coordinator_cores.push_back(p.down_cores[0]);

    // ---- down chains: D_CH chains through the down cores ----
    {
        std::vector<uint32_t> ids(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            ids[d] = d;
        }
        // (MEASUREMENT FLAT_DN_NOC_SWAP=1: the h chain on NOC0, its order by NOC0 hops)
        for (const auto& seg : chains(
                 ids,
                 p.down_cores,
                 phys,
                 p.down_chains,
                 exp_env("FLAT_DN_NOC_SWAP") == 1 || exp_env("FLAT_H_ORDER0") == 1 ? 0 : 1)) {
            p.down_chain_heads.push_back(seg.front());
            for (size_t i = 0; i + 1 < seg.size(); ++i) {
                p.down_chain_successor[seg[i]] = seg[i + 1];
                p.down_chain_predecessor[seg[i + 1]] = seg[i];
            }
        }
    }
    return p;
}
}  // namespace plan_detail

FlatRoutedExpertPlan make_flat_routed_expert_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const FlatRoutedExpertConfig& cfg) {
    // The arena's budget a core: the allocator's L1 bank, or less (layout.arena_bytes: the MoE block's combine arena).
    // The plan fits it keeping the 128-row sub-blocks first - 3 down-core h buffers, then 2 - and only then halves the
    // sub-block rows (GLM-5.3 at Galaxy loads, flat us uniform / hot: 128 rows + 2 h buffers 531.5 / 540.2, 64 rows + 3
    // 532.0 / 563.2 - and 128 rows + 3 do not fit the block's arena at 8x4 chunk 5120)
    const uint32_t bank = static_cast<uint32_t>(mesh_device.allocator()->get_bank_size(tt::tt_metal::BufferType::L1));
    const int32_t want = cfg.layout.arena_bytes;
    const uint32_t budget = want > 0 ? std::min<uint32_t>(bank, static_cast<uint32_t>(want)) : bank;
    std::string tried;
    for (uint32_t mt = MT_MAX; mt >= 1; mt /= 2) {
        for (uint32_t hbuf : {3u, 2u}) {
            try {
                auto p = make_plan(mesh_device, cfg, budget, mt, hbuf);
                if (p.arena_tiles * 2048 <= budget) {
                    // the x ring grown into the leftover L1 while the sub-block rows and h buffers stay (with row
                    // passes the ring holds a whole sub-block: each block past it lets the next sub-block's x in during
                    // the first pass; GLM-5.3 4x4 M 320 on a p150: 24 / 26 / 28 blocks 1258 / 1227 / 1217 us). Pair
                    // splits only: the 16-column-unit ones lose (p150, filled vs not: GLM-5.3 4x4 10240 -3.3%, 8x4 5120
                    // hot -3.2%, 8x4 10240 -2.6%; M3 +2.4%, K3 4x4 2560 +1.5%, V4.1-Flash hot +1.0%) (MEASUREMENT ONLY:
                    // FLAT_NO_X_RING_FILL=1 - the A/B of the fill)
                    if (cfg.layout.x_ring_fill && p.gate_up_row_passes && p.units_per_core == 0 &&
                        exp_env("FLAT_NO_X_RING_FILL") != 1) {
                        for (uint32_t xs = p.x_ring_blocks + 1; xs <= 2 * p.gate_up_k_blocks; ++xs) {
                            try {
                                auto q = make_plan(mesh_device, cfg, budget, mt, hbuf, xs);
                                if (q.arena_tiles * 2048 > budget || !q.gate_up_row_passes ||
                                    q.row_tiles_per_sub_block != p.row_tiles_per_sub_block ||
                                    q.down_h_buffers != p.down_h_buffers) {
                                    break;
                                }
                                p = std::move(q);
                            } catch (const std::exception&) {
                                break;
                            }
                        }
                    }
                    return p;
                }
                tried += fmt::format(
                    "{}{} rows {} h buffers: {} B",
                    tried.empty() ? "" : "; ",
                    p.row_tiles_per_sub_block * 32,
                    p.down_h_buffers,
                    p.arena_tiles * 2048);
                // (fewer rows than mt: the rows a sub-block were already at their least)
                mt = std::min(mt, p.row_tiles_per_sub_block);
            } catch (const std::exception& e) {
                tried += fmt::format(
                    "{}{} rows {} h buffers: {}",
                    tried.empty() ? "" : "; ",
                    mt * 32,
                    hbuf,
                    std::string(e.what()).substr(0, 160));
            }
        }
    }
    TT_THROW("flat_routed_expert: no plan fits the arena's {} B a core ({})", budget, tried);
}
std::shared_ptr<const FlatRoutedExpertPlan> flat_routed_expert_plan(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const FlatRoutedExpertConfig& c) {
    // (the plan ignores the program-only fields: activation, y formats, fidelity, the combine overlap)
    using Key = std::
        tuple<int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, uint32_t, std::vector<uint32_t>, uint32_t>;
    // (MEASUREMENT ONLY: the relay placement switches - FLAT_X_NOC1=2, FLAT_RELAY_HN=1 - plan apart)
    const auto env_relays = [] {
        const char* xn = std::getenv("FLAT_X_NOC1");
        const char* hn = std::getenv("FLAT_RELAY_HN");
        return uint32_t(xn != nullptr && xn[0] == '2') | (uint32_t(hn != nullptr && hn[0] == '1') << 1);
    }();
    static std::mutex mu;
    static std::map<Key, std::shared_ptr<const FlatRoutedExpertPlan>> cache;
    const Key key{
        mesh_device.id(),
        static_cast<uint32_t>(mesh_device.shape().mesh_size()),
        c.hidden,
        c.intermediate,
        c.experts_per_chip,
        c.num_global_experts,
        c.max_tokens,
        c.weights_bf8,
        c.pin,
        c.layout.key(),
        env_relays};
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it == cache.end()) {
        auto plan = std::make_shared<const FlatRoutedExpertPlan>(make_flat_routed_expert_plan(mesh_device, c));
        log_debug(
            tt::LogOp,
            "flat_routed_expert plan ({}): gate/up row passes {} sub-block rows {}",
            c.layout.str(),
            plan->gate_up_row_passes,
            plan->row_tiles_per_sub_block * 32);
        it = cache.emplace(key, std::move(plan)).first;
    }
    return it->second;
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
