// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_plan.hpp"

#include <algorithm>
#include <cmath>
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
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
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
std::pair<uint32_t, bool> gu_dst(uint32_t np, uint32_t ht, uint32_t x_slots, bool units = false) {
    // (np: the gate/up width in pairs; a units width w is w / 2 rounded up)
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

// Weight slots of the gate/up cores balanced by NOC0 link load: per_slot (the nearest-first placement) permuted so the
// busiest NOC0 link carries the least weight traffic, then the least sum of squared link loads, then the fewest cores
// off their bank's row. Every weight read response travels NOC0 from its bank's anchor east along the anchor's row,
// then south down the core's column; the model counts on every link the gate/up cores' reads (1 each: a core reads as
// many bytes as its slot's other cores) and the down cores' (down_load[d] each, spread evenly over the banks). A core
// off its bank's row (its responses turn south) read about half as fast as one on it on M3 even on lightly loaded
// links, so each costs as much as a busy link. Swaps of two cores of different slots, annealed (a fixed seed: the same
// plan on every host). pos: a core's NOC0 position (column, row) on the NX x NY torus.
void balance_gate_up_slots(
    std::vector<std::vector<uint32_t>>& per_slot,
    const std::vector<Core>& anchors,
    const std::vector<Core>& gu_all,
    const std::vector<Core>& down,
    const std::vector<double>& down_load,
    const std::function<std::pair<int, int>(const Core&)>& pos) {
    const uint32_t n_slots = per_slot.size(), n_banks = anchors.size();
    std::vector<double> load(NOC_X * NOC_Y * 2, 0.0);
    // the links of the response path from anchor a to core c: east along a's row, then south down c's column
    const auto for_path = [&](const Core& a, const Core& c, const auto& fn) {
        const auto [ax, ay] = pos(a);
        const auto [cx, cy] = pos(c);
        for (int x = ax; x != cx; x = (x + 1) % NOC_X) {
            fn((x * NOC_Y + ay) * 2);
        }
        for (int y = ay; y != cy; y = (y + 1) % NOC_Y) {
            fn((cx * NOC_Y + y) * 2 + 1);
        }
    };
    for (uint32_t d = 0; d < down.size(); ++d) {
        for (const auto& a : anchors) {
            for_path(a, down[d], [&](int l) { load[l] += down_load[d] / n_banks; });
        }
    }
    std::vector<uint32_t> slot_of, core_of;  // the placed cores (slot-major) and their slots
    for (uint32_t r = 0; r < n_slots; ++r) {
        for (uint32_t ci : per_slot[r]) {
            slot_of.push_back(r);
            core_of.push_back(ci);
        }
    }
    const auto off_row = [&](uint32_t r, uint32_t ci) { return pos(anchors[r]).second != pos(gu_all[ci]).second; };
    double sumsq = 0.0;
    int off = 0;
    for (uint32_t i = 0; i < core_of.size(); ++i) {
        for_path(anchors[slot_of[i]], gu_all[core_of[i]], [&](int l) { load[l] += 1.0; });
        off += off_row(slot_of[i], core_of[i]);
    }
    for (double v : load) {
        sumsq += v * v;
    }
    constexpr double kMax = 1e5, kOffRow = 2000.0;
    const auto cost = [&] { return kMax * *std::max_element(load.begin(), load.end()) + sumsq + kOffRow * off; };
    // core i's flow out (sign -1) or in (+1)
    const auto move = [&](uint32_t i, double sign) {
        for_path(anchors[slot_of[i]], gu_all[core_of[i]], [&](int l) {
            sumsq += 2.0 * sign * load[l] + 1.0;
            load[l] += sign;
        });
        off += int(sign) * int(off_row(slot_of[i], core_of[i]));
    };
    double cur = cost(), best = cur, temp = 5000.0;
    std::vector<uint32_t> best_core = core_of;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    const auto next = [&] {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    const uint32_t n = core_of.size();
    for (uint32_t it = 0; it < 100000 && n > 1; ++it) {
        const uint32_t i = next() % n, j = next() % n;
        const double u = double(next() >> 11) / double(1ull << 53);
        temp = std::max(50.0, temp * 0.99997);
        if (slot_of[i] == slot_of[j]) {
            continue;
        }
        move(i, -1.0);
        move(j, -1.0);
        std::swap(core_of[i], core_of[j]);
        move(i, 1.0);
        move(j, 1.0);
        const double c = cost();
        if (c <= cur || u < std::exp((cur - c) / temp)) {
            cur = c;
            if (cur < best) {
                best = cur;
                best_core = core_of;
            }
        } else {  // (undo)
            move(i, -1.0);
            move(j, -1.0);
            std::swap(core_of[i], core_of[j]);
            move(i, 1.0);
            move(j, 1.0);
        }
    }
    for (uint32_t r = 0, i = 0; r < n_slots; ++r) {
        for (auto& ci : per_slot[r]) {
            ci = best_core[i++];
        }
    }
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
    uint32_t hbuf_max) {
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
    for (uint32_t per = (tiles + 63) / 64; per <= 8 && !found; ++per) {
        if (tiles % per != 0 || (tiles / per) % slots != 0) {
            continue;
        }
        const uint32_t np = per / 2;
        const bool pairs = per % 2 == 0 && p.intermediate_tiles % np == 0 && (p.intermediate_tiles / np) % slots == 0;
        for (uint32_t xs : {24u, 16u, 12u}) {
            const uint32_t dst =
                pairs ? gu_dst(np, p.hidden_tiles, xs).first : gu_dst((per + 1) / 2, p.hidden_tiles, xs, true).first;
            const uint32_t mt_ = std::min(dst / per, mt_max);
            // (a gate/up core's arena: the weight ring and the x ring)
            if (mt_ >= 1 &&
                2 * p.hidden_tiles * per * p.weight_tile_bytes + xs * mt_ * kKBlk * p.x_tile_bytes <= budget) {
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
    p.h_tiles_per_core = p.units_per_core ? (p.units_per_core + 1) / 2 : p.gate_up_pairs_per_core;
    p.column_groups = p.units_per_core ? 2 * p.intermediate_tiles / p.units_per_core
                                       : p.intermediate_tiles / p.gate_up_pairs_per_core;
    // A split of fewer gate/up cores than the fixed rectangles' 64 (V4.1-Flash: 48), or units not exactly 64: shape the
    // rectangles to the split, so the cores left over do down work
    const bool auto_shape = p.column_groups < 64 || (p.units_per_core && p.column_groups != 64);
    if (auto_shape) {  // rectangles of exactly the split's cores (aw columns x hA + bw columns x hB)
        const uint32_t aw_max = east0 - a_x0, bw_cap = std::min<uint32_t>(4u, uint32_t(grid.x) - b_x0);
        const uint32_t want = p.column_groups;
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
    std::tie(p.gate_up_dst_tiles, p.gate_up_row_passes) =
        gu_dst((p.gate_up_weight_tiles_per_row + 1) / 2, p.hidden_tiles, p.x_ring_blocks, p.units_per_core != 0);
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
    TT_FATAL(
        p.row_tiles_per_sub_block * p.gate_up_weight_tiles_per_row <= p.gate_up_dst_tiles,
        "flat_routed_expert: sub-block split");
    const uint32_t m_pad = (p.max_tokens_per_expert + p.row_tiles_per_sub_block * 32 - 1) /
                           (p.row_tiles_per_sub_block * 32) * p.row_tiles_per_sub_block * 32;
    p.helper_relays_per_primary = 1;
    p.relay_landing_slots = 2;  // (two landing rings a primary: the helpers feed both)
    // the down weight ring: two whole experts with pinning (the pinned schedule's regions), else 1.5
    p.down_weight_ring_experts = cfg.pin ? 2.0f : 1.5f;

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
    const uint32_t rx_w = 1, rx_e = east + 1;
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
    uint32_t ND = p.down_cores.size();
    const uint32_t n_slots = p.dram_banks;  // (weight slot r: bank r)
    p.gate_up_weight_slots = n_slots;
    p.sub_blocks_per_expert = m_pad / (p.row_tiles_per_sub_block * 32);
    p.sub_blocks_per_chip = p.experts_per_chip * p.sub_blocks_per_expert;
    p.gate_up_k_blocks = p.hidden_tiles / kKBlk;
    p.weight_block_tiles = kKBlk * p.gate_up_weight_tiles_per_row;
    p.column_groups_per_weight_slot = p.column_groups / p.gate_up_weight_slots;
    p.gate_up_cores_per_weight_slot = p.column_groups_per_weight_slot;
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
    const auto coord = flat_reference_coord(mesh_device);
    const auto hop0 = [&](const Core& a, const Core& b) {
        return int(tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
            &mesh_device, coord, a, b, tt::tt_metal::NOC::NOC_0));
    };
    std::vector<std::vector<uint32_t>> per_slot(n_slots);
    std::vector<bool> placed(gu_all.size(), false);
    {
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> pairs;  // (hops, slot, core)
        for (uint32_t r = 0; r < n_slots; ++r) {
            for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
                pairs.emplace_back(hop0(opt.at(r), gu_all[ci]), r, ci);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        for (const auto& [h, r, ci] : pairs) {
            if (!placed[ci] && per_slot[r].size() < p.gate_up_cores_per_weight_slot) {
                per_slot[r].push_back(ci);
                placed[ci] = true;
            }
        }
    }
    // M3 (H 6144, I 3072) and MiMo-V2.6-Flash (H 4096, I 2048), the shapes measured (on a LoudBox's chips): the slots
    // balanced by NOC0 link load (balance_gate_up_slots), and the cores on their bank's row reading one piece at a
    // time, the rest gate_up_reads_in_flight - the banks then serve the cores off their row (their responses turn
    // south) more. Flat us at the 2x4 load: M3 c5120 / c2048 nearest-first 1405 / 1289, balanced 1294 / 1163, + the
    // row depths 1248 / 1126; MiMo c5120 (one-piece blocks), the real layer's busiest chip / a random-routing chip
    // 1322 / 1220 -> 1257 / 1164 balanced -> 1248 / 1149 with the row depths (no off-row penalty in the cost: 1309 /
    // 1200; the row depths without the balancing: no gain). Other shapes keep the nearest-first slots, every core
    // gate_up_reads_in_flight.
    const bool balanced =
        (cfg.hidden == 6144 && cfg.intermediate == 3072) || (cfg.hidden == 4096 && cfg.intermediate == 2048);
    // a core's NOC0 position from logical (0, 0)'s column and row (harvesting-aware: the hops along its row / column)
    const auto noc0_pos = [&](const Core& c) { return std::pair{hop0(Core(0, c.y), c), hop0(Core(c.x, 0), c)}; };
    if (balanced) {
        std::vector<double> down_load(ND);
        for (uint32_t d = 0; d < ND; ++d) {  // (a down core's weight bytes an expert over a gate/up core's)
            down_load[d] = double(p.intermediate_tiles * p.down_columns_per_core[d]) /
                           double(p.hidden_tiles * p.gate_up_weight_tiles_per_row);
        }
        const std::vector<Core> anchors(opt.begin(), opt.begin() + n_slots);
        balance_gate_up_slots(per_slot, anchors, gu_all, p.down_cores, down_load, noc0_pos);
    }
    for (uint32_t r = 0; r < n_slots; ++r) {
        for (uint32_t ci : per_slot[r]) {
            p.gate_up_cores.push_back(gu_all[ci]);
            const bool on_row = noc0_pos(gu_all[ci]).second == noc0_pos(opt.at(r)).second;
            p.gate_up_read_depth.push_back(balanced && on_row ? 1 : FlatRoutedExpertPlan::gate_up_reads_in_flight);
        }
    }
    for (uint32_t ci = 0; ci < gu_all.size(); ++ci) {
        if (!placed[ci]) {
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
    const uint32_t gu_bytes = p.pack_cb_offset + al(2048);
    {  // (CBs 6 / 7, as the program factory sizes them: schedule_page_bytes, 4 x schedule_scratch_bytes)
        const uint32_t se_max_e = p.experts_per_chip <= 16 ? 16 : (p.experts_per_chip <= 32 ? 32 : 64);
        p.schedule_page_bytes = se_max_e == 16 ? 512 : (se_max_e == 32 ? 1024 : 2048);
        p.dynamic_counts_bytes = 4 * dyn_half;
        p.static_l1_bytes = 0;  // (every CB is in the arena)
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
    p.gate_up_arena_bytes = gu_bytes;
    p.down_arena_bytes = dn_bytes;
    p.relay_arena_bytes = relay_bytes;
    p.relay_stride = 1 + p.helper_relays_per_primary;
    p.gate_up_weight_region_bytes = p.experts_per_chip * p.gate_up_k_blocks * p.column_groups_per_weight_slot *
                                    p.weight_block_tiles * p.weight_tile_bytes;
    // The down cores' weight reads rotate over the DRAM banks instead of one bank per core (bank-pinned streams ran
    // at 55% of DRAM peak alone, rotating 65%). Bit-identical. Kimi K2.7 / GLM 5.3 us per expert at M 32 / 128: 62.3 /
    // 72.3 -> 58.2 / 68.7, 54.3 / 63.9 -> 51.2 / 61.4; none at M >= 512.
    {
        uint32_t sub = 0;  // tiles: a core's share of one bank, the widest core's
        for (uint32_t d = 0; d < p.down_cores.size(); ++d) {
            const uint32_t kd = FlatRoutedExpertPlan::down_k_block_tiles(
                               p.down_columns_per_core[d], p.intermediate_tiles),
                           nb = p.experts_per_chip * (p.intermediate_tiles / kd);
            sub = std::max(sub, (nb + p.dram_banks - 1) / p.dram_banks * kd * p.down_columns_per_core[d]);
        }
        p.down_weight_region_bytes = sub * p.weight_tile_bytes;
    }
    p.coordinator_cores.push_back(p.down_cores[0]);

    // ---- down chains: D_CH chains through the down cores ----
    {
        std::vector<uint32_t> ids(ND);
        for (uint32_t d = 0; d < ND; ++d) {
            ids[d] = d;
        }
        for (const auto& seg : chains(ids, p.down_cores, phys, p.down_chains, 1)) {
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
        tuple<int, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, uint32_t, std::vector<uint32_t>>;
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
        c.layout.key()};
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
