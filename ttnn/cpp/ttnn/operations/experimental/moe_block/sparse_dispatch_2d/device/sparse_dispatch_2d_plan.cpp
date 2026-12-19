// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d_plan.hpp"

#include <algorithm>
#include <set>
#include <utility>

#include <tt_stl/assert.hpp>

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

namespace sparse_dispatch_2d_detail {

// The other axis's directions (+, -) of direction d.
std::pair<Dir, Dir> axis_dirs(Dir d) {
    return is_x(d) ? std::pair{Dir::YPlus, Dir::YMinus} : std::pair{Dir::XPlus, Dir::XMinus};
}

bool has_port(const MeshPlan& plan, ChipCoord chip, Dir d) {
    return plan.chips.at(chip)[static_cast<size_t>(d)].has_value();
}

}  // namespace sparse_dispatch_2d_detail

void validate_dispatch_axes(const MeshTopology& topo) {
    // Each ring needs two byte entries per destination mask. A 12-chip ring
    // alone would consume all 8 KiB of Blackhole BRISC/NCRISC local memory.
    constexpr uint32_t max_ring = 11;
    constexpr uint32_t max_line = sparse_dispatch_2d_layout::kMaxAxisHops + 1;
    TT_FATAL(
        topo.C <= (topo.wrap_x ? max_ring : max_line) && topo.R <= (topo.wrap_y ? max_ring : max_line),
        "sparse_dispatch_2d: {}x{} mesh exceeds the limit of {} chips per ring or {} per line",
        topo.R,
        topo.C,
        max_ring,
        max_line);
}

uint32_t axis_hops(uint32_t size, bool wrap, const std::vector<uint8_t>& ring) {
    if (!wrap) {
        return size - 1;
    }
    namespace lay = sparse_dispatch_2d_layout;
    uint32_t longest = 0;
    for (uint8_t entry : ring) {
        longest = std::max({longest, lay::kSpanForward.get(entry), lay::kSpanBackward.get(entry)});
    }
    return longest;
}

PortWiring wiring(const MeshPlan& plan, ChipCoord chip, Dir d) {
    using namespace sparse_dispatch_2d_detail;
    const auto& topo = plan.topo;
    const auto& port = plan.chips.at(chip)[static_cast<size_t>(d)];
    TT_FATAL(port.has_value(), "sparse_dispatch_2d: chip ({}, {}) has no port {}", chip.r, chip.c, dir_name(d));
    const auto [pa, ma] = axis_dirs(d);
    PortWiring w;
    const auto behind = topo.neighbor(chip, opposite(d));
    if (behind && has_port(plan, *behind, d)) {
        w.ring_mask |= 1;
    }
    const auto src_plus = topo.neighbor(chip, ma);  // a row moving + arrives from the - side
    if (src_plus && has_port(plan, *src_plus, pa)) {
        w.ring_mask |= 2;
    }
    const auto src_minus = topo.neighbor(chip, pa);
    if (src_minus && has_port(plan, *src_minus, ma)) {
        w.ring_mask |= 4;
    }
    const ChipCoord peer = port->peer;
    const uint32_t k_turn = is_plus(d) ? 1 : 2;  // (ring 1 at the neighbour if this port moves rows +, else ring 2)
    const std::array<std::pair<Dir, uint32_t>, 3> targets = {{{d, 0}, {pa, k_turn}, {ma, k_turn}}};
    for (size_t s = 0; s < 3; ++s) {
        const auto [t, k] = targets[s];
        const uint32_t on = has_port(plan, peer, t) ? 1 : 0;
        w.streams[s] = StreamWiring{.on = on, .target = t, .ring = k};
    }
    return w;
}

std::vector<tt::tt_metal::CoreRange> port_cell_ranges(const PortCores& cores) {
    std::set<std::pair<size_t, size_t>> seen;
    std::vector<tt::tt_metal::CoreRange> ranges;
    for (const auto& [key, core] : cores) {
        if (seen.emplace(core.x, core.y).second) {
            ranges.emplace_back(core, core);
        }
    }
    return ranges;
}

CbSizes cb_sizes(
    uint32_t manifest_entries, uint32_t row_bytes, uint32_t plan_bytes, uint32_t group, uint32_t manifest_batch) {
    return CbSizes{
        .rows = 2 * group * row_bytes,
        .meta = 2 * group * META_PAGE,
        .plan = plan_bytes,
        .stage = 3 * manifest_batch * sparse_dispatch_2d_layout::kEntryBytes,
        .manifest = manifest_entries * sparse_dispatch_2d_layout::kEntryBytes,
    };
}

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
