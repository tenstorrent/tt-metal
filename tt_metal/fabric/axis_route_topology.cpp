// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "axis_route_topology.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph_descriptor.hpp>

#include "protobuf/mesh_graph_descriptor.pb.h"

namespace tt::tt_fabric {

std::optional<RoutingDirection> axis_edge_direction(
    const MeshGraph& mesh_graph, MeshId mesh_id, int axis, int ortho, int row_a, int row_b) {
    const auto coord = [&](int row) { return axis == 0 ? MeshCoordinate(row, ortho) : MeshCoordinate(ortho, row); };
    const auto& conn = mesh_graph.get_intra_mesh_connectivity()[*mesh_id];
    const ChipId chip_a = mesh_graph.coordinate_to_chip(mesh_id, coord(row_a));
    const auto it = conn[chip_a].find(mesh_graph.coordinate_to_chip(mesh_id, coord(row_b)));
    return it == conn[chip_a].end() ? std::nullopt : std::optional{it->second.port_direction};
}

namespace {

constexpr int kNone = AxisRouteTopology::kNone;

struct Pattern {
    int step = 0;
    int start = 0;
    // Declared tiling wrap, unset when the descriptor leaves it to the dimension.
    std::optional<bool> declared_wrap;
    bool wraps = false;
    std::vector<std::pair<int, int>> blocks;  // {first, last} row of each block, in block order
};

// Block tiling for one declared pattern. Mirrors expand_express_link_edges in mesh_graph.cpp: a block
// straddling the boundary wraps when the pattern wraps and is dropped otherwise.
void fill_blocks(Pattern& pattern, MeshId mesh_id, int len) {
    TT_FATAL(
        pattern.step >= 2 && len % pattern.step == 0,
        "AxisRouteTopology: mesh M{} express step {} does not tile axis length {}",
        *mesh_id,
        pattern.step,
        len);
    for (int k = 0; k < len / pattern.step; k++) {
        const int first = pattern.start + k * pattern.step;
        const int last = first + pattern.step - 1;
        if (!pattern.wraps && last >= len) {
            continue;
        }
        pattern.blocks.emplace_back(first % len, last % len);
    }
    TT_FATAL(
        !pattern.blocks.empty(),
        "AxisRouteTopology: mesh M{} express pattern (start {}, step {}) tiles no block",
        *mesh_id,
        pattern.start,
        pattern.step);
}

// Declared express-link patterns for one mesh, ascending by step. Empty when the mesh declares none.
std::vector<Pattern> read_patterns(const MeshGraph& mesh_graph, MeshId mesh_id, int& axis) {
    std::vector<Pattern> patterns;
    if (!mesh_graph.get_mesh_graph_descriptor_path().has_value()) {
        return patterns;
    }
    const auto& mgd = mesh_graph.get_mesh_graph_descriptor();
    const proto::MeshDescriptor* desc = nullptr;
    for (const auto& id : mgd.all_meshes()) {
        const auto& instance = mgd.get_instance(id);
        if (instance.local_id == *mesh_id && std::holds_alternative<const proto::MeshDescriptor*>(instance.desc)) {
            desc = std::get<const proto::MeshDescriptor*>(instance.desc);
            break;
        }
    }
    if (desc == nullptr) {
        return patterns;
    }
    for (const auto& express : desc->express_links()) {
        const int declared_axis = static_cast<int>(express.dim_idx());
        TT_FATAL(
            axis == kNone || axis == declared_axis,
            "AxisRouteTopology: a mesh must not define express links on multiple axes; mesh M{} uses dims {} and {}",
            *mesh_id,
            axis,
            declared_axis);
        axis = declared_axis;
        Pattern pattern;
        pattern.step = static_cast<int>(express.pattern().step());
        pattern.start = static_cast<int>(express.pattern().start());
        if (express.wrap() != proto::TorusTopology::INVALID_TYPE) {
            pattern.declared_wrap = express.wrap() == proto::TorusTopology::RING;
        }
        patterns.push_back(std::move(pattern));
    }
    std::sort(patterns.begin(), patterns.end(), [](const Pattern& a, const Pattern& b) { return a.step < b.step; });
    return patterns;
}

bool has_realized_express_edges(const MeshGraph& mesh_graph, MeshId mesh_id) {
    const auto& connectivity = mesh_graph.get_intra_mesh_connectivity()[*mesh_id];
    for (const auto& edges_by_destination : connectivity) {
        for (const auto& [_, edge] : edges_by_destination) {
            if (edge.port_direction == RoutingDirection::Z) {
                return true;
            }
        }
    }
    return false;
}

// Whether the axis closes at the mesh level. Only an ORDINARY end edge counts: a chord may also join
// the first and last row (a block of width len does exactly that) and that is not a cardinal wrap.
bool axis_wraps(const MeshGraph& mesh_graph, MeshId mesh_id, int axis, int len) {
    if (len <= 2) {
        return false;
    }
    const auto dir = axis_edge_direction(mesh_graph, mesh_id, axis, 0, 0, len - 1);
    return dir.has_value() && *dir != RoutingDirection::Z;
}

std::vector<int> canonicalize(std::vector<int> cycle) {
    std::rotate(cycle.begin(), std::min_element(cycle.begin(), cycle.end()), cycle.end());
    std::vector<int> reflected{cycle.front()};
    reflected.insert(reflected.end(), cycle.rbegin(), cycle.rend() - 1);
    return std::min(cycle, reflected);
}

// RING axis: the ring is the rows this pattern does not skip, in coordinate order. Consecutive members
// are joined either by an ordinary edge or by the chord across the block between them, and the axis
// wrap closes it. Block endpoints alone would only work where the blocks tile the whole axis.
std::vector<int> pattern_cycle(const Pattern& pattern, int len) {
    std::vector<bool> interior(len, false);
    for (const auto& [first, last] : pattern.blocks) {
        for (int row = (first + 1) % len; row != last; row = (row + 1) % len) {
            interior[row] = true;
        }
    }
    std::vector<int> cycle;
    for (int row = 0; row < len; row++) {
        if (!interior[row]) {
            cycle.push_back(row);
        }
    }
    return cycle;
}

// LINE axis: with no mesh-level wrap no pattern can close on its own, so the classes fuse into one
// ring -- up through the small-step endpoints, across an ordinary run, back down the large-step ones.
std::vector<int> merged_cycle(const Pattern& small, const Pattern& large) {
    const int head = large.blocks.front().first;
    std::vector<int> cycle{head};
    for (int r = head + 1; r < small.blocks.front().first; r++) {
        cycle.push_back(r);
    }
    for (const auto& [first, last] : small.blocks) {
        cycle.push_back(first);
        cycle.push_back(last);
    }
    for (int r = small.blocks.back().second + 1; r < large.blocks.back().second; r++) {
        cycle.push_back(r);
    }
    for (int i = static_cast<int>(large.blocks.size()) - 1; i >= 0; i--) {
        cycle.push_back(large.blocks[i].second);
        if (large.blocks[i].first != head) {
            cycle.push_back(large.blocks[i].first);
        }
    }
    return cycle;
}

}  // namespace

int AxisRouteTopology::ring_distance(int domain, int from, int to) const {
    const int n = static_cast<int>(forward_cycle[domain].size());
    const int d = (pos_in_domain[to] - pos_in_domain[from] + n) % n;
    return std::min(d, n - d);
}

int AxisRouteTopology::next_row(int src, int dst) const {
    const auto step = [&](int domain, int from, int to) {
        const int n = static_cast<int>(forward_cycle[domain].size());
        const int p = pos_in_domain[from];
        if (!wraps) {
            // A line has no closing edge, so there is no shorter way round: step toward the
            // destination. Without this, the modular compare below would return the far end for a
            // distant destination -- a hop over an edge the axis does not have.
            return forward_cycle[domain][pos_in_domain[to] > p ? p + 1 : p - 1];
        }
        const int fwd = (pos_in_domain[to] - p + n) % n;
        return fwd <= n - fwd ? forward_cycle[domain][(p + 1) % n] : forward_cycle[domain][(p - 1 + n) % n];
    };

    // A run is left, and entered, by its nearer end -- the half of the run closer to that anchor.
    // The end is a function of the leaf alone, so every suffix of the route agrees on it.
    const auto nearer_end_is_before = [&](int leaf) {
        const auto& run = leaf_runs[leaf_run_of[leaf]];
        return leaf_index_of[leaf] < static_cast<int>(run.rows.size()) - 1 - leaf_index_of[leaf];
    };
    // Same-run pairs walk the leaf links directly when they sit on the same side of the run's midpoint,
    // or when the run holds just the two of them. A run of two has no interior, so its single hop is a
    // whole route: it neither extends another route nor is extended, and so cannot join a cycle. Longer
    // runs must not be crossed end to end -- chaining the forward edges across the middle closes a loop
    // with the anchors' chord -- so those pairs fall through to egress+ingress, exiting to one anchor
    // and re-entering from the other, leaving the middle edge unused.
    if (is_leaf(src) && leaf_run_of[src] == leaf_run_of[dst]) {
        const auto& run = leaf_runs[leaf_run_of[src]];
        if (run.rows.size() == 2 || nearer_end_is_before(src) == nearer_end_is_before(dst)) {
            const int i = leaf_index_of[src];
            return run.rows[leaf_index_of[dst] > i ? i + 1 : i - 1];
        }
    }
    if (is_leaf(src)) {
        const auto& run = leaf_runs[leaf_run_of[src]];
        const int i = leaf_index_of[src];
        if (nearer_end_is_before(src)) {
            return i == 0 ? run.anchor_before : run.rows[i - 1];
        }
        return i + 1 < static_cast<int>(run.rows.size()) ? run.rows[i + 1] : run.anchor_after;
    }
    if (is_leaf(dst)) {
        const auto& run = leaf_runs[leaf_run_of[dst]];
        const bool from_before = nearer_end_is_before(dst);
        const int entry = from_before ? run.anchor_before : run.anchor_after;
        if (src != entry) {
            return next_row(src, entry);
        }
        return from_before ? run.rows.front() : run.rows.back();
    }
    const int src_domain = domain_of[src];
    const int dst_domain = domain_of[dst];
    if (src_domain == dst_domain) {
        return step(src_domain, src, dst);
    }
    if (src_domain == continue_src_domain) {
        // Late exit: the crossover landing closest to the destination in its own family wins.
        std::size_t best = 0;
        std::pair<int, int> best_key{std::numeric_limits<int>::max(), 0};
        for (std::size_t i = 0; i < crossovers.size(); i++) {
            const auto& [a, b] = crossovers[i];
            const int dst_dist = ring_distance(dst_domain, b, dst);
            const std::pair<int, int> key{dst_dist, ring_distance(src_domain, src, a) + 1 + dst_dist};
            if (key < best_key) {
                best_key = key;
                best = i;
            }
        }
        const auto& [a, b] = crossovers[best];
        return src == a ? b : step(src_domain, src, a);
    }
    // Terminal landing: cross only at the crossover paired with the destination.
    for (const auto& [a, b] : crossovers) {
        if (a == dst) {
            return src == b ? dst : step(src_domain, src, b);
        }
    }
    TT_THROW("AxisRouteTopology: no paired landing for row {} from row {}", dst, src);
}

std::vector<std::pair<int, int>> AxisRouteTopology::cyclic_non_ring_hops() const {
    const int len = axis_len;
    const auto hop_id = [len](int a, int b) { return a * len + b; };
    const auto is_ring_edge = [&](int a, int b) {
        return !is_leaf(a) && !is_leaf(b) && domain_of[a] == domain_of[b] && ring_distance(domain_of[a], a, b) == 1;
    };

    // Control-dependency graph over directed row-hops: an edge hop -> successor for every pair of
    // consecutive hops on a route. Homogeneity (checked separately) makes one column representative,
    // so this is built purely on rows.
    std::vector<std::vector<int>> succ(len * len);
    std::vector<char> used(len * len, 0);
    for (int s = 0; s < len; s++) {
        for (int d = 0; d < len; d++) {
            if (s == d) {
                continue;
            }
            int cur = s;
            int prev = -1;
            for (int guard = 0; cur != d && guard <= len; guard++) {
                const int nxt = next_row(cur, d);
                const int h = hop_id(cur, nxt);
                used[h] = 1;
                if (prev >= 0) {
                    succ[prev].push_back(h);
                }
                prev = h;
                cur = nxt;
            }
        }
    }

    // Tarjan SCC over the hop graph; a hop in a nontrivial SCC takes part in a dependency cycle.
    std::vector<int> index(len * len, -1);
    std::vector<int> low(len * len, 0);
    std::vector<char> on_stack(len * len, 0);
    std::vector<int> stk;
    int next_index = 0;
    std::vector<std::pair<int, int>> bad;

    const std::function<void(int)> strongconnect = [&](int v) {
        index[v] = low[v] = next_index++;
        stk.push_back(v);
        on_stack[v] = 1;
        for (int w : succ[v]) {
            if (index[w] == -1) {
                strongconnect(w);
                low[v] = std::min(low[v], low[w]);
            } else if (on_stack[w]) {
                low[v] = std::min(low[v], index[w]);
            }
        }
        if (low[v] == index[v]) {
            std::vector<int> component;
            int w = -1;
            do {
                w = stk.back();
                stk.pop_back();
                on_stack[w] = 0;
                component.push_back(w);
            } while (w != v);
            // Nontrivial = more than one hop, or a single hop that depends on itself.
            const bool nontrivial =
                component.size() > 1 || std::find(succ[v].begin(), succ[v].end(), v) != succ[v].end();
            if (nontrivial) {
                for (int h : component) {
                    if (!is_ring_edge(h / len, h % len)) {
                        bad.emplace_back(h / len, h % len);
                    }
                }
            }
        }
    };
    for (int v = 0; v < len * len; v++) {
        if (used[v] && index[v] == -1) {
            strongconnect(v);
        }
    }
    std::sort(bad.begin(), bad.end());
    return bad;
}

std::optional<AxisRouteTopology> derive_express_ring_topology(const MeshGraph& mesh_graph, MeshId mesh_id) {
    int axis = kNone;
    auto patterns = read_patterns(mesh_graph, mesh_id, axis);
    if (patterns.empty()) {
        return std::nullopt;  // no express links: base routing is unchanged
    }
    if (!has_realized_express_edges(mesh_graph, mesh_id)) {
        return std::nullopt;  // the selected FabricConfig downgraded this descriptor to base routing
    }
    TT_FATAL(
        patterns.size() <= 2,
        "AxisRouteTopology: mesh M{} declares {} express patterns; only one or two are defined",
        *mesh_id,
        patterns.size());

    const auto shape = mesh_graph.get_mesh_shape(mesh_id);
    const int len = static_cast<int>(shape[axis]);
    const int ortho_len = static_cast<int>(shape[1 - axis]);
    // Baseline fact: whether the ordinary grid closes the axis. Distinct from a pattern's tiling
    // wrap, which the overlay declares and which only decides which blocks exist.
    const bool wraps = axis_wraps(mesh_graph, mesh_id, axis, len);

    // Closing a protected cycle needs either the ordinary axis wrap, which joins the ends of a
    // single pattern's class, or a second pattern whose blocks merge with the first into one cycle.
    // A plain FABRIC_2D downgrade has no realized Z edges and returned above; reaching this point
    // means the selected configuration retained express connectivity and therefore must support it.
    TT_FATAL(
        wraps || patterns.size() == 2,
        "AxisRouteTopology: mesh M{} realizes express links on dim {} but has neither an ordinary end wrap nor two "
        "patterns that can close a protected cycle",
        *mesh_id,
        axis);

    for (auto& pattern : patterns) {
        pattern.wraps = pattern.declared_wrap.value_or(wraps);
        fill_blocks(pattern, mesh_id, len);
    }

    AxisRouteTopology topo;
    topo.axis_dim = axis;
    topo.axis_len = len;
    topo.domain_of.assign(len, kNone);
    topo.leaf_run_of.assign(len, kNone);
    topo.leaf_index_of.assign(len, kNone);
    topo.pos_in_domain.assign(len, kNone);

    std::vector<bool> endpoint(len, false);
    for (const auto& pattern : patterns) {
        for (const auto& [first, last] : pattern.blocks) {
            endpoint[first] = true;
            endpoint[last] = true;
        }
    }

    // Leaves are the smallest pattern's skipped rows, except where a wider chord claims one as an
    // endpoint. How many rows a block skips follows from its step.
    const Pattern& leaf_pattern = patterns.front();
    std::vector<bool> leaf(len, false);
    for (const auto& block : leaf_pattern.blocks) {
        for (int j = 1; j <= leaf_pattern.step - 2; j++) {
            const int row = (block.first + j) % len;
            if (!endpoint[row]) {
                leaf[row] = true;
            }
        }
    }
    // Group the skipped rows into maximal runs. A run needs a transit row either side to attach to.
    const auto neighbour = [&](int row, int delta) {
        const int peer = row + delta;
        if (peer >= 0 && peer < len) {
            return peer;
        }
        return wraps ? ((peer % len) + len) % len : kNone;
    };
    for (int row = 0; row < len; row++) {
        const int before = neighbour(row, -1);
        if (!leaf[row] || (before != kNone && leaf[before])) {
            continue;  // not a leaf, or not the first row of its run
        }
        AxisRouteTopology::LeafRun run;
        run.anchor_before = before;
        for (int r = row; r != kNone && leaf[r] && static_cast<int>(run.rows.size()) < len; r = neighbour(r, 1)) {
            topo.leaf_run_of[r] = static_cast<int>(topo.leaf_runs.size());
            topo.leaf_index_of[r] = static_cast<int>(run.rows.size());
            run.rows.push_back(r);
            run.anchor_after = neighbour(r, 1);
        }
        TT_FATAL(
            run.anchor_before != kNone && run.anchor_after != kNone && !leaf[run.anchor_before] &&
                !leaf[run.anchor_after],
            "AxisRouteTopology: mesh M{} skipped run starting at row {} has no transit row on both sides",
            *mesh_id,
            row);
        topo.leaf_runs.push_back(std::move(run));
    }

    std::vector<std::vector<int>> cycles;
    if (wraps) {
        for (const auto& pattern : patterns) {
            cycles.push_back(canonicalize(pattern_cycle(pattern, len)));
        }
    } else {
        // Two patterns, guaranteed by the early return above: without the axis wrap the only way to
        // close a cycle is to merge both patterns' blocks.
        cycles.push_back(canonicalize(merged_cycle(patterns.front(), patterns.back())));
    }
    for (std::size_t domain = 0; domain < cycles.size(); domain++) {
        for (std::size_t p = 0; p < cycles[domain].size(); p++) {
            const int row = cycles[domain][p];
            TT_FATAL(
                topo.domain_of[row] == kNone && topo.leaf_run_of[row] == kNone,
                "AxisRouteTopology: mesh M{} row {} is a leaf or already in another ring",
                *mesh_id,
                row);
            topo.domain_of[row] = static_cast<int>(domain);
            topo.pos_in_domain[row] = static_cast<int>(p);
        }
    }
    topo.forward_cycle = cycles;
    for (int row = 0; row < len; row++) {
        TT_FATAL(
            (topo.domain_of[row] == kNone) == (topo.leaf_run_of[row] != kNone),
            "AxisRouteTopology: mesh M{} row {} is neither a ring member nor a leaf",
            *mesh_id,
            row);
    }

    if (cycles.size() == 2) {
        // The wider class continues into the narrower one; the reverse crossing is terminal.
        topo.continue_src_domain = patterns[0].step > patterns[1].step ? 0 : 1;
        for (int row = 0; row < len; row++) {
            const int next = (row + 1) % len;
            if ((!wraps && next == 0) || topo.is_leaf(row) || topo.is_leaf(next) ||
                topo.domain_of[row] == topo.domain_of[next]) {
                continue;
            }
            const bool row_continues = topo.domain_of[row] == topo.continue_src_domain;
            topo.crossovers.emplace_back(row_continues ? row : next, row_continues ? next : row);
        }
        std::sort(topo.crossovers.begin(), topo.crossovers.end(), [&](const auto& x, const auto& y) {
            return std::pair{topo.pos_in_domain[x.first], x} < std::pair{topo.pos_in_domain[y.first], y};
        });
        std::vector<int> landings;
        landings.reserve(topo.crossovers.size());
        for (const auto& [a, b] : topo.crossovers) {
            landings.push_back(a);
        }
        std::vector<int> expected = topo.forward_cycle[topo.continue_src_domain];
        std::sort(landings.begin(), landings.end());
        std::sort(expected.begin(), expected.end());
        TT_FATAL(
            landings == expected,
            "AxisRouteTopology: mesh M{} has {} paired landings for {} continuing-family members",
            *mesh_id,
            landings.size(),
            expected.size());
    }

    // Everything above is arithmetic on the declared patterns, so confirm the mesh actually carries
    // the edges it implies -- on every line, which is also the row/column uniformity precondition.
    const auto require_edge = [&](int ortho, int row_a, int row_b, const char* what) {
        TT_FATAL(
            axis_edge_direction(mesh_graph, mesh_id, axis, ortho, row_a, row_b).has_value(),
            "AxisRouteTopology: mesh M{} line {} is missing the {} edge {}-{}",
            *mesh_id,
            ortho,
            what,
            row_a,
            row_b);
    };
    int declared_chords = 0;
    for (const auto& pattern : patterns) {
        declared_chords += static_cast<int>(pattern.blocks.size());
    }
    for (int ortho = 0; ortho < ortho_len; ortho++) {
        for (const auto& cycle : topo.forward_cycle) {
            for (std::size_t p = 0; p < cycle.size(); p++) {
                require_edge(ortho, cycle[p], cycle[(p + 1) % cycle.size()], "ring");
            }
        }
        for (const auto& [a, b] : topo.crossovers) {
            require_edge(ortho, a, b, "crossover");
        }
        for (const auto& run : topo.leaf_runs) {
            require_edge(ortho, run.anchor_before, run.rows.front(), "anchor");
            require_edge(ortho, run.rows.back(), run.anchor_after, "anchor");
            for (std::size_t i = 1; i < run.rows.size(); i++) {
                require_edge(ortho, run.rows[i - 1], run.rows[i], "leaf-run");
            }
        }
        int chords = 0;
        for (int row = 0; row < len; row++) {
            for (int peer = row + 1; peer < len; peer++) {
                const auto dir = axis_edge_direction(mesh_graph, mesh_id, axis, ortho, row, peer);
                if (dir.has_value() && *dir == RoutingDirection::Z) {
                    chords++;
                }
            }
        }
        TT_FATAL(
            chords == declared_chords,
            "AxisRouteTopology: mesh M{} line {} carries {} chords but the declared patterns imply {}",
            *mesh_id,
            ortho,
            chords,
            declared_chords);
    }

    return topo;
}

std::optional<AxisRouteTopology> derive_ordinary_ring_topology(const MeshGraph& mesh_graph, MeshId mesh_id, int axis) {
    const auto shape = mesh_graph.get_mesh_shape(mesh_id);
    const int len = static_cast<int>(shape[axis]);
    if (!axis_wraps(mesh_graph, mesh_id, axis, len)) {
        return std::nullopt;
    }

    AxisRouteTopology topo;
    topo.axis_dim = axis;
    topo.axis_len = len;
    topo.domain_of.assign(len, 0);
    topo.leaf_run_of.assign(len, kNone);
    topo.leaf_index_of.assign(len, kNone);
    topo.pos_in_domain.resize(len);
    topo.forward_cycle.emplace_back();
    for (int coord = 0; coord < len; coord++) {
        topo.pos_in_domain[coord] = coord;
        topo.forward_cycle.front().push_back(coord);
    }

    for (int ortho = 0; ortho < static_cast<int>(shape[1 - axis]); ortho++) {
        for (int coord = 0; coord < len; coord++) {
            const int next = (coord + 1) % len;
            TT_FATAL(
                axis_edge_direction(mesh_graph, mesh_id, axis, ortho, coord, next).has_value(),
                "Mesh M{} dim {} line {} is missing the ordinary edge {}-{}",
                *mesh_id,
                axis,
                ortho,
                coord,
                next);
        }
    }
    return topo;
}

// The plain line along `axis`: one domain over every coordinate in order, no chords, no closing edge.
// Always derivable, which is what makes it the fallback that guarantees every 2D mesh has an axis
// topology on both dimensions.
//
// Routes from any root give every other coordinate exactly one parent -- its neighbour toward the
// root -- so the multicast reverse-tree representation always works on a line.
AxisRouteTopology derive_line_axis_topology(const MeshGraph& mesh_graph, MeshId mesh_id, int axis) {
    const auto shape = mesh_graph.get_mesh_shape(mesh_id);
    const int len = static_cast<int>(shape[axis]);

    AxisRouteTopology topo;
    topo.axis_dim = axis;
    topo.axis_len = len;
    topo.wraps = false;  // the whole point: no edge from len-1 back to 0
    topo.domain_of.assign(len, 0);
    topo.leaf_run_of.assign(len, kNone);
    topo.leaf_index_of.assign(len, kNone);
    topo.pos_in_domain.resize(len);
    topo.forward_cycle.emplace_back();
    for (int coord = 0; coord < len; coord++) {
        topo.pos_in_domain[coord] = coord;
        topo.forward_cycle.front().push_back(coord);
    }

    // Interior edges only -- coord..coord+1 for coord in [0, len-1). Unlike the ring derivation there
    // is no wrap edge to require, and a missing interior edge means the axis is not even a line, so
    // it stays fatal.
    for (int ortho = 0; ortho < static_cast<int>(shape[1 - axis]); ortho++) {
        for (int coord = 0; coord + 1 < len; coord++) {
            TT_FATAL(
                axis_edge_direction(mesh_graph, mesh_id, axis, ortho, coord, coord + 1).has_value(),
                "Mesh M{} dim {} line {} is missing the ordinary edge {}-{}",
                *mesh_id,
                axis,
                ortho,
                coord,
                coord + 1);
        }
    }
    return topo;
}

// The topology governing `axis`, in precedence order: express chords where the mesh declares them,
// the ordinary ring where the axis closes, else the plain line. Never fails to produce one, so every
// caller can rely on a non-null answer for a 2D mesh.
//
// Express topology takes precedence only on the chord axis; the orthogonal axis derives independently
// as an ordinary ring or line.
AxisRouteTopology derive_axis_topology(const MeshGraph& mesh_graph, MeshId mesh_id, int axis) {
    if (auto express = derive_express_ring_topology(mesh_graph, mesh_id);
        express.has_value() && express->axis_dim == axis) {
        return std::move(*express);
    }
    if (auto ring = derive_ordinary_ring_topology(mesh_graph, mesh_id, axis); ring.has_value()) {
        return std::move(*ring);
    }
    return derive_line_axis_topology(mesh_graph, mesh_id, axis);
}

const AxisRouteTopology* ExpressMeshRings::ring_for_direction(RoutingDirection direction) const {
    if (express_ == nullptr) {
        return nullptr;
    }
    const int axis = [&] {
        switch (direction) {
            case RoutingDirection::N:
            case RoutingDirection::S: return 0;
            case RoutingDirection::E:
            case RoutingDirection::W: return 1;
            case RoutingDirection::Z: return express_->axis_dim;
            default: TT_THROW("ring_for_direction: {} is not a port direction", enchantum::to_string(direction));
        }
    }();
    return axis == express_->axis_dim ? express_ : orthogonal_;
}

int ExpressMeshRings::coord_of(const AxisRouteTopology& rings, ChipId chip) const {
    return static_cast<int>(mesh_graph_.chip_to_coordinate(mesh_id_, chip)[rings.axis_dim]);
}

std::optional<int> ExpressMeshRings::coord_of_neighbor(
    const AxisRouteTopology& rings, ChipId chip, RoutingDirection direction) const {
    for (const auto& [neighbor, edge] : mesh_graph_.get_intra_mesh_connectivity()[*mesh_id_][chip]) {
        if (edge.port_direction == direction) {
            return coord_of(rings, neighbor);
        }
    }
    return std::nullopt;
}

bool ExpressMeshRings::is_protected_ring_edge(ChipId chip, RoutingDirection egress) const {
    const auto* rings = ring_for_direction(egress);
    if (rings == nullptr) {
        return false;
    }
    const int coord = coord_of(*rings, chip);
    const auto peer = coord_of_neighbor(*rings, chip, egress);
    if (!peer.has_value() || rings->is_leaf(coord) || rings->is_leaf(*peer)) {
        return false;
    }
    if (rings->domain_of[coord] != rings->domain_of[*peer]) {
        return false;  // a crossover joins two rings; it belongs to neither
    }
    return rings->ring_distance(rings->domain_of[coord], coord, *peer) == 1;
}

bool ExpressMeshRings::are_same_directed_ring_edges(
    ChipId chip, RoutingDirection ingress, RoutingDirection egress) const {
    const auto* rings = ring_for_direction(ingress);
    // Both hops must ride the same ring, so a turn between the two axes is never the same view.
    if (rings == nullptr || rings != ring_for_direction(egress) || !is_protected_ring_edge(chip, ingress) ||
        !is_protected_ring_edge(chip, egress)) {
        return false;
    }
    const int coord = coord_of(*rings, chip);
    const auto from = coord_of_neighbor(*rings, chip, ingress);
    const auto to = coord_of_neighbor(*rings, chip, egress);
    if (!from.has_value() || !to.has_value()) {
        return false;
    }
    const int domain = rings->domain_of[coord];
    const int n = static_cast<int>(rings->forward_cycle[domain].size());
    const auto forward_step = [&](int a, int b) {
        return (rings->pos_in_domain[b] - rings->pos_in_domain[a] + n) % n == 1;
    };
    // Arriving from the ingress neighbor and leaving toward the egress one must step the same way
    // around the cycle: both forward, or both reverse.
    return (forward_step(*from, coord) && forward_step(coord, *to)) ||
           (forward_step(coord, *from) && forward_step(*to, coord));
}

bool ExpressMeshRings::continuation_allowed(ChipId chip, RoutingDirection ingress, RoutingDirection egress) const {
    if (express_ == nullptr || ring_for_direction(egress) != express_ || !is_protected_ring_edge(chip, egress)) {
        return true;  // nothing protected on the express axis is being acquired, so nothing to gate
    }
    const int row = coord_of(*express_, chip);
    const auto from_row = coord_of_neighbor(*express_, chip, ingress);
    if (!from_row.has_value() || express_->is_leaf(row) || express_->is_leaf(*from_row)) {
        return true;  // worker injection, or arrival over a leaf-run or anchor edge
    }
    if (express_->domain_of[*from_row] == express_->domain_of[row]) {
        return true;  // already riding this ring: transit, not an acquisition
    }
    // Arrived over a crossover, so the packet carries the ingress side's family. Only the family
    // marked as continuing may acquire the other; the reverse crossing is terminal.
    return express_->domain_of[*from_row] == express_->continue_src_domain;
}

}  // namespace tt::tt_fabric
