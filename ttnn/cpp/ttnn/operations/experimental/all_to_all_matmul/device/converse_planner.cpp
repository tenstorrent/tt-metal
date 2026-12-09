// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "converse_planner.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/utils/work_split.hpp>

namespace ttnn::operations::experimental::all_to_all_matmul::converse {

namespace {

using tt::tt_fabric::FabricNodeId;
using tt::tt_metal::distributed::MeshDevice;

// Ring step with a signed step (direction +-1 or an offset): (index + step) mod n, non-negative.
uint32_t ring_step(uint32_t r, int step, uint32_t n, const std::vector<uint32_t>& ring) {
    const int ni = static_cast<int>(n);
    const auto s = static_cast<uint32_t>(((step % ni) + ni) % ni);
    return ring_dst(r, s, n, ring);
}

FabricNodeId node_at(const MeshDevice& mesh_device, const ttnn::MeshCoordinate& coord, uint32_t axis, uint32_t i) {
    return mesh_device.get_fabric_node_id(coord_with(coord, axis, i));
}

void sort_streams(std::vector<Stream>& streams) {
    std::stable_sort(streams.begin(), streams.end(), [](const Stream& a, const Stream& b) {
        return std::make_tuple(-a.dir, a.link, a.slot) < std::make_tuple(-b.dir, b.link, b.slot);
    });
}

std::vector<uint32_t> iota_heads(uint32_t begin, uint32_t end) {
    std::vector<uint32_t> v(end > begin ? end - begin : 0u);
    std::iota(v.begin(), v.end(), begin);
    return v;
}

CoreRangeSet merged_set(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

// Local heads first, then every tx core's heads interleaved by their position in that core's send order.
std::vector<uint32_t> head_order(uint32_t r, uint32_t hpc, const std::vector<TxStream>& tx) {
    std::vector<uint32_t> order(hpc);
    std::iota(order.begin(), order.end(), r * hpc);
    std::vector<std::tuple<double, uint32_t, uint32_t>> items;
    for (uint32_t si = 0; si < tx.size(); ++si) {
        const auto cnt = static_cast<double>(tx[si].num_heads());
        uint32_t i = 0;
        for (const TxSub& sub : tx[si].subs) {
            for (uint32_t h : sub.heads) {
                items.emplace_back((static_cast<double>(i) + 0.5) / cnt, si, (sub.dst * hpc) + h);
                ++i;
            }
        }
    }
    std::sort(items.begin(), items.end());
    order.reserve(order.size() + items.size());
    for (const auto& item : items) {
        order.push_back(std::get<2>(item));
    }
    return order;
}

void place_heads(const CorePlan& core_plan, std::vector<uint32_t> order, ChipPlan& chip) {
    std::vector<WorkerAssign> assign;
    size_t i = 0;
    for (const auto& [core, cnt] : core_plan.core_slots) {
        TT_FATAL(i + cnt <= order.size(), "all_to_all_matmul (converse): head order shorter than the worker slots");
        const uint32_t start = order[i];
        for (uint32_t j = 0; j < cnt; ++j) {
            if (order[i + j] != start + j) {
                std::sort(order.begin(), order.end());
                place_heads(core_plan, std::move(order), chip);
                return;
            }
        }
        assign.push_back(WorkerAssign{core, start, cnt});
        i += cnt;
    }
    chip.head_owner.clear();
    for (const auto& a : assign) {
        for (uint32_t j = 0; j < a.num_heads; ++j) {
            chip.head_owner.insert_or_assign(a.head_start + j, std::make_pair(a.core, j));
        }
    }
    chip.worker_assign = std::move(assign);
}

}  // namespace

Geometry make_geometry(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const Tensor& input_tensor,
    const Tensor& weight,
    uint32_t ring_size,
    uint32_t row_blocks) {
    const auto& attn = input_tensor.logical_shape();
    Geometry g;
    g.n = ring_size;
    g.H = attn[1];
    g.T = attn[2];
    g.L = attn[3];
    g.V = weight.logical_shape()[-1];
    TT_FATAL(ring_size > 0, "all_to_all_matmul (converse): ring size must be positive");
    g.hpc = g.H / ring_size;
    g.Mt = tt::div_up(g.T, tt::constants::TILE_HEIGHT);
    g.Kt = tt::div_up(g.L, tt::constants::TILE_WIDTH);
    g.Nt = tt::div_up(g.V, tt::constants::TILE_WIDTH);
    TT_FATAL(
        1 <= kMtBlock && kMtBlock <= g.Mt, "all_to_all_matmul (converse): mt_block {} out of [1, {}]", kMtBlock, g.Mt);
    g.num_mt_blocks = tt::div_up(g.Mt, kMtBlock);
    TT_FATAL(
        row_blocks >= 1 && g.Mt % row_blocks == 0 && (g.Mt / row_blocks) % kMtBlock == 0,
        "all_to_all_matmul (converse): {} row blocks do not split {} tile rows evenly",
        row_blocks,
        g.Mt);
    g.row_blocks = row_blocks;
    TT_FATAL(g.Nt <= kDestTilesHalfSync16b, "Nt must fit DEST as one output subblock");
    g.attn_tile_bytes = tt::tt_metal::tile_size(DataType::BFLOAT16);
    g.w_tile_bytes = tt::tt_metal::tile_size(DataType::BFLOAT8_B);
    g.out_tile_bytes = tt::tt_metal::tile_size(DataType::BFLOAT8_B);
    g.stick_bytes = g.L * input_tensor.element_size();
    g.attn_page_bytes = static_cast<uint32_t>(input_tensor.buffer()->aligned_page_size());
    const auto max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(mesh_device));
    g.tiles_per_packet = std::min({g.Nt, kScatterMaxChunks, max_payload / g.out_tile_bytes});
    TT_FATAL(g.tiles_per_packet >= 1, "fabric payload smaller than one tile");
    g.l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
    g.packets_per_head = 0;
    for (uint32_t mb = 0; mb < g.num_mt_blocks; ++mb) {
        const uint32_t rows = std::min(kMtBlock, g.Mt - (mb * kMtBlock));
        g.packets_per_head += tt::div_up(rows * g.Nt, g.tiles_per_packet);
    }
    g.meta_page_bytes = tt::div_up((1 + kTxBatch) * 4, g.l1_alignment) * g.l1_alignment;
    return g;
}

std::vector<Stream> folded_streams(uint32_t n, uint32_t hpc) {
    std::vector<Stream> streams;
    for (uint32_t k = 1; k < n; ++k) {
        if (2 * k > n) {
            streams.push_back(Stream{.dir = -1, .hops = n - k, .offset = k, .heads = iota_heads(0, hpc)});
        } else {
            streams.push_back(Stream{.dir = 1, .hops = k, .offset = k, .heads = iota_heads(0, hpc)});
        }
    }
    for (const int d : {1, -1}) {
        std::vector<Stream*> mine;
        for (auto& s : streams) {
            if (s.dir == d) {
                mine.push_back(&s);
            }
        }
        std::stable_sort(mine.begin(), mine.end(), [](const Stream* a, const Stream* b) { return a->hops < b->hops; });
        for (uint32_t link = 0; link < mine.size(); ++link) {
            mine[link]->link = link;
            mine[link]->slot = 0;
        }
    }
    sort_streams(streams);
    return streams;
}

uint32_t TxStream::num_heads() const {
    uint32_t n = 0;
    for (const TxSub& sub : subs) {
        n += static_cast<uint32_t>(sub.heads.size());
    }
    return n;
}

std::vector<TxStream> line_tx_streams(uint32_t r, uint32_t n, uint32_t num_links, uint32_t hpc) {
    TT_FATAL(r < n && num_links >= 1, "all_to_all_matmul (converse): position {} of {} or links {}", r, n, num_links);
    std::vector<TxStream> out;
    for (const int dir : {1, -1}) {
        std::vector<uint32_t> dests;  // nearest first
        if (dir > 0) {
            for (uint32_t d = r + 1; d < n; ++d) {
                dests.push_back(d);
            }
        } else {
            for (uint32_t d = r; d-- > 0;) {
                dests.push_back(d);
            }
        }
        if (dests.empty()) {
            continue;
        }
        // Packets stay on their link (routing plane) end to end, so every destination's heads are split over the links
        // (head h on link h % num_links): each plane of each edge then carries the same share of that edge's traffic.
        for (uint32_t l = 0; l < num_links; ++l) {
            TxStream s{.dir = dir, .link = l};
            for (uint32_t d : dests) {
                std::vector<uint32_t> heads;
                for (uint32_t h = l; h < hpc; h += num_links) {
                    heads.push_back(h);
                }
                if (!heads.empty()) {
                    s.subs.push_back(TxSub{.dst = d, .hops = d > r ? d - r : r - d, .heads = std::move(heads)});
                }
            }
            if (!s.subs.empty()) {
                out.push_back(std::move(s));
            }
        }
    }
    TT_FATAL(
        out.size() <= 2 * num_links, "all_to_all_matmul (converse): {} tx streams for {} links", out.size(), num_links);
    out.resize(2 * static_cast<size_t>(num_links));
    return out;
}

std::vector<TxStream> chip_tx_streams(
    const RingPlan& plan, uint32_t r, uint32_t n, uint32_t hpc, const std::vector<uint32_t>& ring) {
    if (plan.line) {
        return line_tx_streams(r, n, plan.num_links, hpc);
    }
    std::vector<TxStream> tx;
    tx.reserve(plan.streams.size());
    for (const Stream& s : plan.streams) {
        tx.push_back(TxStream{
            .dir = s.dir,
            .link = s.link,
            .subs = {TxSub{.dst = ring_dst(r, s.offset, n, ring), .hops = s.hops, .heads = s.heads}}});
    }
    return tx;
}

uint32_t peer_tx_index(const std::vector<TxStream>& dst_tx, uint32_t r, uint32_t link) {
    std::optional<uint32_t> any;
    for (uint32_t i = 0; i < dst_tx.size(); ++i) {
        for (const TxSub& sub : dst_tx[i].subs) {
            if (sub.dst == r) {
                if (dst_tx[i].link == link) {
                    return i;
                }
                any = any.value_or(i);
            }
        }
    }
    if (any.has_value()) {
        return *any;
    }
    TT_THROW("all_to_all_matmul (converse): no tx stream of the destination sends to position {}", r);
}

RingPlan solve_ring_plan(const Geometry& geom, uint32_t num_links, bool line) {
    const uint32_t n = geom.n;
    RingPlan plan;
    plan.num_links = num_links;
    if (line) {
        plan.line = true;
        plan.num_tx = 2 * num_links;
        for (uint32_t r = 0; r < n; ++r) {
            for (const TxStream& s : line_tx_streams(r, n, num_links, geom.hpc)) {
                plan.max_stream_heads = std::max(plan.max_stream_heads, s.num_heads());
                plan.max_dests_per_tx = std::max(plan.max_dests_per_tx, static_cast<uint32_t>(s.subs.size()));
            }
        }
        plan.max_stream_packets = plan.max_stream_heads * geom.packets_per_head;
        return plan;
    }
    plan.streams = folded_streams(n, geom.hpc);
    plan.num_tx = static_cast<uint32_t>(plan.streams.size());
    uint32_t per_dir = 0;
    for (const int d : {1, -1}) {
        std::set<uint32_t> links;
        for (const auto& s : plan.streams) {
            if (s.dir == d) {
                links.insert(s.link);
            }
        }
        per_dir = std::max(per_dir, static_cast<uint32_t>(links.size()));
    }
    TT_FATAL(per_dir == num_links, "validate() guarantees num_links == links per direction");
    for (const auto& s : plan.streams) {
        plan.max_stream_heads = std::max(plan.max_stream_heads, static_cast<uint32_t>(s.heads.size()));
    }
    plan.max_stream_packets = plan.max_stream_heads * geom.packets_per_head;
    return plan;
}

std::tuple<int, uint32_t, uint32_t> peer_key(const Stream& s, const RingPlan& plan, uint32_t n) {
    const uint32_t back = (n - s.offset) % n;
    const auto it =
        std::find_if(plan.streams.begin(), plan.streams.end(), [back](const Stream& t) { return t.offset == back; });
    TT_FATAL(it != plan.streams.end(), "all_to_all_matmul (converse): no peer stream for offset {}", s.offset);
    return {it->dir, it->link, it->slot};
}

CorePlan plan_cores(const CoreCoord& grid, uint32_t num_heads, uint32_t num_streams) {
    CorePlan p;
    p.grid = grid;
    const auto total_cores = static_cast<uint32_t>(grid.x * grid.y);
    TT_FATAL(
        num_streams < total_cores,
        "all_to_all_matmul (converse): {} streams do not fit a grid of {} cores",
        num_streams,
        total_cores);
    for (uint32_t i = total_cores - num_streams; i < total_cores; ++i) {
        p.tx_cores.emplace_back(i % grid.x, i / grid.x);
    }
    const uint32_t num_workers = std::min({num_heads, kMaxMatmulCores, total_cores - num_streams});
    const auto worker_crs = tt::tt_metal::num_cores_to_corerangeset(num_workers, grid, true);
    const auto [nc, all, g1, g2, heads_g1, heads_g2] = tt::tt_metal::split_work_to_cores(worker_crs, num_heads, true);
    for (const auto& [group, cnt] : {std::pair{g1, heads_g1}, std::pair{g2, heads_g2}}) {
        if (cnt == 0) {
            continue;
        }
        auto cores = tt::tt_metal::corerange_to_cores(group, std::nullopt, true);
        std::stable_sort(cores.begin(), cores.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return std::make_pair(a.y, a.x) < std::make_pair(b.y, b.x);
        });
        for (const auto& c : cores) {
            p.core_slots.emplace_back(c, cnt);
        }
    }
    uint32_t sum = 0;
    for (const auto& [core, cnt] : p.core_slots) {
        sum += cnt;
        p.heads_per_core = std::max(p.heads_per_core, cnt);
        p.worker_cores.push_back(core);
        p.table_size = std::max(p.table_size, static_cast<uint32_t>((core.y * grid.x) + core.x + 1));
    }
    TT_FATAL(sum == num_heads, "all_to_all_matmul (converse): worker slots hold {} heads, expected {}", sum, num_heads);
    p.worker_set = merged_set(p.worker_cores);
    p.tx_set = merged_set(p.tx_cores);
    p.program_set = p.worker_set.merge(p.tx_set);
    return p;
}

ChipPlan plan_chip(
    const MeshDevice& mesh_device,
    const ttnn::MeshCoordinate& coord,
    uint32_t cluster_axis,
    const Geometry& geom,
    const RingPlan& ring_plan,
    const CorePlan& core_plan) {
    const uint32_t n = geom.n;
    ChipPlan chip{.coord = coord};
    chip.r = coord[cluster_axis];
    chip.ring = physical_ring(mesh_device, coord, cluster_axis, n, ring_plan.line);
    chip.tx = chip_tx_streams(ring_plan, chip.r, n, geom.hpc, chip.ring);
    place_heads(core_plan, head_order(chip.r, geom.hpc, chip.tx), chip);

    const auto me = node_at(mesh_device, coord, cluster_axis, chip.r);
    if (ring_plan.line) {
        // Each stream connects to its direction's neighbour on its link; every destination it carries must be routed
        // through that neighbour (a fabric that wraps cluster_axis would route the far end the other way).
        for (const TxStream& s : chip.tx) {
            if (s.subs.empty()) {
                chip.connections.emplace_back(std::nullopt);
                continue;
            }
            const auto nbr = node_at(mesh_device, coord, cluster_axis, s.dir > 0 ? chip.r + 1 : chip.r - 1);
            const auto nbr_dir = tt::tt_fabric::get_eth_forwarding_direction(mesh_device, me, nbr);
            for (const TxSub& sub : s.subs) {
                TT_FATAL(
                    tt::tt_fabric::get_eth_forwarding_direction(
                        mesh_device, me, node_at(mesh_device, coord, cluster_axis, sub.dst)) == nbr_dir,
                    "all_to_all_matmul (converse): the fabric does not route position {} -> {} through position {} "
                    "(Linear needs a fabric that does not wrap cluster_axis)",
                    chip.r,
                    sub.dst,
                    s.dir > 0 ? chip.r + 1 : chip.r - 1);
            }
            chip.connections.emplace_back(std::make_pair(nbr, s.link));
        }
        return chip;
    }

    // Ring: each stream connects to the neighbour the fabric routes its destination through (the antipode's port is
    // the fabric's choice), on the next link of that port by hop count.
    const auto& streams = ring_plan.streams;
    using Direction = decltype(tt::tt_fabric::get_eth_forwarding_direction(mesh_device, me, me));
    std::map<Direction, FabricNodeId> nbrs;
    for (const int d : {1, -1}) {
        const auto nbr = node_at(mesh_device, coord, cluster_axis, ring_step(chip.r, d, n, chip.ring));
        nbrs.insert_or_assign(tt::tt_fabric::get_eth_forwarding_direction(mesh_device, me, nbr), nbr);
    }
    std::vector<Direction> fwd;
    fwd.reserve(streams.size());
    for (const auto& s : streams) {
        fwd.push_back(tt::tt_fabric::get_eth_forwarding_direction(
            mesh_device, me, node_at(mesh_device, coord, cluster_axis, ring_dst(chip.r, s.offset, n, chip.ring))));
    }
    for (uint32_t i = 0; i < streams.size(); ++i) {
        const auto it = nbrs.find(fwd[i]);
        TT_FATAL(
            it != nbrs.end(),
            "all_to_all_matmul (converse): first hop of offset {} is not a ring neighbour",
            streams[i].offset);
        std::vector<std::pair<uint32_t, uint32_t>> same;
        for (uint32_t j = 0; j < streams.size(); ++j) {
            if (fwd[j] == fwd[i]) {
                same.emplace_back(streams[j].hops, j);
            }
        }
        std::sort(same.begin(), same.end());
        const auto link = static_cast<uint32_t>(
            std::find(same.begin(), same.end(), std::make_pair(streams[i].hops, i)) - same.begin());
        chip.connections.emplace_back(std::make_pair(it->second, link));
    }
    return chip;
}

std::vector<uint32_t> physical_ring(
    const MeshDevice& mesh_device, const ttnn::MeshCoordinate& coord, uint32_t cluster_axis, uint32_t n, bool line) {
    if (line) {
        return iota_heads(0, n);
    }
    const auto shapes = tt::tt_fabric::get_physical_mesh_shapes();
    std::vector<FabricNodeId> nodes;
    nodes.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        nodes.push_back(node_at(mesh_device, coord, cluster_axis, i));
    }
    auto adjacent = [&shapes](const FabricNodeId& a, const FabricNodeId& b) {
        if (*a.mesh_id != *b.mesh_id) {
            return false;
        }
        const auto& shape = shapes.at(a.mesh_id);
        const uint32_t rows = shape[0];
        const uint32_t cols = shape[1];
        const auto ra = static_cast<int>(a.chip_id / cols);
        const auto ca = static_cast<int>(a.chip_id % cols);
        const auto rb = static_cast<int>(b.chip_id / cols);
        const auto cb = static_cast<int>(b.chip_id % cols);
        int dr = std::abs(ra - rb);
        int dc = std::abs(ca - cb);
        if (rows > 2) {
            dr = std::min(dr, static_cast<int>(rows) - dr);
        }
        if (cols > 2) {
            dc = std::min(dc, static_cast<int>(cols) - dc);
        }
        return dr + dc == 1;
    };
    bool cyclic = true;
    for (uint32_t i = 0; i < n && cyclic; ++i) {
        cyclic = adjacent(nodes[i], nodes[(i + 1) % n]);
    }
    if (n <= 2 || cyclic) {
        return iota_heads(0, n);
    }
    std::vector<uint32_t> order{0};
    order.reserve(n);
    std::set<uint32_t> left;
    for (uint32_t i = 1; i < n; ++i) {
        left.insert(i);
    }
    while (!left.empty()) {
        const auto it =
            std::find_if(left.begin(), left.end(), [&](uint32_t j) { return adjacent(nodes[order.back()], nodes[j]); });
        TT_FATAL(it != left.end(), "all_to_all_matmul (converse): chips of the ring do not form a physical cycle");
        order.push_back(*it);
        left.erase(it);
    }
    TT_FATAL(
        adjacent(nodes[order.back()], nodes[order.front()]),
        "all_to_all_matmul (converse): ring does not close physically");
    return order;
}

uint32_t ring_dst(uint32_t r, uint32_t step, uint32_t n, const std::vector<uint32_t>& ring) {
    if (ring.empty()) {
        return (r + step) % n;
    }
    const auto pos = static_cast<uint32_t>(std::find(ring.begin(), ring.end(), r) - ring.begin());
    TT_FATAL(pos < ring.size(), "all_to_all_matmul (converse): chip {} not on the ring", r);
    return ring[(pos + step) % n];
}

ttnn::MeshCoordinate coord_with(const ttnn::MeshCoordinate& coord, uint32_t axis, uint32_t value) {
    std::vector<uint32_t> c(coord.coords().begin(), coord.coords().end());
    c[axis] = value;
    return ttnn::MeshCoordinate(ttsl::Span<const uint32_t>(c));
}

uint32_t read_gate_k(uint32_t n_remote) {
    const double fraction = static_cast<double>(kReadGateNum) / static_cast<double>(kReadGateDen);
    const auto rounded = static_cast<uint32_t>(std::nearbyint(fraction * static_cast<double>(n_remote)));
    return std::min(n_remote, rounded);
}

}  // namespace ttnn::operations::experimental::all_to_all_matmul::converse
