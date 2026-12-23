// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <internal/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt_stl/indestructible.hpp>

#include "kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/per_device_program_merge.hpp"
#include "ttnn/up_front_compile.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

using namespace tt::tt_metal;
using ttnn::kernel_lib::host::Mcast;
using ttnn::kernel_lib::host::McastConfig;
using ttnn::kernel_lib::host::McastCoreOrder;
using ttnn::kernel_lib::host::McastFixedSenderConfig;
using ttnn::kernel_lib::host::McastSenderPlacement;

namespace {

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/";
constexpr uint32_t kFwd = 0;
constexpr uint32_t kBwd = 1;

std::string kernel_path(const char* name) { return std::string(kKernelDir) + name; }

uint32_t bf16_tile_bytes() { return tt::tile_size(tt::DataFormat::Float16_b); }
uint32_t fp32_tile_bytes() { return tt::tile_size(tt::DataFormat::Float32); }

using SlotValue = std::variant<uint32_t, Buffer*>;

KernelDescriptor::RTArgList to_rt_list(const std::vector<SlotValue>& slots) {
    KernelDescriptor::RTArgList list;
    list.reserve(slots.size());
    for (const auto& s : slots) {
        std::visit([&list](auto v) { list.push_back(v); }, s);
    }
    return list;
}

void append_words(std::vector<SlotValue>& dst, const std::vector<uint32_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

void append_words(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

uint32_t pack_xy16(const CoreCoord& c) {
    return static_cast<uint32_t>(c.x & 0xFFFFu) | (static_cast<uint32_t>(c.y & 0xFFFFu) << 16);
}

bool is_port_swapped(
    distributed::MeshDevice* mesh,
    const MeshCoordinate& coord,
    const tt::tt_fabric::FabricNodeId& src_node,
    const tt::tt_fabric::FabricNodeId& dst_node,
    uint32_t link_id,
    const CoreCoord& pcell);

// Disjoint NORM / SWAP port-cell placement on the strip column (sx = gx - 1):
// NORM ports (reader NoC0, sender NoC1) occupy rows [0, max_norm) and SWAP ports (reader NoC1, sender NoC0) occupy
// rows [max_norm, max_norm + max_swap), both using DM_DEDICATED_NOC. Because the two sets are disjoint on every chip,
// all chips share the exact same kernel list and core ranges so merge_per_device_program_descriptors merges the mesh
// into one program with zero DM_DYNAMIC_NOC device overhead.
struct MeshPortLayout {
    uint32_t max_norm = 0;
    uint32_t max_swap = 0;
    // Key: (row, col, dir, link) -> (cell, swapped)
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, std::pair<CoreCoord, bool>> ports;
};

const MeshPortLayout& mesh_port_layout(
    distributed::MeshDevice* mesh, uint32_t gx, uint32_t gy, uint32_t cluster_axis, bool ring, uint32_t L) {
    using Key = std::tuple<int, uint32_t, uint32_t, uint32_t, bool, uint32_t>;
    static ttsl::Indestructible<std::map<Key, MeshPortLayout>> cache;
    static std::mutex cache_mutex;

    const auto& shape = mesh->shape();
    const uint32_t rows = shape[0];
    const uint32_t cols = shape[1];
    const Key key{mesh->id(), rows, cols, cluster_axis, ring, L};
    const std::lock_guard<std::mutex> lock(cache_mutex);
    if (auto it = cache.get().find(key); it != cache.get().end()) {
        return it->second;
    }

    const uint32_t sx = gx - 1;
    const uint32_t G = shape[cluster_axis];
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, bool> sw;
    uint32_t max_norm = 0;
    uint32_t max_swap = 0;

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t col = 0; col < cols; ++col) {
            const MeshCoordinate c(r, col);
            const uint32_t pos = c[cluster_axis];
            const auto src_node = mesh->get_fabric_node_id(c);
            uint32_t n_norm = 0;
            uint32_t n_swap = 0;
            for (uint32_t d : {kFwd, kBwd}) {
                std::optional<uint32_t> q;
                if (d == kFwd) {
                    if (ring) {
                        q = (pos + 1) % G;
                    } else if (pos + 1 < G) {
                        q = pos + 1;
                    }
                } else {
                    if (ring) {
                        q = (pos + G - 1) % G;
                    } else if (pos > 0) {
                        q = pos - 1;
                    }
                }
                if (!q.has_value()) {
                    continue;
                }
                MeshCoordinate peer = c;
                peer[cluster_axis] = *q;
                const auto dst_node = mesh->get_fabric_node_id(peer);
                const auto link_ids = tt::tt_fabric::get_forwarding_link_indices(*mesh, src_node, dst_node);
                for (uint32_t l = 0; l < L && l < link_ids.size(); ++l) {
                    const bool is_sw = is_port_swapped(mesh, c, src_node, dst_node, link_ids[l], CoreCoord(sx, 0));
                    sw[{r, col, d, l}] = is_sw;
                    if (is_sw) {
                        ++n_swap;
                    } else {
                        ++n_norm;
                    }
                }
            }
            max_norm = std::max(max_norm, n_norm);
            max_swap = std::max(max_swap, n_swap);
        }
    }

    // Fallback when disjoint NORM + SWAP would not fit the strip height: keep every port on NORM NoCs.
    if (max_norm + max_swap > gy) {
        max_norm = 2 * L;
        max_swap = 0;
        for (auto& [k, v] : sw) {
            v = false;
        }
    }

    MeshPortLayout layout{.max_norm = max_norm, .max_swap = max_swap};
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t col = 0; col < cols; ++col) {
            uint32_t next_norm = 0;
            uint32_t next_swap = max_norm;
            for (uint32_t d : {kFwd, kBwd}) {
                for (uint32_t l = 0; l < L; ++l) {
                    const auto it = sw.find({r, col, d, l});
                    if (it == sw.end()) {
                        layout.ports[{r, col, d, l}] = {CoreCoord(sx, 0), false};
                    } else if (!it->second) {
                        layout.ports[{r, col, d, l}] = {CoreCoord(sx, next_norm++), false};
                    } else {
                        layout.ports[{r, col, d, l}] = {CoreCoord(sx, next_swap++), true};
                    }
                }
            }
        }
    }
    return cache.get().emplace(key, std::move(layout)).first->second;
}

struct ResourceKey {
    int mesh_id = -1;
    uint32_t mesh_rows = 0;
    uint32_t mesh_cols = 0;
    uint32_t gx = 0;
    uint32_t gy = 0;
    auto operator<=>(const ResourceKey&) const = default;
};

ResourceKey resource_key_of(const distributed::MeshDevice* mesh) {
    const auto& shape = mesh->shape();
    const CoreCoord g = mesh->compute_with_storage_grid_size();
    return ResourceKey{
        .mesh_id = mesh->id(),
        .mesh_rows = shape[0],
        .mesh_cols = shape[1],
        .gx = static_cast<uint32_t>(g.x),
        .gy = static_cast<uint32_t>(g.y),
    };
}

std::mutex& resource_mutex() {
    static ttsl::Indestructible<std::mutex> m;
    return m.get();
}

std::map<ResourceKey, MeshResources>& resource_map() {
    static ttsl::Indestructible<std::map<ResourceKey, MeshResources>> m;
    return m.get();
}

// PORT_NOC = "far" on Blackhole: return true when NoC0 (+X wrapping) reaches the link's Ethernet column in fewer
// horizontal hops than NoC1 (-X wrapping). Computed via public experimental::Device hop queries (zero YAML files).
bool is_port_swapped(
    distributed::MeshDevice* mesh,
    const MeshCoordinate& coord,
    const tt::tt_fabric::FabricNodeId& src_node,
    const tt::tt_fabric::FabricNodeId& dst_node,
    uint32_t link_id,
    const CoreCoord& pcell) {
    if (mesh->arch() != tt::ARCH::BLACKHOLE || std::getenv("TT_METAL_EMULE_MODE") != nullptr) {
        return false;
    }
    try {
        IDevice* dev = tt::tt_metal::internal::get_device(*mesh, coord);
        const CoreCoord eth = tt::tt_fabric::get_forwarding_eth_core(*mesh, src_node, dst_node, link_id);
        const auto c0 = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(*dev, eth, NOC::NOC_0);
        const auto c1 = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(*dev, eth, NOC::NOC_1);
        // On Blackhole (17x12), all Ethernet cores lie on physical row y=1 and functional workers occupy rows 2..11:
        // c0 sits on the bottom worker row (dy0_min = 2) and c1 sits on the top worker row (dy1_min = 1).
        constexpr uint32_t kBhDy0Min = 2;
        constexpr uint32_t kBhDy1Min = 1;
        if (c0.distance_in_noc_hops < kBhDy0Min || c1.distance_in_noc_hops < kBhDy1Min) {
            return false;
        }
        const uint32_t dx0 = (c0.distance_in_noc_hops - kBhDy0Min) +
                             tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                 dev, CoreCoord(pcell.x, c0.logical_coord.y), c0.logical_coord, NOC::NOC_0);
        const uint32_t dx1 = (c1.distance_in_noc_hops - kBhDy1Min) +
                             tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                 dev, CoreCoord(pcell.x, c1.logical_coord.y), c1.logical_coord, NOC::NOC_1);
        return dx0 < dx1;
    } catch (const std::exception&) {
        return false;
    }
}

struct MatmulCore {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t h = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
};

struct PortUnit {
    uint32_t item_idx = 0;
    uint32_t ch = 0;
    uint32_t ord_down = 0;
};

std::map<std::pair<uint32_t, uint32_t>, uint32_t> arrival_ordinals(
    const std::vector<detail::ChipItem>& items, uint32_t arr_bit) {
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> out;
    for (const auto& it : items) {
        if ((it.flags & arr_bit) != 0) {
            const uint32_t ord = static_cast<uint32_t>(out.size());
            out.emplace(std::pair{it.owner, it.ch}, ord);
        }
    }
    return out;
}

CBDescriptor plain_cb(
    uint32_t id,
    uint32_t pages,
    uint32_t page_size,
    tt::DataFormat format,
    const CoreRangeSet& cores,
    const std::optional<TileDescriptor>& tile = std::nullopt) {
    return CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id), .data_format = format, .page_size = page_size, .tile = tile}},
    };
}

// Partition a MeshCoordinateRange along `cluster_axis` into contiguous sub-ranges that share the same per-chip
// compile-time config (Ring / G=2 Line: whole range; G>=3 Line with end policy: [0], [1..G-2], [G-1]).
std::vector<ttnn::MeshCoordinateRange> compatible_sub_ranges(
    const ttnn::MeshCoordinateRange& range, uint32_t cluster_axis, uint32_t G, bool split_ends) {
    if (!split_ends || G <= 2) {
        return {range};
    }
    const auto& s = range.start_coord();
    const auto& e = range.end_coord();
    const uint32_t p0 = s[cluster_axis];
    const uint32_t p1 = e[cluster_axis];
    std::vector<ttnn::MeshCoordinateRange> out;
    auto sub = [&](uint32_t lo, uint32_t hi) {
        if (lo > hi) {
            return;
        }
        ttnn::MeshCoordinate a = s;
        ttnn::MeshCoordinate b = e;
        a[cluster_axis] = lo;
        b[cluster_axis] = hi;
        out.emplace_back(a, b);
    };
    if (p0 == 0) {
        sub(0, 0);
    }
    sub(std::max(1u, p0), std::min(G - 2, p1));
    if (p1 == G - 1) {
        sub(G - 1, G - 1);
    }
    return out;
}

}  // namespace

ProgramDescriptor MatmulReduceScatterProgramFactory::create_descriptor(
    const MatmulReduceScatterParams& attrs,
    const MatmulReduceScatterInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "matmul_reduce_scatter: requires a mesh dispatch coordinate");
    const uint32_t max_cbs = tt::tt_metal::hal::get_num_dataflow_buffers();
    TT_FATAL(
        mrs::cb::MAX_ID < max_cbs,
        "matmul_reduce_scatter: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        mrs::cb::MAX_ID,
        max_cbs);

    const Tensor& a = tensor_args.input_tensor;
    const Tensor& w = tensor_args.weight;
    auto* mesh = a.device();
    const MeshCoordinate& coord = *mesh_dispatch_coordinate;
    const auto plan_ptr = attrs.plan();
    const detail::Plan& plan = *plan_ptr;

    const uint32_t L = attrs.num_links;
    const uint32_t G = plan.G;
    const uint32_t C = plan.C;
    const uint32_t NI = G * C;
    const uint32_t P = plan.P;
    const uint32_t rect_w = plan.rect_w;
    const uint32_t gy = plan.gy;
    const uint32_t half_h = plan.half_h;
    const uint32_t sx = plan.gx - 1;
    const bool ring = attrs.ring;

    const uint32_t p = coord[attrs.cluster_axis];
    const auto coord_at = [&](uint32_t pos) {
        MeshCoordinate c = coord;
        c[attrs.cluster_axis] = pos;
        return c;
    };

    // Per-chip K-block and finish mode (Line end-chip overlap_first_send policy).
    const bool is_end = !ring && (p == 0 || p == G - 1);
    const uint32_t chip_kb = is_end ? plan.end_kb : plan.kb;
    const uint32_t chip_nkb = plan.Kt / chip_kb;
    const bool chip_finish_hold = is_end && plan.end_finish_hold;
    const uint32_t a_round_tiles = plan.a_round_tiles(chip_kb);
    const uint32_t w_round_rows = plan.w_round_rows(chip_kb);

    const uint32_t bf16_bytes = bf16_tile_bytes();
    const uint32_t fp32_bytes = fp32_tile_bytes();
    const uint32_t max_pkt_tiles = std::max(1u, attrs.payload_bytes / bf16_bytes);
    const bool pack = (2u * P) <= max_pkt_tiles;
    const uint32_t pkt_tiles = std::max(1u, pack ? max_pkt_tiles : std::min(max_pkt_tiles, P));

    const auto [arr_fwd_max, arr_bwd_max] = detail::landing_pages_per_dir(G, C, ring);
    const bool alias_landing = ring;
    const uint32_t D_land = std::max({1u, arr_fwd_max, arr_bwd_max});
    const uint32_t fin_pages = plan.d_fin * P;

    const bool precompile = ttnn::up_front_compile::ProgramCollector::active() != nullptr;
    MeshResources* res = precompile ? nullptr : lookup_mesh_resources(mesh);
    const uint32_t arr_fwd_sem =
        res != nullptr ? static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res->sems[ARR_FWD]))
                       : 0u;
    const uint32_t arr_bwd_sem =
        res != nullptr ? static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res->sems[ARR_BWD]))
                       : 0u;
    const uint32_t ready_sem =
        res != nullptr ? static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res->sems[READY]))
                       : 0u;
    Buffer* mbox_buf = res != nullptr ? res->mailbox.buffer() : nullptr;

    const MeshPortLayout& port_layout = mesh_port_layout(mesh, plan.gx, gy, attrs.cluster_axis, ring, L);
    const uint32_t strip_h = port_layout.max_norm + port_layout.max_swap;
    TT_FATAL(strip_h > 0 && strip_h <= gy, "matmul_reduce_scatter: invalid port strip height {}", strip_h);
    const CoreRangeSet rect(CoreRange(CoreCoord(0, 0), CoreCoord(rect_w - 1, gy - 1)));
    const CoreRangeSet strip_crs(CoreRange(CoreCoord(sx, 0), CoreCoord(sx, strip_h - 1)));
    const CoreRangeSet staging_crs = rect.merge(strip_crs);

    // Build per-position item lists (needed for downstream arrival ordinals).
    std::vector<std::array<std::vector<detail::ChipItem>, detail::kHalves>> items_by_pos(G);
    for (uint32_t pos = 0; pos < G; ++pos) {
        items_by_pos[pos] = detail::chip_items(G, pos, C, ring);
    }

    auto load_bits = [&](uint32_t i) -> uint32_t {
        return (detail::loads_operand(plan, true, i) ? mrs::item::LOAD_A : 0u) |
               (detail::loads_operand(plan, false, i) ? mrs::item::LOAD_W : 0u);
    };

    std::array<std::vector<uint32_t>, detail::kHalves> item_words;
    for (uint32_t h = 0; h < detail::kHalves; ++h) {
        item_words[h].reserve(NI);
        for (uint32_t i = 0; i < NI; ++i) {
            const auto& it = items_by_pos[p][h][i];
            const auto [rm, rn] = detail::piece_rot(plan, it.owner, it.ch);
            item_words[h].push_back(it.owner | (it.ch << 8) | (rm << 16) | (rn << 20) | it.flags | load_bits(i));
        }
    }

    std::vector<uint32_t> piece_words;
    piece_words.reserve(detail::kHalves * C * 2);
    for (uint32_t h = 0; h < detail::kHalves; ++h) {
        for (uint32_t ch = 0; ch < C; ++ch) {
            const auto& pc = plan.pieces[h][ch];
            piece_words.push_back(pc.pr | (pc.pc << 16));
            piece_words.push_back(pc.r0 | (pc.c0 << 16));
        }
    }

    std::vector<MatmulCore> cores;
    cores.reserve(static_cast<size_t>(rect_w) * gy);
    for (uint32_t y = 0; y < gy; ++y) {
        for (uint32_t x = 0; x < rect_w; ++x) {
            const uint32_t h = y < half_h ? 0u : 1u;
            const uint32_t yl = y - h * half_h;
            const uint32_t m_idx = plan.orientation == detail::Orientation::MOnY ? yl : x;
            const uint32_t n_idx = plan.orientation == detail::Orientation::MOnY ? x : yl;
            cores.push_back(MatmulCore{.x = x, .y = y, .h = h, .m = m_idx, .n = n_idx, .k = y * rect_w + x});
        }
    }

    auto serves_half = [&](uint32_t dir, uint32_t h) -> bool {
        if (!ring) {
            return true;
        }
        return (dir == kFwd && h == 0) || (dir == kBwd && h == 1);
    };
    auto primary_half = [&](uint32_t dir) -> uint32_t { return (ring && dir == kBwd) ? 1u : 0u; };
    auto neighbour = [&](uint32_t pos, uint32_t dir) -> std::optional<uint32_t> {
        if (dir == kFwd) {
            if (ring) {
                return (pos + 1) % G;
            }
            return pos + 1 < G ? std::optional<uint32_t>(pos + 1) : std::nullopt;
        }
        if (ring) {
            return (pos + G - 1) % G;
        }
        return pos > 0 ? std::optional<uint32_t>(pos - 1) : std::nullopt;
    };
    auto units_for = [&](uint32_t pos, uint32_t dir) -> std::vector<PortUnit> {
        const auto q = neighbour(pos, dir);
        if (!q.has_value()) {
            return {};
        }
        const uint32_t out_bit = dir == kFwd ? mrs::item::OUT_FWD : mrs::item::OUT_BWD;
        const uint32_t arr_bit = dir == kFwd ? mrs::item::ARR_FWD : mrs::item::ARR_BWD;
        const uint32_t h = primary_half(dir);
        const auto down = arrival_ordinals(items_by_pos[*q][h], arr_bit);
        std::vector<PortUnit> out;
        for (uint32_t i = 0; i < NI; ++i) {
            const auto& it = items_by_pos[pos][h][i];
            if ((it.flags & out_bit) != 0) {
                out.push_back(PortUnit{.item_idx = i, .ch = it.ch, .ord_down = down.at({it.owner, it.ch})});
            }
        }
        return out;
    };

    // served[dir][link] -> ordered matmul cores served by port (dir, link).
    std::array<std::vector<std::vector<MatmulCore>>, 2> served{
        std::vector<std::vector<MatmulCore>>(L), std::vector<std::vector<MatmulCore>>(L)};
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> slot_of;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<MatmulCore>> followers;
    for (uint32_t d : {kFwd, kBwd}) {
        for (uint32_t l = 0; l < L; ++l) {
            auto& lst = served[d][l];
            for (const auto& c : cores) {
                if (c.k % L == l && serves_half(d, c.h)) {
                    slot_of[{d, l, c.k}] = static_cast<uint32_t>(lst.size());
                    lst.push_back(c);
                }
            }
            for (size_t g0 = 0; g0 < lst.size(); g0 += detail::kArrivalFlushGroup) {
                const size_t g1 = std::min(lst.size(), g0 + detail::kArrivalFlushGroup);
                auto& f = followers[{d, lst[g1 - 1].k}];
                f.insert(
                    f.end(), lst.begin() + static_cast<ptrdiff_t>(g0), lst.begin() + static_cast<ptrdiff_t>(g1 - 1));
            }
        }
    }

    auto vcore = [&](uint32_t x, uint32_t y) { return mesh->worker_core_from_logical_core(CoreCoord(x, y)); };
    auto port_entry = [&](const MeshCoordinate& c, uint32_t d, uint32_t l) {
        return port_layout.ports.at({c[0], c[1], d, l});
    };
    auto vport = [&](const MeshCoordinate& c, uint32_t d, uint32_t l) {
        return mesh->worker_core_from_logical_core(port_entry(c, d, l).first);
    };

    // ---- ProgramDescriptor ----
    ProgramDescriptor desc;
    const TileDescriptor tile_desc(a.tensor_spec().tile());

    // 1. Program-owned staging CBs FIRST on staging_crs (rect U strip_crs), so CB_FINISHED and CB_LAND_* start at
    //    the exact same L1 address on every matmul core and every port core of every chip (even across Line end/mid).
    desc.cbs.push_back(
        plain_cb(mrs::cb::FINISHED, fin_pages, bf16_bytes, tt::DataFormat::Float16_b, staging_crs, tile_desc));
    if (alias_landing) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = D_land * P * bf16_bytes,
            .core_ranges = staging_crs,
            .format_descriptors =
                {
                    CBFormatDescriptor{
                        .buffer_index = static_cast<uint8_t>(mrs::cb::LANDING_FWD),
                        .data_format = tt::DataFormat::Float16_b,
                        .page_size = bf16_bytes,
                        .tile = tile_desc},
                    CBFormatDescriptor{
                        .buffer_index = static_cast<uint8_t>(mrs::cb::LANDING_BWD),
                        .data_format = tt::DataFormat::Float16_b,
                        .page_size = bf16_bytes,
                        .tile = tile_desc},
                },
        });
    } else {
        desc.cbs.push_back(
            plain_cb(mrs::cb::LANDING_FWD, D_land * P, bf16_bytes, tt::DataFormat::Float16_b, staging_crs, tile_desc));
        desc.cbs.push_back(
            plain_cb(mrs::cb::LANDING_BWD, D_land * P, bf16_bytes, tt::DataFormat::Float16_b, staging_crs, tile_desc));
    }

    // 2. Matmul operand & scratch CBs on rect.
    desc.cbs.push_back(plain_cb(
        mrs::cb::ACT_WINDOW,
        plan.cap_pages(true, chip_kb),
        plan.a_tile_bytes,
        datatype_to_dataformat_converter(a.dtype()),
        rect,
        tile_desc));
    desc.cbs.push_back(plain_cb(
        mrs::cb::WEIGHT_WINDOW,
        plan.cap_pages(false, chip_kb),
        plan.w_tile_bytes,
        datatype_to_dataformat_converter(w.dtype()),
        rect,
        tile_desc));
    desc.cbs.push_back(plain_cb(mrs::cb::ZERO, 1, bf16_bytes, tt::DataFormat::Float16_b, rect, tile_desc));

    const uint32_t wmc_rpw = tt::div_up(chip_kb, w_round_rows);
    const uint32_t wmc_ring = 2 * wmc_rpw + 2;
    const uint32_t wmc_bytes = tt::round_up(wmc_ring * 8u, 16u);
    desc.cbs.push_back(plain_cb(mrs::cb::WMC_RING, 1, wmc_bytes, tt::DataFormat::Float16_b, rect));

    if (chip_finish_hold) {
        desc.cbs.push_back(
            plain_cb(mrs::cb::HOLD, plan.spill_pages, fp32_bytes, tt::DataFormat::Float32, rect, tile_desc));
    }
    if (chip_nkb > 1) {
        desc.cbs.push_back(
            plain_cb(mrs::cb::PARTIAL_SPILL, plan.spill_pages, fp32_bytes, tt::DataFormat::Float32, rect, tile_desc));
    }
    // Port stage CB on the full strip_crs so G=2 Line end chips have identical CB descriptors and merge into 1 program.
    desc.cbs.push_back(plain_cb(
        mrs::cb::PORT_STAGE,
        detail::kStageDepth,
        pkt_tiles * bf16_bytes,
        tt::DataFormat::Float16_b,
        strip_crs,
        tile_desc));

    // ---- Program semaphores (before Mcast attaches its own) ----
    for (uint32_t expected : {mrs::sem::CONSUMED_FWD, mrs::sem::CONSUMED_BWD}) {
        const auto free_id = desc.find_available_semaphore_id(CoreCoord(0, 0), tt::CoreType::WORKER);
        TT_FATAL(
            free_id.has_value() && *free_id == expected,
            "matmul_reduce_scatter: semaphore id {} is not free on matmul core (0, 0)",
            expected);
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = expected, .core_type = tt::CoreType::WORKER, .core_ranges = rect, .initial_value = 0});
    }

    // ---- Compile-time args ----
    std::vector<uint32_t> reader_ct(mrs::reader_ct::COUNT);
    reader_ct[mrs::reader_ct::KT] = plan.Kt;
    reader_ct[mrs::reader_ct::KB] = chip_kb;
    reader_ct[mrs::reader_ct::NKB] = chip_nkb;
    reader_ct[mrs::reader_ct::NOM_M] = plan.nom_m;
    reader_ct[mrs::reader_ct::NOM_N] = plan.nom_n;
    reader_ct[mrs::reader_ct::LINES_M] = plan.lines_m;
    reader_ct[mrs::reader_ct::LINES_N] = plan.lines_n;
    reader_ct[mrs::reader_ct::BLK_ROWS] = plan.blk_rows;
    reader_ct[mrs::reader_ct::BLK_COLS] = plan.blk_cols;
    reader_ct[mrs::reader_ct::NT] = plan.Nt;
    reader_ct[mrs::reader_ct::SCATTER_ROWS] = plan.scatter_rows ? 1u : 0u;
    reader_ct[mrs::reader_ct::C] = C;
    reader_ct[mrs::reader_ct::NI] = NI;
    reader_ct[mrs::reader_ct::A_TILE_BYTES] = plan.a_tile_bytes;
    reader_ct[mrs::reader_ct::W_TILE_BYTES] = plan.w_tile_bytes;
    reader_ct[mrs::reader_ct::A_ROUND_TILES] = a_round_tiles;
    reader_ct[mrs::reader_ct::W_ROUND_ROWS] = w_round_rows;
    reader_ct[mrs::reader_ct::ASYNC_MCAST] = detail::kAsyncMcast ? 1u : 0u;
    reader_ct[mrs::reader_ct::A_SINGLE_SLOT] = plan.cap_pages(true, chip_kb) < 2 * plan.nom_m * chip_kb ? 1u : 0u;
    reader_ct[mrs::reader_ct::W_SINGLE_SLOT] = plan.cap_pages(false, chip_kb) < 2 * chip_kb * plan.nom_n ? 1u : 0u;
    reader_ct[mrs::reader_ct::W_INTERLEAVED] = (w.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                                                w.memory_config().buffer_type() == BufferType::DRAM)
                                                   ? 1u
                                                   : 0u;
    reader_ct[mrs::reader_ct::W_FIRST] =
        (plan.a_mode != detail::ResidencyMode::Stream && plan.w_mode == detail::ResidencyMode::Stream) ? 1u : 0u;
    TensorAccessorArgs(*a.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*w.buffer()).append_to(reader_ct);

    std::vector<uint32_t> compute_ct(mrs::compute_ct::COUNT);
    compute_ct[mrs::compute_ct::KB] = chip_kb;
    compute_ct[mrs::compute_ct::NKB] = chip_nkb;
    compute_ct[mrs::compute_ct::NOM_M] = plan.nom_m;
    compute_ct[mrs::compute_ct::NOM_N] = plan.nom_n;
    compute_ct[mrs::compute_ct::LINES_M] = plan.lines_m;
    compute_ct[mrs::compute_ct::LINES_N] = plan.lines_n;
    compute_ct[mrs::compute_ct::C] = C;
    compute_ct[mrs::compute_ct::NI] = NI;
    compute_ct[mrs::compute_ct::P_FIN] = P;
    compute_ct[mrs::compute_ct::P_LAND] = P;
    compute_ct[mrs::compute_ct::SB_LIMIT] = plan.sb_limit();
    compute_ct[mrs::compute_ct::SPILL_PAGES] = plan.spill_pages;
    compute_ct[mrs::compute_ct::FINISH_HOLD] = chip_finish_hold ? 1u : 0u;
    compute_ct[mrs::compute_ct::HOLD_PAGES] = plan.spill_pages;
    compute_ct[mrs::compute_ct::L1_ACC] = detail::kPackerL1Acc ? 1u : 0u;

    std::vector<uint32_t> writer_ct(mrs::writer_ct::COUNT);
    writer_ct[mrs::writer_ct::C] = C;
    writer_ct[mrs::writer_ct::NI] = NI;
    writer_ct[mrs::writer_ct::P_FIN] = P;
    writer_ct[mrs::writer_ct::P_LAND] = P;
    writer_ct[mrs::writer_ct::D_FIN] = plan.d_fin;
    writer_ct[mrs::writer_ct::LINES_M] = plan.lines_m;
    writer_ct[mrs::writer_ct::LINES_N] = plan.lines_n;
    writer_ct[mrs::writer_ct::OUT_ROW_TILES] = plan.blk_cols;
    writer_ct[mrs::writer_ct::TILE_BYTES] = bf16_bytes;
    writer_ct[mrs::writer_ct::SB_LIMIT] = plan.sb_limit();
    writer_ct[mrs::writer_ct::NUM_LINKS] = L;
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    std::vector<uint32_t> port_reader_ct(mrs::port_reader_ct::COUNT);
    port_reader_ct[mrs::port_reader_ct::C] = C;
    port_reader_ct[mrs::port_reader_ct::P_FIN] = P;
    port_reader_ct[mrs::port_reader_ct::D_FIN] = plan.d_fin;
    port_reader_ct[mrs::port_reader_ct::PKT_TILES] = pkt_tiles;
    port_reader_ct[mrs::port_reader_ct::D_STAGE] = detail::kStageDepth;
    port_reader_ct[mrs::port_reader_ct::LINES_M] = plan.lines_m;
    port_reader_ct[mrs::port_reader_ct::LINES_N] = plan.lines_n;
    port_reader_ct[mrs::port_reader_ct::TILE_BYTES] = bf16_bytes;
    port_reader_ct[mrs::port_reader_ct::DEPTH] = detail::kPortReadDepth;
    port_reader_ct[mrs::port_reader_ct::MBOX_STRIDE] = detail::kMailboxStride;
    port_reader_ct[mrs::port_reader_ct::FLUSH_GROUP] = detail::kArrivalFlushGroup;
    port_reader_ct[mrs::port_reader_ct::PACK] = pack ? 1u : 0u;

    std::vector<uint32_t> port_sender_ct(mrs::port_sender_ct::COUNT);
    port_sender_ct[mrs::port_sender_ct::C] = C;
    port_sender_ct[mrs::port_sender_ct::P_LAND] = P;
    port_sender_ct[mrs::port_sender_ct::D_LAND] = D_land;
    port_sender_ct[mrs::port_sender_ct::PKT_TILES] = pkt_tiles;
    port_sender_ct[mrs::port_sender_ct::D_STAGE] = detail::kStageDepth;
    port_sender_ct[mrs::port_sender_ct::LINES_M] = plan.lines_m;
    port_sender_ct[mrs::port_sender_ct::LINES_N] = plan.lines_n;
    port_sender_ct[mrs::port_sender_ct::TILE_BYTES] = bf16_bytes;
    port_sender_ct[mrs::port_sender_ct::BATCH] = detail::kStageBatch;
    port_sender_ct[mrs::port_sender_ct::FLUSH_GROUP] = detail::kArrivalFlushGroup;
    port_sender_ct[mrs::port_sender_ct::PACK] = pack ? 1u : 0u;

    // ---- Common runtime args (minimal per kernel; moving addresses sit first, outside per-device item_words) ----
    std::vector<SlotValue> reader_common(mrs::reader_common::COUNT, 0u);
    reader_common[mrs::reader_common::A_ADDR] = a.buffer();
    reader_common[mrs::reader_common::W_ADDR] = w.buffer();
    append_words(reader_common, piece_words);
    append_words(reader_common, item_words[0]);
    append_words(reader_common, item_words[1]);

    std::vector<SlotValue> compute_common;
    append_words(compute_common, piece_words);
    append_words(compute_common, item_words[0]);
    append_words(compute_common, item_words[1]);

    std::vector<SlotValue> writer_common(mrs::writer_common::COUNT, 0u);
    writer_common[mrs::writer_common::OUT_ADDR] = output.buffer();
    writer_common[mrs::writer_common::MAILBOX_ADDR] = mbox_buf;
    writer_common[mrs::writer_common::ARR_FWD_SEM] = arr_fwd_sem;
    writer_common[mrs::writer_common::ARR_BWD_SEM] = arr_bwd_sem;
    append_words(writer_common, piece_words);
    // Contiguous per-chip tail: port_fwd_xy, port_bwd_xy, item_words (1 per-device common-arg field).
    for (uint32_t l = 0; l < L; ++l) {
        writer_common.emplace_back(pack_xy16(vport(coord, kFwd, l)));
    }
    for (uint32_t l = 0; l < L; ++l) {
        writer_common.emplace_back(pack_xy16(vport(coord, kBwd, l)));
    }
    append_words(writer_common, item_words[0]);
    append_words(writer_common, item_words[1]);

    // ---- Matmul kernels ----
    KernelDescriptor reader;
    reader.kernel_source = kernel_path("matmul_reduce_scatter_reader.cpp");
    reader.core_ranges = rect;
    reader.compile_time_args = std::move(reader_ct);
    reader.config = ReaderConfigDescriptor{};
    reader.emplace_common_runtime_args(to_rt_list(reader_common));

    ComputeConfigDescriptor compute_cfg{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = plan.full_sync,
        .math_approx_mode = attrs.math_approx_mode,
    };
    if (chip_nkb > 1 || chip_finish_hold) {
        std::vector<UnpackToDestMode> modes(max_cbs, UnpackToDestMode::Default);
        if (chip_nkb > 1) {
            modes[mrs::cb::PARTIAL_SPILL] = UnpackToDestMode::UnpackToDestFp32;
        }
        if (chip_finish_hold) {
            modes[mrs::cb::HOLD] = UnpackToDestMode::UnpackToDestFp32;
        }
        compute_cfg.unpack_to_dest_mode = std::move(modes);
    }

    KernelDescriptor compute;
    compute.kernel_source = kernel_path("matmul_reduce_scatter_compute.cpp");
    compute.core_ranges = rect;
    compute.compile_time_args = std::move(compute_ct);
    compute.config = std::move(compute_cfg);
    compute.emplace_common_runtime_args(to_rt_list(compute_common));

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("matmul_reduce_scatter_writer.cpp");
    writer.core_ranges = rect;
    writer.compile_time_args = std::move(writer_ct);
    writer.config = WriterConfigDescriptor{};
    writer.emplace_common_runtime_args(to_rt_list(writer_common));

    // Populate compact per-core args BEFORE Mcast::attach (so Mcast::attach does not pad non-leaders for followers).
    std::vector<std::vector<uint32_t>> writer_followers(cores.size());
    for (size_t idx = 0; idx < cores.size(); ++idx) {
        const auto& c = cores[idx];
        const CoreCoord core(c.x, c.y);
        const uint32_t link = c.k % L;
        const uint32_t packed_coord = c.m | (c.n << 8) | (c.h << 16) | (link << 24);
        reader.runtime_args.emplace_back(core, std::vector<uint32_t>{packed_coord});
        compute.runtime_args.emplace_back(core, std::vector<uint32_t>{packed_coord});

        auto slot_or_zero = [&](uint32_t d) -> uint32_t {
            const auto it = slot_of.find({d, link, c.k});
            return it == slot_of.end() ? 0u : it->second * detail::kMailboxStride;
        };
        const uint32_t packed_mbox = slot_or_zero(kFwd) | (slot_or_zero(kBwd) << 16);

        uint32_t n_f_fwd = 0;
        uint32_t n_f_bwd = 0;
        if (const auto it = followers.find({kFwd, c.k}); it != followers.end()) {
            n_f_fwd = static_cast<uint32_t>(it->second.size());
            for (const auto& fc : it->second) {
                writer_followers[idx].push_back(pack_xy16(vcore(fc.x, fc.y)));
            }
        }
        if (const auto it = followers.find({kBwd, c.k}); it != followers.end()) {
            n_f_bwd = static_cast<uint32_t>(it->second.size());
            for (const auto& fc : it->second) {
                writer_followers[idx].push_back(pack_xy16(vcore(fc.x, fc.y)));
            }
        }
        std::vector<uint32_t> w_rt(mrs::writer_rt::COUNT);
        w_rt[mrs::writer_rt::PACKED_COORD] = packed_coord;
        w_rt[mrs::writer_rt::PACKED_MBOX] = packed_mbox;
        w_rt[mrs::writer_rt::PACKED_FOLLOW] = n_f_fwd | (n_f_bwd << 8);
        writer.runtime_args.emplace_back(core, std::move(w_rt));
    }

    // ---- Multicast families ("a" on NoC0, "w" on NoC1 with reader->writer hand-off) ----
    const bool a_lines_rows = plan.orientation == detail::Orientation::MOnY;
    uint32_t a_group = a_lines_rows ? rect_w : half_h;
    const McastCoreOrder a_order = a_lines_rows ? McastCoreOrder::RowMajor : McastCoreOrder::ColumnMajor;
    const uint32_t w_group = a_lines_rows ? half_h : rect_w;
    const McastCoreOrder w_order = a_lines_rows ? McastCoreOrder::ColumnMajor : McastCoreOrder::RowMajor;
    if (!a_lines_rows && detail::a_halves_match(plan, items_by_pos[p])) {
        a_group = gy;
    }

    const McastConfig mc_a_cfg{.noc = NOC::NOC_0, .handshake = true};
    const McastConfig mc_w_cfg{.noc = NOC::NOC_1, .handshake = true};
    const McastFixedSenderConfig sender_cfg{.sender_index = 0, .placement = McastSenderPlacement::Staggered};

    const Mcast mc_a(*mesh, mc_a_cfg, rect, a_group, sender_cfg, a_order);
    const Mcast mc_w(*mesh, mc_w_cfg, rect, w_group, sender_cfg, w_order);
    {
        const std::array a_kernels{std::ref(reader)};
        mc_a.attach(desc, "a", a_kernels, mrs::sem::COUNT);
    }
    const uint32_t w_first_sem = mc_a.next_semaphore_id();
    const uint32_t per_family = w_first_sem - mrs::sem::COUNT;
    const uint32_t sem_ready = w_first_sem + per_family;
    const uint32_t sem_freed = sem_ready + 1;

    const std::vector<std::pair<std::string, std::string>> wmc_defs{
        {"MRS_WMC_RING", std::to_string(wmc_ring)},
        {"MRS_WMC_SEM_READY", std::to_string(sem_ready)},
        {"MRS_WMC_SEM_FREED", std::to_string(sem_freed)},
    };
    reader.defines.insert(reader.defines.end(), wmc_defs.begin(), wmc_defs.end());
    writer.defines.insert(writer.defines.end(), wmc_defs.begin(), wmc_defs.end());

    // Present reader as NoC1 while attaching mc_w (only writer sends on NoC1; reader only receives).
    const auto saved_reader_cfg = reader.config;
    reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
    {
        const std::array w_kernels{std::ref(reader), std::ref(writer)};
        mc_w.attach(desc, "w", w_kernels, w_first_sem);
    }
    reader.config = saved_reader_cfg;
    TT_FATAL(
        mc_w.next_semaphore_id() == sem_ready,
        "matmul_reduce_scatter: W multicast semaphore id mismatch ({} != {})",
        mc_w.next_semaphore_id(),
        sem_ready);
    for (uint32_t s : {sem_ready, sem_freed}) {
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = s, .core_type = tt::CoreType::WORKER, .core_ranges = rect, .initial_value = 0});
    }

    // Append leader follower lists AFTER mc_w.attach so non-leader cores stay tiny.
    for (size_t idx = 0; idx < cores.size(); ++idx) {
        if (writer_followers[idx].empty()) {
            continue;
        }
        auto& rt = writer.runtime_args[idx].second;
        const auto follow_off = static_cast<uint32_t>(rt.size());
        rt[mrs::writer_rt::PACKED_FOLLOW] |= (follow_off << 16);
        append_words(rt, writer_followers[idx]);
    }

    // ---- Port kernels (disjoint NORM and SWAP strip cells, 100% DM_DEDICATED_NOC, full mesh merging) ----
    std::vector<SlotValue> pr_common(mrs::port_reader_common::COUNT, 0u);
    pr_common[mrs::port_reader_common::MAILBOX_ADDR] = mbox_buf;
    append_words(pr_common, piece_words);
    const auto pr_common_list = to_rt_list(pr_common);

    std::vector<SlotValue> ps_common(mrs::port_sender_common::COUNT, 0u);
    ps_common[mrs::port_sender_common::ARR_FWD_SEM] = arr_fwd_sem;
    ps_common[mrs::port_sender_common::ARR_BWD_SEM] = arr_bwd_sem;
    ps_common[mrs::port_sender_common::READY_ADDR] = ready_sem;
    append_words(ps_common, piece_words);
    const auto ps_common_list = to_rt_list(ps_common);

    const auto src_node = mesh->get_fabric_node_id(coord);
    std::map<CoreCoord, std::vector<uint32_t>> pr_norm_rt, ps_norm_rt, pr_swap_rt, ps_swap_rt;
    for (uint32_t d : {kFwd, kBwd}) {
        const auto q = neighbour(p, d);
        if (!q.has_value()) {
            continue;
        }
        const uint32_t opp = d == kFwd ? kBwd : kFwd;
        const auto my_units = units_for(p, d);
        const auto peer_units = units_for(*q, opp);
        const bool send_ready = !peer_units.empty();
        if (my_units.empty() && !send_ready) {
            continue;
        }
        const MeshCoordinate peer_coord = coord_at(*q);
        const auto dst_node = mesh->get_fabric_node_id(peer_coord);
        const auto link_ids = tt::tt_fabric::get_forwarding_link_indices(*mesh, src_node, dst_node);
        TT_FATAL(
            L <= link_ids.size(),
            "matmul_reduce_scatter: chip {} needs {} link(s), only {} available",
            p,
            L,
            link_ids.size());

        const uint32_t h_d = primary_half(d);
        std::vector<uint32_t> unit_words;
        unit_words.reserve(my_units.size() * 2);
        for (const auto& u : my_units) {
            TT_FATAL(
                u.ord_down < D_land, "matmul_reduce_scatter: arrival ordinal {} exceeds D_land {}", u.ord_down, D_land);
            const auto [rm, rn] = detail::piece_rot(plan, items_by_pos[p][h_d][u.item_idx].owner, u.ch);
            unit_words.push_back(u.item_idx);
            unit_words.push_back(u.ch | (rm << 8) | (rn << 12) | (u.ord_down << 16));
        }

        const uint32_t land_cb = d == kFwd ? mrs::cb::LANDING_FWD : mrs::cb::LANDING_BWD;
        const uint32_t consumed_sem = d == kFwd ? mrs::sem::CONSUMED_FWD : mrs::sem::CONSUMED_BWD;

        for (uint32_t l = 0; l < L; ++l) {
            const auto [pcell, swapped] = port_entry(coord, d, l);

            std::vector<uint32_t> core_words;
            core_words.reserve(served[d][l].size());
            for (const auto& c : served[d][l]) {
                const CoreCoord vc = vcore(c.x, c.y);
                core_words.push_back(
                    static_cast<uint32_t>(vc.x & 0xFFu) | (static_cast<uint32_t>(vc.y & 0xFFu) << 8) | (c.m << 16) |
                    (c.n << 21) | (c.h << 26));
            }

            std::vector<uint32_t> pr_rt(mrs::port_reader_rt::COUNT);
            pr_rt[mrs::port_reader_rt::N_CORES] = static_cast<uint32_t>(core_words.size());
            pr_rt[mrs::port_reader_rt::N_UNITS] = static_cast<uint32_t>(my_units.size());
            append_words(pr_rt, core_words);
            pr_rt.push_back(consumed_sem);
            append_words(pr_rt, unit_words);

            const CoreCoord rv = vport(peer_coord, opp, l);
            std::vector<uint32_t> ps_rt(mrs::port_sender_rt::COUNT);
            ps_rt[mrs::port_sender_rt::N_CORES] = static_cast<uint32_t>(core_words.size());
            ps_rt[mrs::port_sender_rt::N_UNITS] = static_cast<uint32_t>(my_units.size());
            append_words(ps_rt, core_words);
            ps_rt.push_back(land_cb | (d << 8) | (send_ready ? (1u << 16) : 0u));
            ps_rt.push_back(pack_xy16(rv));
            ps_rt.push_back(
                static_cast<uint32_t>(dst_node.chip_id & 0xFFFFu) |
                (static_cast<uint32_t>(*dst_node.mesh_id & 0xFFFFu) << 16));
            append_words(ps_rt, unit_words);
            tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
                *mesh, src_node, dst_node, link_ids[l], desc, pcell, ps_rt, tt::CoreType::WORKER);

            if (swapped) {
                pr_swap_rt.emplace(pcell, std::move(pr_rt));
                ps_swap_rt.emplace(pcell, std::move(ps_rt));
            } else {
                pr_norm_rt.emplace(pcell, std::move(pr_rt));
                ps_norm_rt.emplace(pcell, std::move(ps_rt));
            }
        }
    }
    TT_FATAL(!pr_norm_rt.empty() || !pr_swap_rt.empty(), "matmul_reduce_scatter: chip {} has no active ports", p);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(compute));
    desc.kernels.push_back(std::move(writer));

    auto emit_port_pair = [&](uint32_t y0,
                              uint32_t count,
                              NOC r_noc,
                              NOC s_noc,
                              std::map<CoreCoord, std::vector<uint32_t>>& pr_map,
                              std::map<CoreCoord, std::vector<uint32_t>>& ps_map) {
        if (count == 0) {
            return;
        }
        const CoreRangeSet crs(CoreRange(CoreCoord(sx, y0), CoreCoord(sx, y0 + count - 1)));
        KernelDescriptor pr;
        pr.kernel_source = kernel_path("matmul_reduce_scatter_port_reader.cpp");
        pr.core_ranges = crs;
        pr.compile_time_args = port_reader_ct;
        pr.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = r_noc};
        pr.emplace_common_runtime_args(pr_common_list);

        KernelDescriptor ps;
        ps.kernel_source = kernel_path("matmul_reduce_scatter_port_sender.cpp");
        ps.core_ranges = crs;
        ps.compile_time_args = port_sender_ct;
        ps.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = s_noc};
        ps.emplace_common_runtime_args(ps_common_list);

        for (uint32_t y = y0; y < y0 + count; ++y) {
            const CoreCoord cell(sx, y);
            if (auto it = pr_map.find(cell); it != pr_map.end()) {
                pr.runtime_args.emplace_back(cell, std::move(it->second));
            } else {
                pr.runtime_args.emplace_back(cell, std::vector<uint32_t>(mrs::port_reader_rt::COUNT + 1, 0u));
            }
            if (auto it = ps_map.find(cell); it != ps_map.end()) {
                ps.runtime_args.emplace_back(cell, std::move(it->second));
            } else {
                ps.runtime_args.emplace_back(
                    cell,
                    std::vector<uint32_t>(
                        static_cast<uint32_t>(mrs::port_sender_rt::COUNT) +
                            static_cast<uint32_t>(mrs::port_sender_rt::tail::COUNT),
                        0u));
            }
        }
        desc.kernels.push_back(std::move(pr));
        desc.kernels.push_back(std::move(ps));
    };

    emit_port_pair(0, port_layout.max_norm, NOC::NOC_0, NOC::NOC_1, pr_norm_rt, ps_norm_rt);
    emit_port_pair(port_layout.max_norm, port_layout.max_swap, NOC::NOC_1, NOC::NOC_0, pr_swap_rt, ps_swap_rt);
    return desc;
}

MatmulReduceScatterMeshWorkloadFactory::cached_mesh_workload_t
MatmulReduceScatterMeshWorkloadFactory::create_mesh_workload(
    const MatmulReduceScatterParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MatmulReduceScatterInputs& tensor_args,
    Tensor& output) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    auto& mesh_device = *tensor_args.input_tensor.device();
    const auto plan_ptr = attrs.plan();
    const bool split_ends =
        !attrs.ring && plan_ptr->G >= 3 && (plan_ptr->end_kb != plan_ptr->kb || plan_ptr->end_finish_hold);

    auto add = [&](const ttnn::MeshCoordinateRange& range, Program program) {
        shared_variables_t sv{
            .reader = GetCommonRuntimeArgs(program, mrs::kernel_index::READER),
            .writer = GetCommonRuntimeArgs(program, mrs::kernel_index::WRITER),
        };
        workload.add_program(range, std::move(program));
        shared.emplace(range, sv);
    };

    ttnn::ProgramMergeOptions options;
    options.pad_runtime_args = true;
    options.idle_runtime_args = [](size_t kernel_index, const CoreCoord&) -> std::optional<std::vector<uint32_t>> {
        if (kernel_index < mrs::kernel_index::FIRST_PORT) {
            return std::nullopt;
        }
        if (((kernel_index - mrs::kernel_index::FIRST_PORT) & 1u) == 0u) {
            return std::vector<uint32_t>(mrs::port_reader_rt::COUNT + 1, 0u);
        }
        return std::vector<uint32_t>(
            static_cast<uint32_t>(mrs::port_sender_rt::COUNT) + static_cast<uint32_t>(mrs::port_sender_rt::tail::COUNT),
            0u);
    };

    for (const auto& outer_range : tensor_coords.ranges()) {
        for (const auto& range : compatible_sub_ranges(outer_range, attrs.cluster_axis, plan_ptr->G, split_ends)) {
            std::vector<ProgramDescriptor> descriptors;
            descriptors.reserve(range.shape().mesh_size());
            for (const auto& coord : range) {
                descriptors.push_back(
                    MatmulReduceScatterProgramFactory::create_descriptor(attrs, tensor_args, output, coord));
            }
            auto merged = descriptors.size() > 1 &&
                                  tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(mesh_device, range)
                              ? ttnn::merge_per_device_program_descriptors(descriptors, options)
                              : std::nullopt;
            if (merged.has_value()) {
                add(range, Program{mesh_device, merged->descriptor});
                ttnn::apply_per_device_runtime_args(workload, range, merged->per_device_runtime_args);
                continue;
            }
            size_t i = 0;
            for (const auto& coord : range) {
                add(ttnn::MeshCoordinateRange(coord), Program{mesh_device, descriptors[i++]});
            }
        }
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void MatmulReduceScatterMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const MatmulReduceScatterParams& /*attrs*/,
    const MatmulReduceScatterInputs& tensor_args,
    Tensor& output) {
    const auto a_addr = static_cast<uint32_t>(tensor_args.input_tensor.mesh_buffer().address());
    const auto w_addr = static_cast<uint32_t>(tensor_args.weight.mesh_buffer().address());
    const auto out_addr = static_cast<uint32_t>(output.mesh_buffer().address());

    auto& first = cached.shared_variables.begin()->second;
    if (first.applied_valid && first.applied_a_addr == a_addr && first.applied_w_addr == w_addr &&
        first.applied_out_addr == out_addr) {
        return;
    }
    first.applied_valid = false;
    for (const auto& [range, sv] : cached.shared_variables) {
        sv.reader.get()[mrs::reader_common::A_ADDR] = a_addr;
        sv.reader.get()[mrs::reader_common::W_ADDR] = w_addr;
        sv.writer.get()[mrs::writer_common::OUT_ADDR] = out_addr;
    }
    first.applied_a_addr = a_addr;
    first.applied_w_addr = w_addr;
    first.applied_out_addr = out_addr;
    first.applied_valid = true;
}

MeshResources* ensure_mesh_resources(distributed::MeshDevice* mesh) {
    if (ttnn::up_front_compile::ProgramCollector::active() != nullptr) {
        return nullptr;
    }
    const auto& shape = mesh->shape();
    thread_local int tl_mesh_id = -1;
    thread_local uint32_t tl_rows = 0;
    thread_local uint32_t tl_cols = 0;
    thread_local MeshResources* tl_res = nullptr;
    if (tl_res != nullptr && tl_mesh_id == mesh->id() && tl_rows == shape[0] && tl_cols == shape[1]) {
        return tl_res;
    }
    const ResourceKey key = resource_key_of(mesh);
    const std::lock_guard<std::mutex> lock(resource_mutex());
    auto& resources = resource_map();
    auto it = resources.find(key);
    if (it != resources.end()) {
        tl_mesh_id = key.mesh_id;
        tl_rows = key.mesh_rows;
        tl_cols = key.mesh_cols;
        tl_res = &it->second;
        return tl_res;
    }
    for (uint8_t cq = 0; cq < mesh->num_hw_cqs(); ++cq) {
        TT_FATAL(
            !mesh->mesh_command_queue(cq).trace_id().has_value(),
            "matmul_reduce_scatter: the first call on a mesh creates its semaphores and mailbox and cannot be traced; "
            "call the op once before begin_trace_capture");
    }
    const uint32_t rect_w = key.gx - 1;
    const CoreRangeSet rect(CoreRange(CoreCoord(0, 0), CoreCoord(rect_w - 1, key.gy - 1)));
    const CoreRangeSet full_strip(CoreRange(CoreCoord(rect_w, 0), CoreCoord(rect_w, key.gy - 1)));

    const BufferType resident = ttnn::ccl::prefer_l1_small_buffer_type(*mesh);
    std::array<GlobalSemaphore, 3> sems{
        ttnn::global_semaphore::create_global_semaphore(mesh, rect, 0, resident),
        ttnn::global_semaphore::create_global_semaphore(mesh, rect, 0, resident),
        ttnn::global_semaphore::create_global_semaphore(mesh, full_strip, 0, resident),
    };
    const uint32_t max_served = rect_w * key.gy;
    const uint32_t mbox_words = max_served * (detail::kMailboxStride / static_cast<uint32_t>(sizeof(uint32_t)));
    const bool mbox_fits = resident == BufferType::L1_SMALL &&
                           mesh->allocator()->get_statistics(BufferType::L1_SMALL).largest_free_block_bytes >=
                               mbox_words * sizeof(uint32_t);
    const BufferType mbox_type = mbox_fits ? BufferType::L1_SMALL : BufferType::L1;
    ttnn::ccl::warn_if_semaphores_fall_back_to_l1(resident);
    const MemoryConfig mbox_cfg(
        TensorMemoryLayout::HEIGHT_SHARDED,
        mbox_type,
        ShardSpec(full_strip, {1, mbox_words}, ShardOrientation::ROW_MAJOR));
    const TensorSpec mbox_spec(
        ttnn::Shape({key.gy, mbox_words}), TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), mbox_cfg));
    Tensor mailbox =
        Tensor::from_vector(std::vector<uint32_t>(static_cast<size_t>(key.gy) * mbox_words, 0u), mbox_spec, mesh);
    tt::tt_metal::distributed::Synchronize(mesh, std::nullopt);
    it = resources.emplace(key, MeshResources{.sems = std::move(sems), .mailbox = std::move(mailbox)}).first;
    return &it->second;
}

MeshResources* lookup_mesh_resources(distributed::MeshDevice* mesh) {
    if (ttnn::up_front_compile::ProgramCollector::active() != nullptr) {
        return nullptr;
    }
    const ResourceKey key = resource_key_of(mesh);
    const std::lock_guard<std::mutex> lock(resource_mutex());
    auto& resources = resource_map();
    const auto it = resources.find(key);
    TT_FATAL(it != resources.end(), "matmul_reduce_scatter: mesh resources were not initialized by the entry");
    return &it->second;
}

}  // namespace ttnn::operations::matmul_reduce_scatter
