// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/indestructible.hpp>

#include "device/matmul_reduce_scatter_device_operation.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

namespace ttnn {

namespace operations::matmul_reduce_scatter {

namespace {

uint32_t fidelity_cycles(tt::tt_metal::MathFidelity fidelity) {
    switch (fidelity) {
        case tt::tt_metal::MathFidelity::LoFi: return 16;
        case tt::tt_metal::MathFidelity::HiFi2: return 32;
        case tt::tt_metal::MathFidelity::HiFi3: return 48;
        case tt::tt_metal::MathFidelity::HiFi4: return 64;
        default: return 32;
    }
}

size_t count_usable_links(tt::tt_metal::distributed::MeshDevice* mesh, int32_t cluster_axis, bool ring) {
    const auto& shape = mesh->shape();
    const uint32_t rows = shape[0];
    const uint32_t cols = shape[1];
    auto node = [&](uint32_t r, uint32_t c) { return mesh->get_fabric_node_id(ttnn::MeshCoordinate(r, c)); };
    size_t avail = std::numeric_limits<size_t>::max();
    const uint32_t n_groups = cluster_axis == 1 ? rows : cols;
    const uint32_t G = cluster_axis == 1 ? cols : rows;
    for (uint32_t g = 0; g < n_groups; ++g) {
        auto at = [&](uint32_t p) { return cluster_axis == 1 ? node(g, p) : node(p, g); };
        for (uint32_t s = 0; s < G; ++s) {
            const std::array<uint32_t, 2> nbrs{(s + 1) % G, (s + G - 1) % G};
            for (uint32_t t : nbrs) {
                if (!ring && std::abs(static_cast<int32_t>(t) - static_cast<int32_t>(s)) != 1) {
                    continue;
                }
                avail = std::min(avail, tt::tt_fabric::get_forwarding_link_indices(*mesh, at(s), at(t)).size());
            }
        }
    }
    return avail == std::numeric_limits<size_t>::max() ? 0 : avail;
}

struct MeshStaticInfo {
    int mesh_id = -1;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t gx = 0;
    uint32_t gy = 0;
    uint32_t payload_bytes = 0;
    tt::tt_fabric::FabricConfig fabric_config = tt::tt_fabric::FabricConfig::DISABLED;
    std::array<std::array<std::optional<size_t>, 2>, 2> links;  // [axis][ring]
};

// Cached per (mesh_id, mesh_rows, mesh_cols) with a thread_local 1-slot fast path: fabric config, payload size,
// worker grid, and usable link counts are fixed while a mesh is open.
const MeshStaticInfo& mesh_static_info(
    tt::tt_metal::distributed::MeshDevice* mesh, int32_t cluster_axis, bool ring, bool need_links) {
    const auto& shape = mesh->shape();
    const int id = mesh->id();
    const uint32_t rows = shape[0];
    const uint32_t cols = shape[1];
    const size_t ax = static_cast<size_t>(cluster_axis);
    const size_t rg = ring ? 1u : 0u;

    thread_local const MeshStaticInfo* tl_info = nullptr;
    if (tl_info != nullptr && tl_info->mesh_id == id && tl_info->rows == rows && tl_info->cols == cols &&
        (!need_links || tl_info->links[ax][rg].has_value())) {
        return *tl_info;
    }

    using Key = std::tuple<int, uint32_t, uint32_t>;
    static ttsl::Indestructible<std::map<Key, MeshStaticInfo>> cache;
    static std::mutex cache_mutex;
    const std::lock_guard<std::mutex> lock(cache_mutex);
    auto& entry = cache.get()[Key{id, rows, cols}];
    if (entry.mesh_id != id) {
        const CoreCoord grid = mesh->compute_with_storage_grid_size();
        entry.mesh_id = id;
        entry.rows = rows;
        entry.cols = cols;
        entry.gx = static_cast<uint32_t>(grid.x);
        entry.gy = static_cast<uint32_t>(grid.y);
        entry.payload_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
        entry.fabric_config = tt::tt_fabric::GetFabricConfig(*mesh);
    }
    if (need_links && !entry.links[ax][rg].has_value()) {
        entry.links[ax][rg] = count_usable_links(mesh, cluster_axis, ring);
    }
    tl_info = &entry;
    return entry;
}

uint64_t l1_output_bytes_per_bank(
    tt::tt_metal::distributed::MeshDevice* mesh,
    const tt::tt_metal::MemoryConfig& out_mem,
    uint32_t Mt,
    uint32_t Nt,
    uint32_t G) {
    if (out_mem.buffer_type() != tt::tt_metal::BufferType::L1) {
        return 0;
    }
    const auto& allocator = *mesh->allocator();
    const uint64_t banks = allocator.get_num_banks(tt::tt_metal::BufferType::L1);
    const uint64_t tiles = static_cast<uint64_t>(Mt) * Nt / G;
    const uint64_t bytes = tt::div_up(tiles, banks) * tt::tile_size(tt::DataFormat::Float16_b);
    return tt::round_up(bytes, uint64_t{allocator.get_alignment(tt::tt_metal::BufferType::DRAM)});
}

}  // namespace

}  // namespace operations::matmul_reduce_scatter

Tensor matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    ttnn::ccl::Topology topology,
    const std::optional<int32_t>& num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    using namespace ttnn::operations::matmul_reduce_scatter;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;

    // 1. Caller errors (ValueError) first, then link resolution, then support gate (UnsupportedAxisValue).
    auto* mesh = input_tensor.device();
    TT_FATAL(mesh != nullptr, "matmul_reduce_scatter: input_tensor must be on a mesh device");
    std::optional<tt::tt_fabric::FabricConfig> cached_cfg;
    const auto& mesh_shape = mesh->shape();
    if (mesh_shape.dims() == 2 && (cluster_axis == 0 || cluster_axis == 1)) {
        const uint32_t G_pre = mesh_shape[cluster_axis];
        if (G_pre >= 2) {
            cached_cfg =
                mesh_static_info(mesh, cluster_axis, topology == ttnn::ccl::Topology::Ring && G_pre >= 3, false)
                    .fabric_config;
        }
    }
    const CallerCheckResult caller =
        check_caller_inputs(input_tensor, weight, cluster_axis, scatter_dim, topology, memory_config, cached_cfg);
    const uint32_t G = caller.group_size;
    const int32_t sd = caller.scatter_dim;
    const bool ring = topology == ttnn::ccl::Topology::Ring && G >= 3;

    const MeshStaticInfo& info = mesh_static_info(mesh, cluster_axis, ring, true);
    const size_t usable = *info.links[static_cast<size_t>(cluster_axis)][ring ? 1u : 0u];
    uint32_t links = 0;
    if (!num_links.has_value()) {
        if (usable < 1) {
            throw std::invalid_argument("matmul_reduce_scatter: no usable fabric link on some hop of the group");
        }
        links = static_cast<uint32_t>(usable);
    } else {
        if (*num_links <= 0 || static_cast<size_t>(*num_links) > usable) {
            throw std::invalid_argument(fmt::format(
                "matmul_reduce_scatter: num_links={} must be in [1, {}] (usable links on every hop)",
                *num_links,
                usable));
        }
        links = static_cast<uint32_t>(*num_links);
    }

    check_support_contract(input_tensor, weight, cluster_axis, sd, topology, links);

    const tt::tt_metal::MemoryConfig out_mem = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG;
    const tt::tt_metal::MathFidelity fidelity =
        compute_kernel_config.has_value() ? compute_kernel_config->math_fidelity : tt::tt_metal::MathFidelity::HiFi2;
    const bool math_approx_mode = compute_kernel_config.has_value() && compute_kernel_config->math_approx_mode;
    const bool dst_full_sync_en = compute_kernel_config.has_value() && compute_kernel_config->dst_full_sync_en;

    const auto& a_shape = input_tensor.logical_shape();
    const auto& w_shape = weight.logical_shape();
    const uint32_t Mt = a_shape[-2] / TILE_HEIGHT;
    const uint32_t Kt = a_shape[-1] / TILE_WIDTH;
    const uint32_t Nt = w_shape[-1] / TILE_WIDTH;
    const uint32_t gx = info.gx;
    const uint32_t gy = info.gy;
    if (2 * links > gy) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: {} port cores do not fit the strip of {} cells", 2 * links, gy));
    }

    // Initialize persistent per-mesh semaphores + mailbox before measuring live L1.
    ensure_mesh_resources(mesh);

    constexpr uint64_t kLiveL1Granule = 16 * 1024;
    const uint64_t avail_l1 = ttnn::operations::core::available_program_l1_capacity(mesh);
    const uint64_t l1_out = output_tensor.has_value() ? 0 : l1_output_bytes_per_bank(mesh, out_mem, Mt, Nt, G);
    const uint64_t reserve = detail::kL1Headroom + l1_out;
    const uint64_t budget = avail_l1 > reserve ? ((avail_l1 - reserve) / kLiveL1Granule) * kLiveL1Granule : 0;

    detail::PlanInputs plan_inputs{
        .G = G,
        .Mt = Mt,
        .Kt = Kt,
        .Nt = Nt,
        .scatter_rows = sd == -2,
        .ring = ring,
        .fidelity_cycles = fidelity_cycles(fidelity),
        .gx = gx,
        .gy = gy,
        .a_tile_bytes = tt::tt_metal::tile_size(input_tensor.dtype()),
        .w_tile_bytes = tt::tt_metal::tile_size(weight.dtype()),
        .full_sync = dst_full_sync_en,
        .budget = budget,
    };
    plan_inputs = detail::canonicalize_plan_inputs(plan_inputs);

    const MatmulReduceScatterParams params{
        .cluster_axis = static_cast<uint32_t>(cluster_axis),
        .scatter_dim = sd,
        .topology = topology,
        .num_links = links,
        .ring = ring,
        .payload_bytes = info.payload_bytes,
        .math_fidelity = fidelity,
        .math_approx_mode = math_approx_mode,
        .dst_full_sync_en = dst_full_sync_en,
        .output_memory_config = out_mem,
        .plan_inputs = plan_inputs,
    };

    return ttnn::prim::matmul_reduce_scatter(input_tensor, weight, output_tensor, params);
}

}  // namespace ttnn
