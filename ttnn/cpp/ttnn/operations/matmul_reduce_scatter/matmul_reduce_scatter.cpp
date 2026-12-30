// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter.hpp"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/indestructible.hpp>

#include "device/matmul_reduce_scatter_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

namespace {

using operations::matmul_reduce_scatter::MatmulReduceScatterInputs;
using operations::matmul_reduce_scatter::MatmulReduceScatterParams;
using tt::tt_metal::distributed::MeshDevice;

// The Python's _resolve_links result for one (mesh, axis, topology): the ring schedule and the usable links on every
// hop, or the ValueError the Python raises. Derived from the mesh and the fabric only, so computed on the first call
// and kept per mesh (keyed by id and shape: a reshape changes the groups).
struct LinkState {
    std::string error;
    bool ring = false;
    uint32_t links = 0;
};

using Groups = std::vector<std::vector<std::pair<uint32_t, uint32_t>>>;

Groups build_groups(uint32_t rows, uint32_t cols, uint32_t cluster_axis) {
    Groups groups;
    if (cluster_axis == 0) {
        for (uint32_t c = 0; c < cols; ++c) {
            auto& g = groups.emplace_back();
            for (uint32_t r = 0; r < rows; ++r) {
                g.emplace_back(r, c);
            }
        }
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            auto& g = groups.emplace_back();
            for (uint32_t c = 0; c < cols; ++c) {
                g.emplace_back(r, c);
            }
        }
    }
    return groups;
}

bool config_wraps(tt::tt_fabric::FabricConfig cfg, uint32_t cluster_axis) {
    using tt::tt_fabric::FabricConfig;
    switch (cfg) {
        case FabricConfig::FABRIC_2D_TORUS_XY:
        case FabricConfig::FABRIC_1D_RING: return true;
        case FabricConfig::FABRIC_2D_TORUS_X: return cluster_axis == 1;
        case FabricConfig::FABRIC_2D_TORUS_Y: return cluster_axis == 0;
        default: return false;
    }
}

LinkState solve_links(MeshDevice& mesh, int32_t cluster_axis, bool ring_requested) {
    LinkState st;
    if (cluster_axis != 0 && cluster_axis != 1) {
        st.error = fmt::format("matmul_reduce_scatter: cluster_axis must be 0 or 1, got {}", cluster_axis);
        return st;
    }
    const auto axis = static_cast<uint32_t>(cluster_axis);
    const uint32_t rows = mesh.shape()[0];
    const uint32_t cols = mesh.shape()[1];
    const uint32_t G = axis == 0 ? rows : cols;
    if (G < 2) {
        st.error = fmt::format("matmul_reduce_scatter: cluster_axis={} has size {}; nothing to reduce", axis, G);
        return st;
    }
    const Groups groups = build_groups(rows, cols, axis);
    auto node = [&](const std::pair<uint32_t, uint32_t>& c) {
        return mesh.get_fabric_node_id(MeshCoordinate(c.first, c.second));
    };
    // _uses_ring: Linear runs the line schedule (MRS_LINE_AS_RING is measurement-only, off); a 2-chip ring is the line
    if (ring_requested && G >= 3) {
        const auto cfg = tt::tt_fabric::GetFabricConfig(mesh);
        if (!config_wraps(cfg, axis)) {
            st.error = fmt::format(
                "matmul_reduce_scatter: topology=Ring along cluster_axis={} needs a fabric config that wraps that axis",
                axis);
            return st;
        }
        for (const auto& grp : groups) {
            if (tt::tt_fabric::get_forwarding_link_indices(mesh, node(grp.back()), node(grp.front())).empty()) {
                st.error = fmt::format(
                    "matmul_reduce_scatter: topology=Ring along cluster_axis={}: no wrap link between ({}, {}) and "
                    "({}, {})",
                    axis,
                    grp.back().first,
                    grp.back().second,
                    grp.front().first,
                    grp.front().second);
                return st;
            }
        }
        st.ring = true;
        if (cfg == tt::tt_fabric::FabricConfig::FABRIC_1D_RING) {
            // _wrap_hop_connectable: 1D connection setup has no wraparound neighbour; then the line schedule runs
            for (const auto& grp : groups) {
                for (const auto& [a, b] : {std::pair{grp.back(), grp.front()}, std::pair{grp.front(), grp.back()}}) {
                    const auto links = tt::tt_fabric::get_forwarding_link_indices(mesh, node(a), node(b));
                    tt::tt_metal::ProgramDescriptor scratch;
                    std::vector<uint32_t> args;
                    try {
                        tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                            mesh, node(a), node(b), links.at(0), scratch, CoreCoord(0, 0), args, tt::CoreType::WORKER);
                    } catch (const std::exception&) {
                        st.ring = false;
                    }
                }
            }
        }
    }
    // _discovered_links: the fewest links over every directed hop the groups use
    bool any = false;
    uint32_t found = 0;
    for (const auto& grp : groups) {
        const auto g = static_cast<int32_t>(grp.size());
        for (int32_t p = 0; p < g; ++p) {
            for (int32_t q : {p + 1, p - 1}) {
                if (st.ring) {
                    q = (q + g) % g;
                }
                if (q < 0 || q >= g || q == p) {
                    continue;
                }
                const auto n = static_cast<uint32_t>(
                    tt::tt_fabric::get_forwarding_link_indices(mesh, node(grp[p]), node(grp[q])).size());
                found = any ? std::min(found, n) : n;
                any = true;
            }
        }
    }
    st.links = found;
    return st;
}

const LinkState& link_state(MeshDevice& mesh, int32_t cluster_axis, bool ring_requested) {
    using Key = std::tuple<uint32_t, std::vector<uint32_t>, int32_t, bool>;
    static ttsl::Indestructible<std::map<Key, LinkState>> cache;
    static std::mutex mutex;
    const auto& shape = mesh.shape();
    Key key{mesh.id(), std::vector<uint32_t>(shape.cbegin(), shape.cend()), cluster_axis, ring_requested};
    const std::lock_guard<std::mutex> lock(mutex);
    auto& map = cache.get();
    auto it = map.find(key);
    if (it == map.end()) {
        it = map.emplace(std::move(key), solve_links(mesh, cluster_axis, ring_requested)).first;
    }
    return it->second;
}

const LinkState& resolved_links(MeshDevice& mesh, int32_t cluster_axis, tt::tt_fabric::Topology topology) {
    const LinkState& st = link_state(mesh, cluster_axis, topology == tt::tt_fabric::Topology::Ring);
    if (!st.error.empty()) {
        throw std::invalid_argument(st.error);
    }
    return st;
}

// _check_call's ValueErrors on the shapes and placements, in its order (the group was checked by the caller).
void check_call_shapes(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t sd,
    uint32_t G,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<int32_t> split_width,
    const std::optional<MemoryConfig>& split_memory_config) {
    const auto& a = input_tensor.logical_shape();
    const auto& w = weight.logical_shape();
    bool leading_ones = true;
    for (int32_t i = 0; i + 2 < static_cast<int32_t>(a.rank()); ++i) {
        leading_ones = leading_ones && a[i] == 1;
    }
    if (a.rank() < 2 || a.rank() > 4 || !leading_ones) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: A must be rank 2-4 with every leading dim 1, got {}", a));
    }
    if (w.rank() != 2 || w[0] != a[-1]) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {}, W {}", a, w));
    }
    for (const auto& [t, what] : {std::pair{&input_tensor, "input_tensor"}, std::pair{&weight, "weight"}}) {
        const auto& mc = t->memory_config();
        if (mc.buffer_type() != BufferType::DRAM || mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            throw std::invalid_argument(fmt::format("matmul_reduce_scatter: {} must be DRAM interleaved", what));
        }
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument(
            "matmul_reduce_scatter: the output must be DRAM or L1 interleaved (sharded placement)");
    }
    if (split_memory_config.has_value() && split_memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument(
            "matmul_reduce_scatter: the second output must be DRAM or L1 interleaved (sharded placement)");
    }
    const uint32_t extent = sd == -2 ? a[-2] : w[-1];
    if (extent % (tt::constants::TILE_HEIGHT * G) != 0) {
        throw std::invalid_argument(fmt::format(
            "matmul_reduce_scatter: the scattered dim ({}) does not split into {} tile-aligned blocks "
            "(scatter_dim={})",
            extent,
            G,
            sd));
    }
    if (split_width.has_value()) {
        const int64_t width = sd == -2 ? w[-1] : w[-1] / G;
        const int64_t sw = *split_width;
        if (sw <= 0 || sw % tt::constants::TILE_WIDTH != 0 || sw >= width) {
            throw std::invalid_argument(fmt::format(
                "matmul_reduce_scatter: split_width={} must be a positive multiple of 32 strictly inside each "
                "device's output width {}",
                sw,
                width));
        }
    }
}

}  // namespace

std::variant<Tensor, std::tuple<Tensor, Tensor>> matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    tt::tt_fabric::Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<int32_t> split_width,
    const std::optional<MemoryConfig>& split_memory_config,
    const operations::matmul_reduce_scatter::PlanOverrides& overrides,
    const std::vector<std::optional<Tensor>>& output_tensors) {
    TT_FATAL(is_device_tensor(input_tensor), "matmul_reduce_scatter: input_tensor must be a device tensor");
    MeshDevice* mesh = input_tensor.device();
    TT_FATAL(mesh->shape().dims() == 2, "matmul_reduce_scatter: the mesh must be 2D, got {}", mesh->shape());

    // validate(): the canonical scatter_dim, and the discovered links when the caller gave none
    const auto rank = static_cast<int32_t>(input_tensor.logical_shape().rank());
    const int32_t sd =
        (scatter_dim >= -rank && scatter_dim < rank && scatter_dim >= 0) ? scatter_dim - rank : scatter_dim;
    const LinkState* resolved = num_links.has_value() ? nullptr : &resolved_links(*mesh, cluster_axis, topology);
    const int32_t links_axis = num_links.has_value() ? *num_links : static_cast<int32_t>(resolved->links);

    const tt::tt_metal::ComputeConfigDescriptor cfg =
        compute_kernel_config.has_value()
            ? *compute_kernel_config
            : tt::tt_metal::ComputeConfigDescriptor{
                  .math_fidelity = tt::tt_metal::MathFidelity::HiFi2, .fp32_dest_acc_en = true};
    MatmulReduceScatterParams attrs{
        .cluster_axis = static_cast<uint32_t>(cluster_axis),
        .scatter_dim = sd,
        .topology = topology,
        .ring = false,
        .num_links = static_cast<uint32_t>(links_axis),
        .math_fidelity = cfg.math_fidelity,
        .math_approx_mode = cfg.math_approx_mode,
        .half_ok = !cfg.dst_full_sync_en,
        .output_memory_config = memory_config.value_or(tt::tt_metal::MemoryConfig{}),  // default: DRAM interleaved
        .split_width =
            split_width.has_value() ? std::optional<uint32_t>(static_cast<uint32_t>(*split_width)) : std::nullopt,
        .split_memory_config = std::nullopt,
        .overrides = overrides,
    };
    if (split_width.has_value()) {
        attrs.split_memory_config = split_memory_config.value_or(attrs.output_memory_config);
    }
    // The support contract (UnsupportedAxisValue), before anything is allocated.
    operations::matmul_reduce_scatter::check_support(attrs, input_tensor, weight);

    // _check_call (ValueError)
    const LinkState& st = resolved != nullptr ? *resolved : resolved_links(*mesh, cluster_axis, topology);
    const uint32_t G = mesh->shape()[attrs.cluster_axis];
    check_call_shapes(input_tensor, weight, sd, G, memory_config, split_width, split_memory_config);
    const int32_t links = num_links.has_value() ? *num_links : static_cast<int32_t>(st.links);
    if (links <= 0 || static_cast<uint32_t>(links) > st.links) {
        throw std::invalid_argument(fmt::format(
            "matmul_reduce_scatter: num_links={}: every hop of the group has {} usable link(s)", links, st.links));
    }
    attrs.ring = st.ring;
    attrs.num_links = static_cast<uint32_t>(links);

    const MatmulReduceScatterInputs inputs{
        .input_tensor = input_tensor, .weight = weight, .output_tensors = output_tensors};
    // A given output is checked before the plan is solved, so a plan that cannot fit never refuses first.
    operations::matmul_reduce_scatter::check_output_tensors(attrs, inputs);

    // Per-mesh resources (owned by the mesh), created before the call allocates anything; then the DRAM landing pages,
    // when the plan needs them. Those belong to this call and are freed when it returns, like any op's intermediates.
    std::optional<tt::tt_metal::TensorSpec> landing_spec;
    if (const auto strip = operations::matmul_reduce_scatter::strip_path_plan(attrs, inputs)) {
        operations::matmul_reduce_scatter::strip_mesh_resources(*mesh, *strip);
        landing_spec = operations::matmul_reduce_scatter::landing_spec_of(*strip);
    } else {
        const auto plan = operations::matmul_reduce_scatter::plan_of(attrs, inputs);
        operations::matmul_reduce_scatter::piece_mesh_resources(*mesh, *plan);
        landing_spec = operations::matmul_reduce_scatter::landing_spec_of(*plan);
    }
    std::optional<Tensor> landing;
    if (landing_spec.has_value()) {
        landing = create_device_tensor(*landing_spec, mesh);  // per-call-ok: DRAM landing, too large for L1
    }

    auto outputs = ttnn::prim::matmul_reduce_scatter(input_tensor, weight, output_tensors, landing, attrs);
    if (!attrs.split_width.has_value()) {
        return std::move(outputs.at(0));
    }
    return std::make_tuple(std::move(outputs.at(0)), std::move(outputs.at(1)));
}

}  // namespace ttnn
