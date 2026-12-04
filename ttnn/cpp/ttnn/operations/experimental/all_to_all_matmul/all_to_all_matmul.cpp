// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_matmul.hpp"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/indestructible.hpp>

#include "device/all_to_all_matmul_device_operation.hpp"
#include "device/converse_planner.hpp"
#include "device/converse_program_factory.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental {

namespace {

using tt::tt_metal::distributed::MeshCoordinate;
using tt::tt_metal::distributed::MeshDevice;
using ttnn::operations::experimental::all_to_all_matmul::AllToAllMatmulParams;

std::string coord_str(const MeshCoordinate& c) { return fmt::format("({}, {})", c[0], c[1]); }

// The live-cluster link check: every hop of every group (both directions) has num_links usable links, a Ring has its
// wrap, and a Linear group is not wrapped by the fabric. It reads only the mesh and the fabric, so it runs on the
// mesh's first call per (mesh id, shape, cluster_axis, topology, num_links) and later calls read the verdict (empty:
// ok), with the fabric's max payload read on that same first call.
struct LinkCheck {
    std::string verdict;
    uint32_t payload_bytes = 0;
};
using LinkCheckKey = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, tt::tt_fabric::Topology, int32_t>;

std::string check_links(MeshDevice* mesh, uint32_t cluster_axis, tt::tt_fabric::Topology topology, int32_t num_links) {
    const uint32_t rows = mesh->shape()[0];
    const uint32_t cols = mesh->shape()[1];
    std::vector<std::vector<MeshCoordinate>> groups;
    if (cluster_axis == 1) {
        for (uint32_t r = 0; r < rows; ++r) {
            auto& grp = groups.emplace_back();
            for (uint32_t c = 0; c < cols; ++c) {
                grp.emplace_back(r, c);
            }
        }
    } else {
        for (uint32_t c = 0; c < cols; ++c) {
            auto& grp = groups.emplace_back();
            for (uint32_t r = 0; r < rows; ++r) {
                grp.emplace_back(r, c);
            }
        }
    }
    const bool ring = topology == tt::tt_fabric::Topology::Ring;
    for (const auto& grp : groups) {
        const size_t G = grp.size();
        std::vector<std::pair<MeshCoordinate, MeshCoordinate>> hops;
        for (size_t i = 0; i + 1 < G; ++i) {
            hops.emplace_back(grp[i], grp[i + 1]);
        }
        if (ring && G > 2) {
            hops.emplace_back(grp.back(), grp.front());
        }
        // Linear: every route must stay on the line, i.e. the fabric must not take the wrap link from either end.
        if (!ring && G > 2) {
            for (const auto& [s, d, inner] :
                 {std::tuple{grp.front(), grp.back(), grp[1]}, std::tuple{grp.back(), grp.front(), grp[G - 2]}}) {
                const auto src = mesh->get_fabric_node_id(s);
                if (tt::tt_fabric::get_eth_forwarding_direction(*mesh, src, mesh->get_fabric_node_id(d)) !=
                    tt::tt_fabric::get_eth_forwarding_direction(*mesh, src, mesh->get_fabric_node_id(inner))) {
                    return fmt::format(
                        "all_to_all_matmul: Linear along cluster_axis={}: the fabric routes {} -> {} over the wrap "
                        "link; Linear needs a fabric that does not wrap cluster_axis (use Ring)",
                        cluster_axis,
                        coord_str(s),
                        coord_str(d));
                }
            }
        }
        for (const auto& [a, b] : hops) {
            for (const auto& [s, d] : {std::pair{a, b}, std::pair{b, a}}) {
                const auto links = tt::tt_fabric::get_forwarding_link_indices(
                    *mesh, mesh->get_fabric_node_id(s), mesh->get_fabric_node_id(d));
                const bool wrap = (s == grp.back() && d == grp.front()) || (s == grp.front() && d == grp.back());
                // A wrap hop the fabric routes through the other neighbour (a line fabric) is not a wrap link.
                const MeshCoordinate& inner = s == grp.back() ? grp[G - 2] : grp[1];
                const bool wrap_routed_inward =
                    ring && wrap && G > 2 &&
                    tt::tt_fabric::get_eth_forwarding_direction(
                        *mesh, mesh->get_fabric_node_id(s), mesh->get_fabric_node_id(d)) ==
                        tt::tt_fabric::get_eth_forwarding_direction(
                            *mesh, mesh->get_fabric_node_id(s), mesh->get_fabric_node_id(inner));
                if ((links.empty() || wrap_routed_inward) && ring && wrap) {
                    return fmt::format(
                        "all_to_all_matmul: Ring along cluster_axis={} has no wrap link {} -> {}",
                        cluster_axis,
                        coord_str(s),
                        coord_str(d));
                }
                if (std::cmp_less(links.size(), num_links)) {
                    return fmt::format(
                        "all_to_all_matmul: hop {} -> {} has {} usable link(s), {} requested",
                        coord_str(s),
                        coord_str(d),
                        links.size(),
                        num_links);
                }
            }
        }
    }
    return {};
}

const LinkCheck& link_check(
    MeshDevice* mesh, uint32_t cluster_axis, tt::tt_fabric::Topology topology, int32_t num_links) {
    static ttsl::Indestructible<std::map<LinkCheckKey, LinkCheck>> cache;
    static std::mutex mutex;
    const LinkCheckKey key{mesh->id(), mesh->shape()[0], mesh->shape()[1], cluster_axis, topology, num_links};
    const std::lock_guard lock(mutex);
    auto it = cache.get().find(key);
    if (it == cache.get().end()) {
        it = cache.get()
                 .emplace(
                     key,
                     LinkCheck{
                         .verdict = check_links(mesh, cluster_axis, topology, num_links),
                         .payload_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes())})
                 .first;
    }
    return it->second;
}

// Caller errors: argument errors throw std::invalid_argument (ValueError in Python); a fabric payload too small for
// one tile is a TT_THROW (RuntimeError).
// qk_rope_head_dim != 0: q-stem mode (input (1, 1, S, Hl * (K + R))).
void check_caller_errors(
    const Tensor& input,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    int32_t qk_rope_head_dim = 0,
    const std::optional<MemoryConfig>& rope_memory_config = std::nullopt,
    int32_t row_blocks = 1) {
    const auto& x = input.logical_shape();
    const auto& w = weight.logical_shape();
    const bool qstem = qk_rope_head_dim != 0;
    if (x.rank() != 4) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: input must be rank 4 ({}), got {}", qstem ? "1, 1, S, Hl*(K+R)" : "B, Hl, S, K", x));
    }
    if (w.rank() != 4) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: weight must be rank 4 (1, H, K, N), got {}", w));
    }
    if (cluster_axis != 0 && cluster_axis != 1) {
        throw std::invalid_argument(
            fmt::format("all_to_all_matmul: cluster_axis must be 0 or 1, got {}", cluster_axis));
    }
    MeshDevice* mesh = input.device();
    const uint32_t G = mesh->shape()[cluster_axis];
    if (G < 2) {
        throw std::invalid_argument(
            fmt::format("all_to_all_matmul: cluster_axis={} has extent {}; nothing to exchange", cluster_axis, G));
    }
    const uint32_t H = w[1];
    const uint32_t Kw = w[2];
    const uint32_t N = w[3];
    if (w[0] != 1) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: weight leading dim must be 1, got {}", w));
    }
    if (qstem) {
        // the q-stem input's own shape here; its nope view (1, Hl, S, K) goes through the checks below as usual
        if (qk_rope_head_dim < 0 || qk_rope_head_dim % tt::constants::TILE_WIDTH != 0) {
            throw std::invalid_argument(fmt::format(
                "all_to_all_matmul: qk_rope_head_dim must be a positive multiple of 32, got {}", qk_rope_head_dim));
        }
        if (H % G != 0) {
            throw std::invalid_argument(
                fmt::format("all_to_all_matmul: weight has {} heads, not a multiple of G={}", H, G));
        }
        const uint64_t width = static_cast<uint64_t>(H / G) * (Kw + static_cast<uint32_t>(qk_rope_head_dim));
        if (x[0] != 1 || x[1] != 1 || x[3] != width) {
            throw std::invalid_argument(fmt::format(
                "all_to_all_matmul: q-stem input must be (1, 1, S, Hl*(K+R)) = (1, 1, S, {}*({}+{})), got {}",
                H / G,
                Kw,
                qk_rope_head_dim,
                x));
        }
        if (x[2] % (G * tt::constants::TILE_HEIGHT) != 0) {
            throw std::invalid_argument(
                fmt::format("all_to_all_matmul: q-stem mode needs S/G to be a multiple of 32 (S={}, G={})", x[2], G));
        }
        if (rope_memory_config.has_value() && rope_memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            throw std::invalid_argument("all_to_all_matmul: rope_memory_config must be interleaved");
        }
    } else if (rope_memory_config.has_value()) {
        throw std::invalid_argument("all_to_all_matmul: rope_memory_config needs qk_rope_head_dim");
    }
    const uint32_t Hl = qstem ? H / G : x[1];
    const uint32_t S = x[2];
    const uint32_t K = qstem ? Kw : x[3];
    if (H != G * Hl) {
        throw std::invalid_argument(
            fmt::format("all_to_all_matmul: weight has {} heads, expected G*Hl = {}*{} = {}", H, G, Hl, G * Hl));
    }
    if (Kw != K) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: weight K {} != input K {}", Kw, K));
    }
    if (S % G != 0) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: S={} not divisible by G={}", S, G));
    }
    if (row_blocks < 1) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: row_blocks must be >= 1, got {}", row_blocks));
    }
    if (row_blocks > 1 && !qstem) {
        throw std::invalid_argument("all_to_all_matmul: row_blocks > 1 needs q-stem mode (qk_rope_head_dim)");
    }
    if (row_blocks > 1 && (S / G) % (static_cast<uint32_t>(row_blocks) * tt::constants::TILE_HEIGHT) != 0) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: row_blocks={} needs S/G={} to split into blocks of a multiple of 32 rows",
            row_blocks,
            S / G));
    }
    if (K % tt::constants::TILE_WIDTH != 0 || N % tt::constants::TILE_WIDTH != 0) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: K ({}) and N ({}) must be multiples of 32", K, N));
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("all_to_all_matmul: memory_config must be interleaved");
    }
    if (num_links < 1) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: num_links must be >= 1, got {}", num_links));
    }
    if (weight.layout() != Layout::TILE || weight.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("all_to_all_matmul: weight must be TILE, interleaved");
    }
}

// After the support check (a refused topology or ring size is reported as such, not as missing links): every hop of
// every ring group has num_links usable links (and the Ring its wrap link), and one tile fits a fabric packet.
void check_fabric(const Tensor& input, int32_t cluster_axis, tt::tt_fabric::Topology topology, int32_t num_links) {
    const LinkCheck& links = link_check(input.device(), static_cast<uint32_t>(cluster_axis), topology, num_links);
    if (!links.verdict.empty()) {
        throw std::invalid_argument(links.verdict);
    }
    const auto tile_bytes = static_cast<uint32_t>(input.buffer()->page_size());
    if (links.payload_bytes < tile_bytes) {
        TT_THROW("all_to_all_matmul: fabric max payload {} B is smaller than one tile", links.payload_bytes);
    }
}

// Validates the call and resolves its attributes, filling in the defaults.
AllToAllMatmulParams resolve_params(
    const Tensor& input,
    const Tensor& weight,
    int32_t cluster_axis,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    int32_t qk_rope_head_dim = 0,
    const std::optional<MemoryConfig>& rope_memory_config = std::nullopt,
    int32_t row_blocks = 1) {
    TT_FATAL(is_device_tensor(input), "all_to_all_matmul: input_tensor must be a device tensor");
    check_caller_errors(
        input, weight, cluster_axis, num_links, memory_config, qk_rope_head_dim, rope_memory_config, row_blocks);
    AllToAllMatmulParams params{
        .cluster_axis = static_cast<uint32_t>(cluster_axis),
        .topology = topology,
        .num_links = static_cast<uint32_t>(num_links),
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
        .row_blocks = static_cast<uint32_t>(row_blocks),
    };
    if (qk_rope_head_dim > 0) {
        params.qk_rope_head_dim = static_cast<uint32_t>(qk_rope_head_dim);
        params.rope_memory_config = rope_memory_config.has_value() ? *rope_memory_config : ttnn::DRAM_MEMORY_CONFIG;
    }
    if (compute_kernel_config.has_value()) {
        params.math_fidelity = compute_kernel_config->math_fidelity;
        params.fp32_dest_acc_en = compute_kernel_config->fp32_dest_acc_en;
        params.math_approx_mode = compute_kernel_config->math_approx_mode;
    }
    ttnn::operations::experimental::all_to_all_matmul::check_support(params, input, weight);
    check_fabric(input, cluster_axis, topology, num_links);
    return params;
}

namespace a2a = ttnn::operations::experimental::all_to_all_matmul;
using tt::tt_metal::GlobalSemaphore;

GlobalSemaphore make_semaphore(MeshDevice* mesh, const CoreRangeSet& cores) {
    return ttnn::global_semaphore::create_global_semaphore(mesh, cores, 0);
}

uint32_t address_of(const GlobalSemaphore& sem) {
    return static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(sem));
}

// Creating semaphores writes to the device and synchronizes the mesh, which a trace capture cannot record.
void check_not_capturing(MeshDevice* mesh) {
    for (uint8_t cq = 0; cq < mesh->num_hw_cqs(); ++cq) {
        if (mesh->mesh_command_queue(cq).trace_id().has_value()) {
            TT_THROW(
                "all_to_all_matmul_resources: a trace is being captured on this mesh; making the resources writes to "
                "the "
                "device and synchronizes it, which a capture cannot record: make them before begin_trace_capture");
        }
    }
}

// The caller's resources match this call: its direction, enough semaphores of each kind, made on this mesh on the cores
// the plan uses. `kind` names the semaphores on `cores` (the plan's), [first, first + count) of resources.semaphores.
void check_semaphores_on(
    const ttnn::experimental::AllToAllMatmulResources& resources,
    MeshDevice* mesh,
    size_t first,
    size_t count,
    const CoreRangeSet& cores,
    std::string_view kind) {
    for (size_t i = first; i < first + count; ++i) {
        const GlobalSemaphore& sem = resources.semaphores[i];
        if (sem.device() != static_cast<tt::tt_metal::IDevice*>(mesh)) {
            throw std::invalid_argument("all_to_all_matmul: resources were made on another mesh device");
        }
        if (std::get<0>(sem.attribute_values()) != cores) {
            throw std::invalid_argument(fmt::format(
                "all_to_all_matmul: the resources' {} semaphores are on other cores than this call uses; make the "
                "resources with this call's arguments",
                kind));
        }
    }
}

void check_direction(const ttnn::experimental::AllToAllMatmulResources& resources, uint32_t in_dim, uint32_t out_dim) {
    if (resources.in_dim != in_dim || resources.out_dim != out_dim) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: resources were made for in_dim={}, out_dim={}; this call is in_dim={}, out_dim={}",
            resources.in_dim,
            resources.out_dim,
            in_dim,
            out_dim));
    }
}

// Checks the caller's resources against the plan and launches with their addresses: [prefix] or [prefix, rope_seq].
std::vector<Tensor> launch(
    const Tensor& input_tensor,
    const Tensor& weight,
    AllToAllMatmulParams params,
    const ttnn::experimental::AllToAllMatmulResources& resources) {
    MeshDevice* mesh = input_tensor.device();
    const a2a::MeshTopology& mesh_topo = a2a::mesh_topology(
        mesh, params.cluster_axis, params.num_links, params.topology == tt::tt_fabric::Topology::Ring);
    const a2a::Plan& plan = a2a::solve_plan(mesh_topo, a2a::plan_inputs_of(params, mesh_topo, input_tensor, weight));
    const a2a::ForwardSemaphoreCounts need = a2a::forward_semaphore_counts(plan);
    check_direction(resources, 1, 2);
    if (resources.num_arrival < need.arrival || resources.num_ready < need.ready || resources.num_rope < need.rope ||
        resources.semaphores.size() !=
            static_cast<size_t>(resources.num_arrival) + resources.num_ready + resources.num_rope) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: resources hold {} arrival, {} ready and {} rope semaphores; this call needs {}, {} and "
            "{}: make the resources with this call's arguments",
            resources.num_arrival,
            resources.num_ready,
            resources.num_rope,
            need.arrival,
            need.ready,
            need.rope));
    }
    if (!resources.scratch.has_value()) {
        throw std::invalid_argument("all_to_all_matmul: resources hold no landing scratch");
    }
    // The landing scratch must hold this call's landed slots on every compute core (the ports write slot s at
    // base + s * slot_bytes): resources made for a larger call fit, a smaller scratch would be written past its end.
    {
        const Tensor& scratch = *resources.scratch;
        const auto& spec = scratch.memory_config().shard_spec();
        const uint64_t have_bytes =
            spec.has_value()
                ? static_cast<uint64_t>(spec->shape[0] / tt::constants::TILE_HEIGHT) * scratch.buffer()->page_size()
                : 0;
        const uint64_t need_bytes =
            static_cast<uint64_t>(plan.cap_tiles) * static_cast<uint64_t>(input_tensor.buffer()->page_size());
        if (!spec.has_value() || spec->grid != mesh_topo.compute_cores || scratch.dtype() != input_tensor.dtype() ||
            have_bytes < need_bytes) {
            throw std::invalid_argument(fmt::format(
                "all_to_all_matmul: the resources' landing scratch holds {} B per compute core; this call needs {} B: "
                "make the resources with this call's arguments (or with a larger one's)",
                have_bytes,
                need_bytes));
        }
    }
    const CoreRangeSet ports = a2a::port_cores(mesh_topo);
    check_semaphores_on(resources, mesh, 0, need.arrival, mesh_topo.compute_cores, "arrival");
    check_semaphores_on(resources, mesh, resources.num_arrival, need.ready, ports, "ready");
    const size_t rope_index = static_cast<size_t>(resources.num_arrival) + resources.num_ready;
    check_semaphores_on(resources, mesh, rope_index, need.rope, ports, "rope");

    params.semaphore_addresses.clear();
    for (uint32_t i = 0; i < need.arrival; ++i) {
        params.semaphore_addresses.push_back(address_of(resources.semaphores[i]));
    }
    for (uint32_t i = 0; i < need.ready; ++i) {
        params.semaphore_addresses.push_back(address_of(resources.semaphores[resources.num_arrival + i]));
    }
    for (uint32_t i = 0; i < need.rope; ++i) {
        params.semaphore_addresses.push_back(address_of(resources.semaphores[rope_index + i]));
    }
    return ttnn::prim::all_to_all_matmul(input_tensor, weight, resources.scratch, params);
}

// The forward direction's resources: the landing scratch and the semaphores the plan needs, zeroed on every chip.
ttnn::experimental::AllToAllMatmulResources make_forward_resources(
    const Tensor& input_tensor, const Tensor& weight, const AllToAllMatmulParams& params) {
    MeshDevice* mesh = input_tensor.device();
    check_not_capturing(mesh);
    const a2a::MeshTopology& mesh_topo = a2a::mesh_topology(
        mesh, params.cluster_axis, params.num_links, params.topology == tt::tt_fabric::Topology::Ring);
    const a2a::Plan& plan = a2a::solve_plan(mesh_topo, a2a::plan_inputs_of(params, mesh_topo, input_tensor, weight));
    a2a::ForwardSemaphoreCounts need = a2a::forward_semaphore_counts(plan);
    // q-stem: the rope counter and the row blocks' "slots freed" counter whatever row_blocks these resources were made
    // with, so they also serve the same chunk in other row blocks (whose landing slots are smaller)
    need.rope = plan.Rt > 0 ? 2u : 0u;
    const CoreRangeSet ports = a2a::port_cores(mesh_topo);
    ttnn::experimental::AllToAllMatmulResources resources{
        .in_dim = 1, .out_dim = 2, .num_arrival = need.arrival, .num_ready = need.ready, .num_rope = need.rope};
    resources.semaphores.reserve(static_cast<size_t>(need.arrival) + need.ready + need.rope);
    for (uint32_t i = 0; i < need.arrival; ++i) {
        resources.semaphores.push_back(make_semaphore(mesh, mesh_topo.compute_cores));
    }
    for (uint32_t i = 0; i < need.ready + need.rope; ++i) {
        resources.semaphores.push_back(make_semaphore(mesh, ports));
    }
    // every chip's counters are zero before any chip's first increment can arrive
    tt::tt_metal::distributed::Synchronize(*mesh, std::nullopt);
    resources.scratch = create_device_tensor(a2a::scratch_spec(mesh_topo, plan, input_tensor.dtype()), mesh);
    return resources;
}

// The converse direction's L1 per program core: its circular buffers, its share of an L1-interleaved output and of an
// L1 input must fit beside each other (they otherwise clash at program creation).
void check_converse_l1(
    const a2a::ConverseMeshPlan& plan,
    MeshDevice* mesh,
    const Tensor& input,
    const MemoryConfig& output_memory_config) {
    const a2a::converse::Geometry& g = plan.geom;
    const uint64_t cb_bytes = a2a::converse_cb_bytes_per_core(plan);
    const uint64_t out_tiles = static_cast<uint64_t>(g.hpc) * g.Mt * g.n * g.Nt;  // (1, H/G, T*G, V) per device
    const uint64_t banks = mesh->allocator()->get_num_banks(BufferType::L1);
    // A DRAM output takes no L1; the circular buffers (cb::OUT holds this core's output blocks) still do.
    const uint64_t out_bytes =
        output_memory_config.buffer_type() == BufferType::L1 ? tt::div_up(out_tiles, banks) * g.out_tile_bytes : 0;
    // An input in L1 is live during the call too: its share of each L1 bank.
    const uint64_t in_bytes = input.memory_config().buffer_type() == BufferType::L1
                                  ? static_cast<uint64_t>(input.buffer()->aligned_size_per_bank())
                                  : 0;
    const uint64_t available =
        mesh->l1_size_per_core() - mesh->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    if (cb_bytes + out_bytes + in_bytes > available) {
        throw a2a::UnsupportedConfiguration(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): T={} needs {} B of L1 per core ({} B of circular buffers, {} B "
            "of "
            "the output and {} B of the input per L1 bank), {} B available; use fewer tokens per device, more "
            "row_blocks (or a DRAM output)",
            g.T,
            cb_bytes + out_bytes + in_bytes,
            cb_bytes,
            out_bytes,
            in_bytes,
            available));
    }
}

// The converse direction's caller errors, support contract, fabric links and L1 fit; returns its attributes and plan.
std::pair<AllToAllMatmulParams, a2a::ConverseMeshPlan> resolve_converse(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    int32_t row_blocks) {
    TT_FATAL(is_device_tensor(input_tensor), "all_to_all_matmul: input_tensor must be a device tensor");
    if (topology != tt::tt_fabric::Topology::Ring && topology != tt::tt_fabric::Topology::Linear) {
        throw a2a::UnsupportedConfiguration(fmt::format(
            "all_to_all_matmul: topology={} not supported; supported: [Ring, Linear] (in_dim=2, out_dim=1)",
            a2a::topology_name(topology)));
    }
    if (memory_config.has_value() &&
        ((memory_config->buffer_type() != BufferType::L1 && memory_config->buffer_type() != BufferType::DRAM) ||
         memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED)) {
        throw a2a::UnsupportedConfiguration(fmt::format(
            "all_to_all_matmul: memory_config=({}, {}) not supported; supported: [L1 interleaved, DRAM interleaved] "
            "(in_dim=2, out_dim=1)",
            memory_config->buffer_type(),
            memory_config->memory_layout()));
    }
    AllToAllMatmulParams params{
        .output_memory_config = memory_config.value_or(ttnn::L1_MEMORY_CONFIG),
        // HiFi2, 16-bit DEST, exact math: the only DEST mode this direction supports
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
        .fp32_dest_acc_en = false,
        .math_approx_mode = false,
        .in_dim = 2,
        .out_dim = 1,
    };
    if (compute_kernel_config.has_value()) {
        params.math_fidelity = compute_kernel_config->math_fidelity;
        params.fp32_dest_acc_en = compute_kernel_config->fp32_dest_acc_en;
        params.math_approx_mode = compute_kernel_config->math_approx_mode;
    }
    a2a::check_converse_support(input_tensor, weight, cluster_axis, num_links, params.fp32_dest_acc_en);
    {
        const uint32_t Mt = tt::div_up(input_tensor.logical_shape()[2], tt::constants::TILE_HEIGHT);
        if (row_blocks < 1 || Mt % static_cast<uint32_t>(row_blocks) != 0) {
            throw std::invalid_argument(fmt::format(
                "all_to_all_matmul (in_dim=2, out_dim=1): row_blocks={} must be >= 1 and split the {} token tile rows "
                "per device evenly",
                row_blocks,
                Mt));
        }
        params.row_blocks = static_cast<uint32_t>(row_blocks);
    }
    check_fabric(input_tensor, cluster_axis, topology, num_links);
    params.cluster_axis = static_cast<uint32_t>(cluster_axis);
    params.topology = topology;
    params.num_links = static_cast<uint32_t>(num_links);
    MeshDevice* mesh = input_tensor.device();
    a2a::ConverseMeshPlan plan = a2a::plan_converse(
        *mesh,
        params.cluster_axis,
        params.num_links,
        input_tensor,
        weight,
        topology == tt::tt_fabric::Topology::Linear,
        params.row_blocks);
    check_converse_l1(plan, mesh, input_tensor, params.output_memory_config);
    return {params, std::move(plan)};
}

Tensor all_to_all_matmul_converse(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    const ttnn::experimental::AllToAllMatmulResources& resources,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    int32_t row_blocks) {
    auto [params, plan] = resolve_converse(
        input_tensor, weight, cluster_axis, topology, num_links, memory_config, compute_kernel_config, row_blocks);
    MeshDevice* mesh = input_tensor.device();
    const uint32_t heads_per_core = plan.core_plan.heads_per_core;
    check_direction(resources, 2, 1);
    if (resources.scratch.has_value()) {
        throw std::invalid_argument("all_to_all_matmul (in_dim=2, out_dim=1): resources hold a scratch tensor");
    }
    if (resources.num_counters < heads_per_core || resources.semaphores.size() != 2u + resources.num_counters) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul (in_dim=2, out_dim=1): resources hold {} block counters; this call needs {}: make the "
            "resources with this call's arguments",
            resources.num_counters,
            heads_per_core));
    }
    check_semaphores_on(resources, mesh, 0, 2u + heads_per_core, a2a::converse_semaphore_cores(mesh), "handshake");
    params.semaphore_addresses.clear();
    for (uint32_t i = 0; i < 2u + heads_per_core; ++i) {
        params.semaphore_addresses.push_back(address_of(resources.semaphores[i]));
    }
    return ttnn::prim::all_to_all_matmul(input_tensor, weight, std::nullopt, params).at(0);
}

}  // namespace

Tensor all_to_all_matmul(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    const AllToAllMatmulResources& resources,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    int32_t in_dim,
    int32_t out_dim,
    int32_t row_blocks) {
    if (in_dim == 2 && out_dim == 1) {
        return all_to_all_matmul_converse(
            input_tensor,
            weight,
            cluster_axis,
            resources,
            topology,
            num_links,
            memory_config,
            compute_kernel_config,
            row_blocks);
    }
    if (row_blocks != 1) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: row_blocks={} needs q-stem mode (qk_rope_head_dim) or the converse (in_dim=2, "
            "out_dim=1)",
            row_blocks));
    }
    if (in_dim != 1 || out_dim != 2) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: (in_dim, out_dim) must be (1, 2) (heads -> sequence, then the matmul) or (2, 1) "
            "(the matmul, then sequence -> heads), got ({}, {})",
            in_dim,
            out_dim));
    }
    const AllToAllMatmulParams params =
        resolve_params(input_tensor, weight, cluster_axis, topology, num_links, memory_config, compute_kernel_config);
    return launch(input_tensor, weight, params, resources).at(0);
}

std::tuple<Tensor, Tensor> all_to_all_matmul_qstem(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t qk_rope_head_dim,
    const AllToAllMatmulResources& resources,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<MemoryConfig>& rope_memory_config,
    int32_t row_blocks) {
    if (qk_rope_head_dim <= 0) {
        throw std::invalid_argument(
            fmt::format("all_to_all_matmul: qk_rope_head_dim must be positive, got {}", qk_rope_head_dim));
    }
    const AllToAllMatmulParams params = resolve_params(
        input_tensor,
        weight,
        cluster_axis,
        topology,
        num_links,
        memory_config,
        compute_kernel_config,
        qk_rope_head_dim,
        rope_memory_config,
        row_blocks);
    std::vector<Tensor> outs = launch(input_tensor, weight, params, resources);
    return {outs.at(0), outs.at(1)};
}

AllToAllMatmulResources all_to_all_matmul_resources(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    tt::tt_fabric::Topology topology,
    int32_t num_links,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<int32_t>& qk_rope_head_dim,
    int32_t in_dim,
    int32_t out_dim,
    int32_t row_blocks) {
    if (row_blocks != 1 && !qk_rope_head_dim.has_value() && !(in_dim == 2 && out_dim == 1)) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: row_blocks={} needs q-stem mode (qk_rope_head_dim) or the converse (in_dim=2, "
            "out_dim=1)",
            row_blocks));
    }
    if (in_dim == 2 && out_dim == 1) {
        if (qk_rope_head_dim.has_value()) {
            throw std::invalid_argument("all_to_all_matmul: qk_rope_head_dim (q-stem mode) needs in_dim=1, out_dim=2");
        }
        const auto [params, plan] = resolve_converse(
            input_tensor, weight, cluster_axis, topology, num_links, memory_config, compute_kernel_config, row_blocks);
        MeshDevice* mesh = input_tensor.device();
        check_not_capturing(mesh);
        const uint32_t counters = plan.core_plan.heads_per_core;
        const CoreRangeSet cores = a2a::converse_semaphore_cores(mesh);
        AllToAllMatmulResources resources{.in_dim = 2, .out_dim = 1, .num_counters = counters};
        resources.semaphores.reserve(2u + counters);
        for (uint32_t i = 0; i < 2u + counters; ++i) {  // ready, done, then the block counters
            resources.semaphores.push_back(make_semaphore(mesh, cores));
        }
        tt::tt_metal::distributed::Synchronize(*mesh, std::nullopt);
        return resources;
    }
    if (in_dim != 1 || out_dim != 2) {
        throw std::invalid_argument(fmt::format(
            "all_to_all_matmul: (in_dim, out_dim) must be (1, 2) or (2, 1), got ({}, {})", in_dim, out_dim));
    }
    const int32_t rope = qk_rope_head_dim.value_or(0);
    if (qk_rope_head_dim.has_value() && rope <= 0) {
        throw std::invalid_argument(fmt::format("all_to_all_matmul: qk_rope_head_dim must be positive, got {}", rope));
    }
    const AllToAllMatmulParams params = resolve_params(
        input_tensor,
        weight,
        cluster_axis,
        topology,
        num_links,
        memory_config,
        compute_kernel_config,
        rope,
        std::nullopt,
        row_blocks);
    return make_forward_resources(input_tensor, weight, params);
}

}  // namespace ttnn::experimental
