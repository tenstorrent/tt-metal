// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "../transfer_sliding_window_kv_cache.hpp"

#include <optional>
#include <internal/fabric.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/per_device_program_merge.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"

namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache {
namespace history {
using namespace tt::tt_metal;
constexpr uint32_t window = 128;  // positions a query attends
const CoreCoord core{0, 0};

struct Params {
    WindowTransfer mode;
    uint32_t layer, layers, slots, history_rows, sp_axis;
    // Reflection needs a default-constructible attribute. The binding requires this value.
    std::optional<GlobalSemaphore> semaphore;
};
struct Inputs {
    Tensor workspace, history, slot, start, end;
};

auto& destination(const Params& p, const Inputs& t) {
    return p.mode == WindowTransfer::RESTORE ? t.workspace : t.history;
}

struct Factory {
    struct shared_variables_t {};
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static ProgramDescriptor descriptor(const Params& p, const Inputs& t, const MeshCoordinate& coord) {
        auto& mesh = *t.workspace.device();
        const uint32_t chips = mesh.shape().mesh_size();
        ProgramDescriptor desc;
        KernelDescriptor k;
        k.kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/transfer_sliding_window_kv_cache/device/kernels/"
            "transfer_sliding_window_kv_cache.cpp";
        k.source_type = KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = CoreRangeSet(CoreRange(core));
        k.config =
            DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default};
        for (const auto& define : internal::get_fabric_kernel_defines(mesh)) {
            k.defines.push_back(define);
        }
        for (const auto* x : {&t.workspace, &t.history, &t.slot}) {
            TensorAccessorArgs(x->mesh_tensor()).append_to(k.compile_time_args);
        }
        const uint32_t stride = t.workspace.buffer()->aligned_page_size();
        k.named_compile_time_args = {
            {"chips", chips},
            {"save", p.mode != WindowTransfer::RESTORE},
            {"paired", p.mode == WindowTransfer::SAVE_RESTORE},
            {"stripe", t.workspace.logical_shape()[2] / 2},
            {"stride", stride},
            {"rows_per_packet", std::min<uint32_t>(32, tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / stride)},
            {"payload", t.workspace.logical_shape()[3] * t.workspace.element_size()},
            {"layers", p.layers},
            {"slots", p.slots},
            {"history_rows", p.history_rows}};
        // One outgoing area and one independent landing area per direction.
        const uint32_t first_rows = p.mode == WindowTransfer::RESTORE ? window : p.history_rows;
        const uint32_t staged_rows = 2 * first_rows + (p.mode == WindowTransfer::SAVE_RESTORE ? window : 0);
        desc.cbs.push_back(CBDescriptor{
            .total_size = staged_rows * stride + 256,
            .core_ranges = k.core_ranges,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = 0, .data_format = tt::DataFormat::RawUInt8, .page_size = 64}}}});
        KernelDescriptor::RTArgList common;
        for (const auto* x : {&t.workspace, &t.history, &t.slot, &t.start, &t.end}) {
            common.push_back(x->buffer());
        }
        common.push_back(p.layer);
        common.push_back(static_cast<uint32_t>(p.semaphore->address()));  // smuggled-rta-ok: semaphore
        k.emplace_common_runtime_args(common);

        // Route by SP-major owner, never by a physical chip number. Open one connection per first hop.
        auto source = mesh.get_fabric_node_id(coord);
        std::vector<CoreCoord> hops;
        std::vector<tt::tt_fabric::FabricNodeId> peers;
        std::vector<uint32_t> routes;
        const uint32_t tp = mesh.shape()[1 - p.sp_axis];
        for (uint32_t i = 0; i < chips; ++i) {
            auto target = coord;
            target[p.sp_axis] = i / tp;
            target[1 - p.sp_axis] = i % tp;
            if (target == coord) {
                routes.insert(routes.end(), {0, 0, 0});
                continue;
            }
            auto node = mesh.get_fabric_node_id(target);
            auto hop = tt::tt_fabric::get_forwarding_eth_core(mesh, source, node, 0);
            size_t index = std::find(hops.begin(), hops.end(), hop) - hops.begin();
            if (index == hops.size()) {
                TT_FATAL(index < 4, "transfer_sliding_window_kv_cache supports up to four first hops");
                hops.push_back(hop);
                peers.push_back(node);
            }
            routes.insert(routes.end(), {static_cast<uint32_t>(index), node.chip_id, *node.mesh_id});
        }
        std::vector<uint32_t> teardown, indices;
        for (uint32_t i = 0; i < 8; ++i) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = i, .core_type = tt::CoreType::WORKER, .core_ranges = k.core_ranges, .initial_value = 0});
            if (i < peers.size() * 2) {
                (i % 2 ? indices : teardown).push_back(i);
            }
        }
        auto connections = internal::compute_fabric_connection_rt_args(mesh, source, peers, {0}, teardown, indices);
        KernelDescriptor::RTArgList rt;
        rt.push_back(static_cast<uint32_t>(coord[p.sp_axis] * tp + coord[1 - p.sp_axis]));
        rt.push_back(static_cast<uint32_t>(peers.size()));
        rt.append(connections);
        rt.append(routes);
        k.emplace_runtime_args(core, rt);
        desc.kernels.push_back(std::move(k));
        return desc;
    }

    static cached_mesh_workload_t create_mesh_workload(
        const Params& p, const MeshCoordinateRangeSet& coords, const Inputs& t, Tensor&) {
        tt::tt_metal::distributed::MeshWorkload workload;
        std::unordered_map<MeshCoordinateRange, shared_variables_t> shared;
        for (const auto& range : coords.ranges()) {
            std::vector<ProgramDescriptor> descriptors;
            for (const auto& coord : range) {
                descriptors.push_back(descriptor(p, t, coord));
            }
            ttnn::ProgramMergeOptions options;
            options.pad_runtime_args = true;
            auto merged = ttnn::merge_per_device_program_descriptors(descriptors, options);
            TT_FATAL(merged.has_value(), "Expected a common history program");
            workload.add_program(range, Program{*t.workspace.device(), merged->descriptor});
            ttnn::apply_per_device_runtime_args(workload, range, merged->per_device_runtime_args);
            shared[range] = {};
        }
        return {std::move(workload), std::move(shared)};
    }

    static void override_runtime_arguments(cached_mesh_workload_t& cached, const Params& p, const Inputs& t, Tensor&) {
        for (auto& [range, program] : cached.workload.get_programs()) {
            auto& args = GetCommonRuntimeArgs(program, 0);
            size_t i = 0;
            for (const auto* x : {&t.workspace, &t.history, &t.slot, &t.start, &t.end}) {
                args[i++] = x->buffer()->address();
            }
            args[i++] = p.layer;
            args[i] = p.semaphore->address();
        }
    }
};

struct Operation {
    using operation_attributes_t = Params;
    using tensor_args_t = Inputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using topology_return_value_t = std::vector<TensorTopology>;
    using program_factory_t = std::variant<Factory>;

    static auto compute_program_hash(const Params& p, const Inputs& t) {
        const auto& mesh = *t.workspace.device();
        return operation::hash_operation<Operation>(
            p.mode,
            p.layers,
            p.slots,
            p.history_rows,
            p.sp_axis,
            mesh.id(),
            mesh.shape(),
            tt::tt_fabric::GetFabricConfig(mesh),
            t.workspace.tensor_spec(),
            t.history.tensor_spec(),
            t.slot.tensor_spec());
    }
    static void validate_on_program_cache_hit(const Params& p, const Inputs& t) {
        auto* mesh = t.workspace.device();
        const uint32_t chips = mesh->shape().mesh_size();
        TT_FATAL(p.layer < p.layers, "Invalid history layer");
        TT_FATAL(p.mode != WindowTransfer::SAVE_RESTORE || p.layer + 1 < p.layers, "Missing successor history");
        TT_FATAL(
            p.semaphore && p.semaphore->device() == mesh && std::get<0>(p.semaphore->attribute_values()).contains(core),
            "Expected a persistent history semaphore on core (0,0)");
        std::vector<const Buffer*> buffers;
        for (const auto* x : {&t.workspace, &t.history, &t.slot, &t.start, &t.end}) {
            const auto* b = x->buffer();
            TT_FATAL(
                x->device() == mesh && b && b->buffer_type() == BufferType::DRAM && x->layout() == Layout::ROW_MAJOR,
                "Expected row-major DRAM tensors on the same mesh");
            for (const auto* other : buffers) {
                TT_FATAL(
                    b->address() + b->aligned_size_per_bank() <= other->address() ||
                        other->address() + other->aligned_size_per_bank() <= b->address(),
                    "Overlapping history buffers");
            }
            if (x == &t.workspace || x == &t.history) {
                buffers.push_back(b);
                // The kernel groups adjacent pages within a physical DRAM shard.
                const auto& nd = x->memory_config().nd_shard_spec();
                TT_FATAL(
                    nd.has_value() && nd->shard_shape.rank() == 4 && nd->shard_shape[0] == 1 &&
                        nd->shard_shape[1] == 1 && nd->shard_shape[2] == 32 &&
                        nd->shard_shape[3] == x->logical_shape()[-1],
                    "Expected full-width 32-row DRAM shards");
                TT_FATAL(
                    ttnn::operations::ccl::common::tensor_dim_shard_factor(*x, 2) == chips &&
                        x->logical_shape().rank() == 4 && x->logical_shape()[0] == 1 && x->logical_shape()[1] == 1 &&
                        x->logical_shape()[2] == b->num_pages(),
                    "Expected full-mesh [1,1,rows,width] shards");
            } else {
                const auto& topology = x->tensor_topology();
                const auto& placements = topology.placements();
                TT_FATAL(
                    topology.distribution_shape().mesh_size() == chips &&
                        placements.size() == topology.distribution_shape().dims() &&
                        std::all_of(
                            placements.begin(),
                            placements.end(),
                            [](const auto& placement) {
                                return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(
                                    placement);
                            }),
                    "Expected metadata replicated on every chip");
                TT_FATAL(
                    x->dtype() == DataType::UINT32 && x->logical_volume() == 1 &&
                        x->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                    "Expected a uint32 scalar");
            }
        }
    }
    static void validate_on_program_cache_miss(const Params& p, const Inputs& t) {
        validate_on_program_cache_hit(p, t);
        const auto& mesh = *t.workspace.device();
        // The gather polls a raw semaphore address. Quasar needs an uncached alias for fabric writes.
        TT_FATAL(mesh.arch() != tt::ARCH::QUASAR, "transfer_sliding_window_kv_cache is not supported on Quasar");
        const uint32_t chips = mesh.shape().mesh_size();
        TT_FATAL(
            mesh.shape().dims() == 2 && (chips == 32 || (mesh.shape()[0] == 4 && mesh.shape()[1] == 4)) &&
                p.sp_axis < 2 && tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh)),
            "Expected a 4x4 or 32-chip mesh on a 2D fabric with sp_axis 0 or 1");
        const auto& w = t.workspace;
        const auto& h = t.history;
        auto stride = w.buffer()->aligned_page_size();
        TT_FATAL(
            (w.dtype() == DataType::FP8_E4M3 && w.logical_shape()[3] == 656) ||
                (w.dtype() == DataType::BFLOAT16 && w.logical_shape()[3] == 576),
            "Expected GLM scaled FP8 or BF16 rows");
        TT_FATAL(
            p.history_rows >= window && p.history_rows % 32 == 0,
            "Expected history_rows in whole 32-row stripes covering the window");
        TT_FATAL(
            p.slots > 0 && uint64_t{p.layers} * p.slots <= UINT32_MAX / p.history_rows &&
                h.logical_shape()[2] == p.history_rows * ((p.slots * p.layers + chips - 1) / chips) &&
                w.logical_shape()[2] >= 2 * window && w.logical_shape()[2] % 64 == 0,
            "Invalid packed history or workspace capacity");
        TT_FATAL(
            w.dtype() == h.dtype() && w.logical_shape()[3] == h.logical_shape()[3] &&
                stride == h.buffer()->aligned_page_size() && stride % 64 == 0 &&
                stride <= tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() && stride <= 1152,
            "Expected matching history and workspace rows fitting one packet");
    }
    static auto compute_output_specs(const Params& p, const Inputs& t) { return destination(p, t).tensor_spec(); }
    static topology_return_value_t compute_output_topologies(const Params& p, const Inputs& t) {
        return {destination(p, t).tensor_topology()};
    }
    static Tensor create_output_tensors(const Params& p, const Inputs& t) { return destination(p, t); }
};
}  // namespace history

Tensor transfer_sliding_window_kv_cache(
    const Tensor& workspace,
    const Tensor& history,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    WindowTransfer mode,
    uint32_t layer,
    uint32_t layers,
    uint32_t slots,
    uint32_t history_rows,
    uint32_t sp_axis,
    const GlobalSemaphore& semaphore) {
    return ttnn::device_operation::launch<history::Operation>(
        history::Params{mode, layer, layers, slots, history_rows, sp_axis, semaphore},
        history::Inputs{workspace, history, slot, start, end});
}
}  // namespace ttnn::operations::experimental::transfer_sliding_window_kv_cache
