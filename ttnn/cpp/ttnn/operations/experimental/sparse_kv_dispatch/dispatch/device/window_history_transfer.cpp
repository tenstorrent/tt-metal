// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "../window_history_transfer.hpp"

#include <optional>
#include <internal/fabric.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sparse_sdpa_device_operation.hpp"
#include "ttnn/per_device_program_merge.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {
namespace history {
using namespace tt::tt_metal;
constexpr uint32_t chips = 32;
constexpr uint32_t window = 128;
const CoreCoord default_core{0, 0};

struct Params {
    WindowTransfer mode;
    uint32_t layer, layers, slots, sp_axis;
    bool local_history;
    CoreCoord core;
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
        const auto& core = p.core;
        ProgramDescriptor desc;
        KernelDescriptor k;
        k.kernel_source = p.local_history ? "ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/dispatch/device/"
                                            "kernels/local_window_history.cpp"
                                          : "ttnn/cpp/ttnn/operations/experimental/sparse_kv_dispatch/dispatch/device/"
                                            "kernels/window_history_transfer.cpp";
        k.source_type = KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = CoreRangeSet(CoreRange(core));
        k.config =
            DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default};
        for (auto x : {&t.workspace, &t.history, &t.slot}) {
            TensorAccessorArgs(x->mesh_tensor()).append_to(k.compile_time_args);
        }
        const uint32_t stride = t.workspace.buffer()->aligned_page_size();
        k.named_compile_time_args = {
            {"save", p.mode != WindowTransfer::RESTORE},
            {"paired", p.mode == WindowTransfer::SAVE_RESTORE},
            {"stripe", t.workspace.logical_shape()[2] / 2},
            {"stride", stride},
            {"payload", t.workspace.logical_shape()[3] * t.workspace.element_size()},
            {"layers", p.layers},
            {"slots", p.slots}};
        // The fabric path also needs an independent receive buffer per direction.
        const uint32_t buffers = p.local_history ? 1 : (p.mode == WindowTransfer::SAVE_RESTORE ? 3 : 2);
        desc.cbs.push_back(CBDescriptor{
            .total_size = buffers * window * stride + 256,
            .core_ranges = k.core_ranges,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = 0, .data_format = tt::DataFormat::RawUInt8, .page_size = 64}}}});
        KernelDescriptor::RTArgList common;
        for (auto x : {&t.workspace, &t.history, &t.slot, &t.start, &t.end}) {
            common.push_back(x->buffer());
        }
        common.push_back(p.layer);
        const uint32_t tp = mesh.shape()[1 - p.sp_axis];
        KernelDescriptor::RTArgList rt;
        rt.push_back(static_cast<uint32_t>(coord[p.sp_axis] * tp + coord[1 - p.sp_axis]));
        if (p.local_history) {
            k.emplace_common_runtime_args(common);
            k.emplace_runtime_args(core, rt);
            desc.kernels.push_back(std::move(k));
            return desc;
        }
        for (const auto& define : internal::get_fabric_kernel_defines(mesh)) {
            k.defines.push_back(define);
        }
        k.named_compile_time_args.emplace_back(
            "rows_per_packet", std::min<uint32_t>(32, tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / stride));
        common.push_back(static_cast<uint32_t>(p.semaphore->address()));  // smuggled-rta-ok: semaphore
        k.emplace_common_runtime_args(common);

        // Route by SP-major owner, never by a physical chip number. Open one connection per first hop.
        auto source = mesh.get_fabric_node_id(coord);
        std::vector<CoreCoord> hops;
        std::vector<tt::tt_fabric::FabricNodeId> peers;
        std::vector<uint32_t> routes;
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
                TT_FATAL(index < 4, "window_history_transfer supports up to four first hops");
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
        rt.push_back(static_cast<uint32_t>(peers.size()));
        rt.append(connections);
        rt.append(routes);
        k.emplace_runtime_args(core, rt);
        desc.kernels.push_back(std::move(k));
        return desc;
    }

    static ttnn::MergedProgramDescriptor merge_history(
        const Params& p, const Inputs& t, const MeshCoordinateRange& range) {
        std::vector<ProgramDescriptor> descriptors;
        for (const auto& coord : range) {
            descriptors.push_back(descriptor(p, t, coord));
        }
        ttnn::ProgramMergeOptions options;
        options.pad_runtime_args = true;
        auto merged = ttnn::merge_per_device_program_descriptors(descriptors, options);
        TT_FATAL(merged.has_value(), "Expected a common history program");
        return std::move(*merged);
    }

    static cached_mesh_workload_t create_mesh_workload(
        const Params& p, const MeshCoordinateRangeSet& coords, const Inputs& t, Tensor&) {
        tt::tt_metal::distributed::MeshWorkload workload;
        std::unordered_map<MeshCoordinateRange, shared_variables_t> shared;
        for (const auto& range : coords.ranges()) {
            auto merged = merge_history(p, t, range);
            workload.add_program(range, Program{*t.workspace.device(), merged.descriptor});
            ttnn::apply_per_device_runtime_args(workload, range, merged.per_device_runtime_args);
            shared[range] = {};
        }
        return {std::move(workload), std::move(shared)};
    }

    static void patch_history(Program& program, uint32_t kernel, const Params& p, const Inputs& t) {
        auto& args = GetCommonRuntimeArgs(program, kernel);
        size_t i = 0;
        for (auto x : {&t.workspace, &t.history, &t.slot, &t.start, &t.end}) {
            args[i++] = x->buffer()->address();
        }
        args[i++] = p.layer;
        if (!p.local_history) {
            args[i] = p.semaphore->address();
        }
    }

    static void override_runtime_arguments(cached_mesh_workload_t& cached, const Params& p, const Inputs& t, Tensor&) {
        for (auto& [range, program] : cached.workload.get_programs()) {
            patch_history(program, 0, p, t);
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
            p.local_history,
            p.core.x,
            p.core.y,
            p.layers,
            p.slots,
            p.sp_axis,
            mesh.id(),
            tt::tt_fabric::GetFabricConfig(mesh),
            t.workspace.tensor_spec(),
            t.history.tensor_spec(),
            t.slot.tensor_spec());
    }
    static void validate_on_program_cache_hit(const Params& p, const Inputs& t) {
        auto* mesh = t.workspace.device();
        TT_FATAL(p.layer < p.layers, "Invalid history layer");
        TT_FATAL(p.mode != WindowTransfer::SAVE_RESTORE || p.layer + 1 < p.layers, "Missing successor history");
        if (p.core != default_core) {
            TT_FATAL(
                p.local_history && p.mode == WindowTransfer::SAVE_RESTORE, "Only local pairs can use a dedicated core");
            const auto grid = mesh->compute_with_storage_grid_size();
            TT_FATAL(p.core.x < grid.x && p.core.y < grid.y, "History worker is outside the compute grid");
        }
        if (p.local_history) {
            TT_FATAL(!p.semaphore, "Chip-local history does not use a fabric semaphore");
        } else {
            TT_FATAL(
                p.semaphore && p.semaphore->device() == mesh &&
                    std::get<0>(p.semaphore->attribute_values()).contains(default_core),
                "Expected a persistent history semaphore on core (0,0)");
        }
        std::vector<const Buffer*> buffers;
        for (auto x : {&t.workspace, &t.history, &t.slot, &t.start, &t.end}) {
            const auto* b = x->buffer();
            TT_FATAL(
                x->device() == mesh && b && b->buffer_type() == BufferType::DRAM && x->layout() == Layout::ROW_MAJOR,
                "Expected row-major DRAM tensors on the same mesh");
            for (auto* other : buffers) {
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
        TT_FATAL(
            mesh.shape().dims() == 2 && mesh.shape().mesh_size() == chips && p.sp_axis < 2 &&
                tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh)),
            "Expected 32 chips on a 2D fabric");
        const auto& w = t.workspace;
        const auto& h = t.history;
        auto stride = w.buffer()->aligned_page_size();
        TT_FATAL(
            (w.dtype() == DataType::FP8_E4M3 && w.logical_shape()[3] == 656) ||
                (w.dtype() == DataType::BFLOAT16 && w.logical_shape()[3] == 576),
            "Expected GLM scaled FP8 or BF16 rows");
        const uint64_t entries = uint64_t{p.layers} * p.slots;
        const auto entries_per_chip = p.local_history ? entries : (entries + chips - 1) / chips;
        TT_FATAL(
            p.slots > 0 && entries <= UINT32_MAX / window && h.logical_shape()[2] == window * entries_per_chip &&
                w.logical_shape()[2] >= 2 * window && w.logical_shape()[2] % 64 == 0,
            "Invalid history or workspace capacity for selected layout");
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

// Reuse both descriptor builders and both cache-hit patchers. Only the history
// worker has rank-specific arguments. The SDPA reader/writer keep indices 0/1.
using SDPA = ttnn::prim::SparseSDPAOperation;
struct JointParams {
    SDPA::operation_attributes_t attention;
    Params history;
};
struct JointInputs {
    Tensor q, kv, indices;
    Tensor workspace, history, slot, start, end;

    SDPA::tensor_args_t attention_inputs() const { return {q, kv, indices, std::nullopt}; }
    Inputs history_inputs() const { return {workspace, history, slot, start, end}; }
};

struct JointFactory {
    struct shared_variables_t {
        uint32_t history_kernel;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const JointParams& p, const MeshCoordinateRangeSet& coords, const JointInputs& t, Tensor& output) {
        tt::tt_metal::distributed::MeshWorkload workload;
        std::unordered_map<MeshCoordinateRange, shared_variables_t> shared;
        for (const auto& range : coords.ranges()) {
            auto desc = SDPA::SparseSDPAProgramFactory::create_descriptor(p.attention, t.attention_inputs(), output);
            auto pair = Factory::merge_history(p.history, t.history_inputs(), range);
            const uint32_t index = desc.kernels.size();
            TT_FATAL(
                pair.descriptor.kernels.size() == 1 && pair.descriptor.cbs.size() == 1 &&
                    pair.descriptor.semaphores.empty(),
                "Expected a single local history worker");
            desc.kernels.push_back(std::move(pair.descriptor.kernels.front()));
            desc.cbs.push_back(std::move(pair.descriptor.cbs.front()));
            for (auto& field : pair.per_device_runtime_args) {
                field.kernel_index += index;
            }
            workload.add_program(range, Program{*t.q.device(), desc});
            ttnn::apply_per_device_runtime_args(workload, range, pair.per_device_runtime_args);
            shared[range] = {index};
        }
        return {std::move(workload), std::move(shared)};
    }

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached, const JointParams& p, const JointInputs& t, Tensor& output) {
        for (auto& [range, program] : cached.workload.get_programs()) {
            SDPA::SparseSDPAProgramFactory::override_runtime_arguments(
                program, p.attention, t.attention_inputs(), output);
            Factory::patch_history(
                program, cached.shared_variables.at(range).history_kernel, p.history, t.history_inputs());
        }
    }
};

struct JointOperation {
    using operation_attributes_t = JointParams;
    using tensor_args_t = JointInputs;
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<JointFactory>;

    static auto compute_program_hash(const JointParams& p, const JointInputs& t) {
        return operation::hash_operation<JointOperation>(
            SDPA::compute_program_hash(p.attention, t.attention_inputs()),
            Operation::compute_program_hash(p.history, t.history_inputs()));
    }

    static void validate_placement(const JointParams& p, const JointInputs& t) {
        auto* mesh = t.q.device();
        TT_FATAL(mesh == t.workspace.device(), "History and attention must be on the same mesh");
        const auto cores = mesh->worker_cores(HalProgrammableCoreType::TENSIX, mesh->get_sub_device_ids().at(0));
        TT_FATAL(
            cores.contains(p.history.core) && !p.attention.worker_core_grid.contains(p.history.core),
            "History worker must belong to the first sub-device outside the attention grid");
        // Both history buffers are written concurrently with attention's reads.
        for (auto* x : {&t.q, &t.kv, &t.indices}) {
            const auto* b = x->buffer();
            if (b->buffer_type() == BufferType::DRAM) {
                for (auto* w : {t.workspace.buffer(), t.history.buffer()}) {
                    TT_FATAL(
                        b->address() + b->aligned_size_per_bank() <= w->address() ||
                            w->address() + w->aligned_size_per_bank() <= b->address(),
                        "History aliases an attention input");
                }
            }
        }
    }

    static void validate_on_program_cache_hit(const JointParams& p, const JointInputs& t) {
        SDPA::validate_on_program_cache_hit(p.attention, t.attention_inputs());
        Operation::validate_on_program_cache_hit(p.history, t.history_inputs());
        validate_placement(p, t);
    }
    static void validate_on_program_cache_miss(const JointParams& p, const JointInputs& t) {
        SDPA::validate_on_program_cache_miss(p.attention, t.attention_inputs());
        Operation::validate_on_program_cache_miss(p.history, t.history_inputs());
        validate_placement(p, t);
    }
    static TensorSpec compute_output_specs(const JointParams& p, const JointInputs& t) {
        return SDPA::compute_output_specs(p.attention, t.attention_inputs());
    }
    static Tensor create_output_tensors(const JointParams& p, const JointInputs& t) {
        return SDPA::create_output_tensors(p.attention, t.attention_inputs());
    }
};
}  // namespace history

Tensor sparse_sdpa_with_history(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& indices,
    uint32_t v_dim,
    ttnn::transformer::SparseKVFormat kv_format,
    float scale,
    uint32_t k_chunk_size,
    const MemoryConfig& memory_config,
    const CoreRangeSet& attention_grid,
    const CoreCoord& history_core,
    const Tensor& workspace,
    const Tensor& history,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    uint32_t layer,
    uint32_t layers,
    uint32_t slots,
    uint32_t sp_axis) {
    // Match sparse_sdpa's default math for compact attention.
    const bool fp8 = kv.dtype() == DataType::FP8_E4M3 || q.dtype() == DataType::FP8_E4M3;
    auto config = ttnn::init_device_compute_kernel_config(
        q.device()->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi2, true, fp8, false);
    return ttnn::device_operation::launch<history::JointOperation>(
        history::JointParams{
            {.scale = scale,
             .v_dim = v_dim,
             .kv_format = kv_format,
             .k_chunk_size = k_chunk_size,
             .compute_kernel_config = config,
             .worker_core_grid = attention_grid,
             .output_mem_config = memory_config},
            {WindowTransfer::SAVE_RESTORE, layer, layers, slots, sp_axis, true, history_core, std::nullopt}},
        history::JointInputs{q, kv, indices, workspace, history, slot, start, end});
}

Tensor window_history_transfer(
    const Tensor& workspace,
    const Tensor& history,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    WindowTransfer mode,
    uint32_t layer,
    uint32_t layers,
    uint32_t slots,
    uint32_t sp_axis,
    const std::optional<GlobalSemaphore>& semaphore,
    bool local_history,
    const std::optional<CoreCoord>& local_core) {
    return ttnn::device_operation::launch<history::Operation>(
        history::Params{
            mode, layer, layers, slots, sp_axis, local_history, local_core.value_or(history::default_core), semaphore},
        history::Inputs{workspace, history, slot, start, end});
}
}  // namespace ttnn::operations::experimental::sparse_kv_dispatch
