// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_router_scores_all_gather_device_operation.hpp"

#include <optional>
#include <utility>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

namespace {

using ttnn::experimental::prim::AllGatherAsyncDeviceOperation;

MoeRouterScoresDeviceOperation::tensor_args_t scores_args(const MoeRouterScoresAllGatherInputs& t) {
    return {.x = t.x, .gate = t.gate, .bias = t.bias};
}

constexpr const char* PHASED_KERNELS =
    "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/";

// The routing's all-gather as a second phase of the all-gather's workers (moe_ag_phased_reader / _writer.cpp): their
// kernels swapped for the phased copies and given the routing's tensors; the fused router's writers signal the
// workers' readers once their routing is written.
void add_routing_phase(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& x,
    const Tensor& routing,
    const Tensor& routing_all,
    const std::optional<std::pair<Tensor, Tensor>>& counts,
    uint32_t num_router_cores) {
    using tt::tt_metal::KernelDescriptor;
    auto& reader = desc.kernels[0];
    auto& writer = desc.kernels[1];
    TT_FATAL(
        reader.kernel_source.ends_with("minimal_default_reader.cpp") &&
            writer.kernel_source.ends_with("minimal_default_writer.cpp"),
        "moe_router_scores_all_gather: the all-gather's reader / writer must be kernels 0 and 1");
    reader.kernel_source = std::string(PHASED_KERNELS) + "moe_ag_phased_reader.cpp";
    writer.kernel_source = std::string(PHASED_KERNELS) + "moe_ag_phased_writer.cpp";
    const auto& rs = routing.padded_shape();  // [H, T, 3 top_k]
    constexpr uint32_t TILE = 32;
    const uint32_t ready_sem = ttnn::experimental::ccl::add_semaphore_descriptor(desc, reader.core_ranges);
    for (auto* k : {&reader, &writer}) {
        KernelDescriptor::RTArgList args;
        args.push_back(counts.has_value() ? 2u : 1u);  // phases after the rows
        args.push_back(routing.buffer());
        args.push_back(routing_all.buffer());
        args.push_back(static_cast<uint32_t>(rs[1] / TILE));  // input_Ht
        args.push_back(static_cast<uint32_t>(rs[2] / TILE));  // input_Wt
        args.push_back(static_cast<uint32_t>(rs[0]));         // batch_head_count
        args.push_back(ready_sem);
        args.push_back(num_router_cores);
        if (counts.has_value()) {  // the device's pairs per expert (written before the router's signal)
            const auto& cs = counts->first.padded_shape();
            args.push_back(counts->first.buffer());
            args.push_back(counts->second.buffer());
            args.push_back(static_cast<uint32_t>(cs[-2] / TILE));
            args.push_back(static_cast<uint32_t>(cs[-1] / TILE));
            args.push_back(static_cast<uint32_t>(cs.volume() / (cs[-2] * cs[-1])));
            args.push_back(0u);
            args.push_back(0u);
        }
        args.push_back(0u);  // no done targets
        k->emplace_common_runtime_args(args);
    }
    // the router's writer: after its last routing tile, one increment on every all-gather reader's semaphore
    KernelDescriptor* router_writer = nullptr;
    for (auto& k : desc.kernels) {
        if (k.kernel_source.ends_with("writer_moe_router_fused.cpp")) {
            router_writer = &k;
        }
    }
    TT_FATAL(router_writer != nullptr, "moe_router_scores_all_gather: gather_routing needs the fused top-k");
    for (auto& [name, value] : router_writer->named_compile_time_args) {
        if (name == "ag_signal_sem") {
            value = ready_sem;
        } else if (name == "ag_signal") {
            value = 1;
        }
    }
    KernelDescriptor::RTArgList targets;
    const auto cores = tt::tt_metal::corerange_to_cores(reader.core_ranges, std::nullopt, true);
    targets.push_back(static_cast<uint32_t>(cores.size()));
    for (const auto& c : cores) {
        const auto v = x.device()->worker_core_from_logical_core(c);
        targets.push_back(static_cast<uint32_t>(v.x | (v.y << 16)));
    }
    router_writer->emplace_common_runtime_args(targets);
}

tt::tt_metal::ProgramDescriptor build_program_descriptor(
    const MoeRouterScoresAllGatherParams& op,
    const ttnn::MeshCoordinate& coord,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out) {
    auto ag = all_gather_part_descriptor(op.all_gather, coord, t.rows, out[2]);
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    MoeRouterScoresDeviceOperation::tensor_return_value_t scores_out{out[0], out[1]};
    std::optional<Tensor> rest;
    uint32_t rest_units = 0;
    if (op.pack_rest_from > 0) {
        rest = out.back();
        rest_units = op.pack_rest_from * (t.x.padded_shape()[-2] / 32);
    }
    const auto scores_desc = router_scores_descriptor(
        op.scores, scores_args(t), scores_out, CoreCoord(grid.x, ag.free_rows), rest, rest_units);
    auto desc = tt::tt_metal::merge_program_descriptors({ag.desc, scores_desc});
    if (op.gather_routing) {
        std::optional<std::pair<Tensor, Tensor>> counts;
        if (op.scores.index_ranks) {
            counts = std::make_pair(out[1], out[4]);
        }
        add_routing_phase(desc, t.x, out[0], out[3], counts, grid.x * ag.free_rows);
    }
    return desc;
}

}  // namespace

tt::tt_metal::WorkloadDescriptor MoeRouterScoresAllGatherProgramFactory::create_workload_descriptor(
    const MoeRouterScoresAllGatherParams& op,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    const auto coords = tensor_coords.coords();
    workload.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        workload.programs.push_back({ttnn::MeshCoordinateRange(coord), build_program_descriptor(op, coord, t, out)});
    }
    return workload;
}

MoeRouterScoresAllGatherMeshWorkloadFactory::cached_mesh_workload_t
MoeRouterScoresAllGatherMeshWorkloadFactory::create_mesh_workload(
    const MoeRouterScoresAllGatherParams& op,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out) {
    return descriptor_adapter_t::create_mesh_workload(op, tensor_coords, t, out);
}

void MoeRouterScoresAllGatherMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const MoeRouterScoresAllGatherParams& op,
    const MoeRouterScoresAllGatherInputs& t,
    MoeRouterScoresAllGatherResult& out) {
    descriptor_adapter_t::apply_descriptor(cached_workload, op, t, out);
    for (auto& [range, program] : cached_workload.workload.get_programs()) {
        apply_all_gather_part_semaphores(program, op.all_gather);
    }
}

void MoeRouterScoresAllGatherDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& op, const tensor_args_t& t) {
    MoeRouterScoresDeviceOperation::validate_on_program_cache_miss(op.scores, scores_args(t));
    AllGatherAsyncDeviceOperation::validate_on_program_cache_miss(op.all_gather, op.all_gather_inputs);
    TT_FATAL(
        AllGatherAsyncDeviceOperation::select_program_factory(op.all_gather, op.all_gather_inputs).index() == 0,
        "moe_router_scores_all_gather runs the minimal default all-gather only");
    TT_FATAL(!t.rows.memory_config().is_sharded(), "moe_router_scores_all_gather: the rows must be interleaved");
    TT_FATAL(!op.all_gather.sub_core_grid.has_value(), "moe_router_scores_all_gather takes no sub_core_grids");
    TT_FATAL(
        !op.scores.index_ranks || op.gather_routing,
        "moe_router_scores_all_gather: the routing's ranks (index_ranks) need gather_routing");
    if (op.gather_routing) {
        TT_FATAL(op.scores.top_k > 0, "moe_router_scores_all_gather: gather_routing needs the fused top-k");
        TT_FATAL(
            op.all_gather.topology == ttnn::ccl::Topology::Ring && !op.all_gather.reverse_order &&
                t.rows.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM &&
                t.rows.buffer()->page_size() == 32 * 32 * 2 && op.all_gather.dim == 2,
            "moe_router_scores_all_gather: gather_routing runs a ring all-gather on dim 2 of DRAM rows in 2 KB "
            "pages (the routing's page size)");
    }
    if (op.pack_rest_from > 0) {
        const auto& xs = t.x.logical_shape();
        TT_FATAL(op.scores.top_k > 0, "moe_router_scores_all_gather: pack_rest_from needs the fused top-k");
        TT_FATAL(
            op.pack_rest_from < xs[0] && xs[1] % 32 == 0 && 1024 % xs[2] == 0,
            "moe_router_scores_all_gather: pack_rest_from {} needs fewer than the {} heads, whole tile-rows and whole "
            "rows per 2 KB page",
            op.pack_rest_from,
            xs[0]);
    }
}

void MoeRouterScoresAllGatherDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& op, const tensor_args_t& t) {
    validate_on_program_cache_miss(op, t);
}

MoeRouterScoresAllGatherDeviceOperation::spec_return_value_t
MoeRouterScoresAllGatherDeviceOperation::compute_output_specs(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto [scores, biased] = MoeRouterScoresDeviceOperation::compute_output_specs(op.scores, scores_args(t));
    spec_return_value_t specs{
        scores, biased, AllGatherAsyncDeviceOperation::compute_output_specs(op.all_gather, op.all_gather_inputs)};
    if (op.gather_routing) {
        const auto& rs = scores.logical_shape();  // the routing [H, T, 3 top_k]
        specs.push_back(TensorSpec(
            ttnn::Shape({1, rs[0], rs[1] * op.all_gather.ring_size, rs[2]}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::UINT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                tt::tt_metal::MemoryConfig{
                    tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM})));
        if (op.scores.index_ranks) {  // every device's pairs per expert: [1, 1, ring_size * 32, counts' width]
            const auto& cs = biased.logical_shape();
            specs.push_back(TensorSpec(
                ttnn::Shape({1, 1, cs[-2] * op.all_gather.ring_size, cs[-1]}),
                tt::tt_metal::TensorLayout(
                    tt::tt_metal::DataType::UINT16,
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    tt::tt_metal::MemoryConfig{
                        tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM})));
        }
    }
    if (op.pack_rest_from > 0) {
        const auto& xs = t.x.logical_shape();  // [H, T, d]: moe_pack_rows_split's rest of [1, H, T, d]
        specs.push_back(TensorSpec(
            ttnn::Shape({1, xs[0] - op.pack_rest_from, xs[1] * (xs[2] / 32), 32}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                tt::tt_metal::MemoryConfig{
                    tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM})));
    }
    return specs;
}

MoeRouterScoresAllGatherDeviceOperation::tensor_return_value_t
MoeRouterScoresAllGatherDeviceOperation::create_output_tensors(
    const operation_attributes_t& op, const tensor_args_t& t) {
    auto [scores, biased] = MoeRouterScoresDeviceOperation::create_output_tensors(op.scores, scores_args(t));
    tensor_return_value_t out{
        scores, biased, AllGatherAsyncDeviceOperation::create_output_tensors(op.all_gather, op.all_gather_inputs)};
    const auto specs = compute_output_specs(op, t);
    for (size_t i = out.size(); i < specs.size(); ++i) {
        out.push_back(create_device_tensor(specs[i], t.x.device()));
    }
    return out;
}

std::vector<tt::tt_metal::TensorTopology> MoeRouterScoresAllGatherDeviceOperation::compute_output_topologies(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& x_topology = t.x.tensor_topology();
    const auto gathered =
        AllGatherAsyncDeviceOperation::compute_output_topologies(op.all_gather, op.all_gather_inputs).front();
    std::vector<tt::tt_metal::TensorTopology> topologies{x_topology, x_topology, gathered};
    if (op.gather_routing) {
        topologies.push_back(gathered);
        if (op.scores.index_ranks) {
            topologies.push_back(gathered);
        }
    }
    if (op.pack_rest_from > 0) {
        topologies.push_back(x_topology);
    }
    return topologies;
}

ttsl::hash::hash_t MoeRouterScoresAllGatherDeviceOperation::compute_program_hash(
    const operation_attributes_t& op, const tensor_args_t& t) {
    const auto& ag = op.all_gather;
    return tt::tt_metal::operation::hash_operation<MoeRouterScoresAllGatherDeviceOperation>(
        op.scores.apply_sigmoid,
        op.scores.top_k,
        op.scores.route_scale,
        op.scores.index_ranks,
        op.scores.split_select,
        op.scores.select_opts,
        op.gather_routing,
        op.pack_rest_from,
        ag.dim,
        ag.num_links,
        ag.ring_size,
        ag.output_mem_config,
        ag.topology,
        ag.cluster_axis,
        ag.barrier_semaphore.has_value(),
        ag.chunks_per_sync,
        ag.num_workers_per_link,
        ag.num_buffers_per_channel,
        t);
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

std::vector<ttnn::Tensor> moe_router_scores_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    bool apply_sigmoid,
    const ttnn::Tensor& rows,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    uint32_t top_k,
    float route_scale,
    bool gather_routing,
    uint32_t pack_rest_from,
    bool index_ranks) {
    namespace pc = ttnn::operations::experimental::moe_block::per_core_routed_expert;
    using Op = pc::MoeRouterScoresAllGatherDeviceOperation;
    auto [ag, ag_inputs] = pc::all_gather_part_args(
        rows,
        dim,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel);
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .scores =
                {.apply_sigmoid = apply_sigmoid,
                 .top_k = top_k,
                 .route_scale = route_scale,
                 .index_ranks = index_ranks && top_k > 0,
                 .split_select = top_k > 0 && pc::router_split_select_requested(),
                 .select_opts = top_k > 0 ? pc::router_select_opts_requested() : 0u},
            .all_gather = std::move(ag),
            .all_gather_inputs = std::move(ag_inputs),
            .gather_routing = gather_routing,
            .pack_rest_from = pack_rest_from},
        Op::tensor_args_t{.x = x, .gate = gate, .bias = bias, .rows = rows});
}

}  // namespace ttnn::prim
