// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// GCL5 (C9, DESIGN.md 2.76): tt-metal's ring strided reduce-scatter program with its fused addcmul (rs_tern.hpp). The
// factory is tt-metal's standalone strided_reduce_scatter_async factory (strided_reduce_scatter_async_program.cpp
// RingStridedReduceScatterMeshWorkloadFactory) with the ternary passed through, as its fused MMRS program passes it.

#include "rs_tern.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_validate_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::experimental::prim::automatmul::rs_tern {

using namespace tt::tt_metal;

Factory::cached_mesh_workload_t Factory::create_mesh_workload(
    const Attrs& attrs, const ttnn::MeshCoordinateRangeSet& coords, const Tensors& t, std::vector<Tensor>& out) {
    tt::tt_metal::distributed::MeshWorkload mesh_workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& coord : coords.coords()) {
        auto cp = create_at(attrs, coord, t, out);
        mesh_workload.add_program(ttnn::MeshCoordinateRange(coord), std::move(cp.program));
        shared.emplace(ttnn::MeshCoordinateRange(coord), std::move(cp.shared_variables));
    }
    return {std::move(mesh_workload), std::move(shared)};
}

ttnn::device_operation::CachedProgram<Factory::shared_variables_t> Factory::create_at(
    const Attrs& attrs, const ttnn::MeshCoordinate& coord, const Tensors& t, std::vector<Tensor>& out) {
    const auto& a = attrs.rs;
    const auto& input = t.input_tensor;
    const auto fwd = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input, coord, 1, a.topology, a.cluster_axis);
    const auto bwd = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input, coord, -1, a.topology, a.cluster_axis);
    TT_FATAL(fwd.has_value() || bwd.has_value(), "automatmul RS addcmul: no ring neighbour");
    const uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(input, coord, a.cluster_axis);
    std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> fused_op_signaler = std::nullopt;
    std::optional<ttnn::experimental::ccl::StridedReduceScatterFusedOpSignaler> mm_fused_op_signaler = std::nullopt;
    tt::tt_metal::ProgramDescriptor pd;
    auto shared = ::ttnn::build_ring_strided_reduce_scatter_async_program_artifacts(
        pd, input, out.at(0), coord, fwd, bwd, out.at(1), a.dim, a.num_links, a.ring_size, ring_index, a.topology,
        a.semaphore, a.barrier_semaphore, a.using_persistent_buffers, a.sub_device_id, fused_op_signaler,
        mm_fused_op_signaler, a.num_workers_per_link, a.num_buffers_per_channel, CoreCoord(0, 0), a.mm_cores_y,
        a.mm_block_ht, a.mm_block_wt, a.mm_N_full_block_wt, a.chunk_width_in_mm_blocks,
        std::nullopt,  // mm_window_blocks: a full matmul output
        std::nullopt,  // mm_logical_Ht
        std::nullopt,  // mm_credit_counters
        attrs.scalar, t.tern_a, t.tern_b,
        std::nullopt);  // mm_progress_counters (fused MM -> RS only)
    tt::tt_metal::Program program{*input.device(), pd};
    return {std::move(program), std::move(shared)};
}

void Factory::override_runtime_arguments(
    cached_mesh_workload_t& cached, const Attrs& attrs, const Tensors& t, std::vector<Tensor>& out) {
    const uint32_t slice_Ht = t.input_tensor.padded_shape()[-2] / tt::constants::TILE_HEIGHT;
    for (auto& [range, program] : cached.workload.get_programs()) {
        ::ttnn::ring_strided_reduce_scatter_async_helper_override_runtime_arguments(
            program, cached.shared_variables.at(range), attrs.rs.barrier_semaphore, attrs.rs.semaphore, slice_Ht,
            t.input_tensor, out.at(0), out.at(1), attrs.scalar, t.tern_a, t.tern_b);
    }
}

RsTernDeviceOperation::program_factory_t RsTernDeviceOperation::select_program_factory(const Attrs& attrs,
                                                                                       const Tensors&) {
    TT_FATAL(attrs.rs.topology == ttnn::ccl::Topology::Ring, "automatmul RS addcmul: ring topology only");
    return Factory{};
}

void RsTernDeviceOperation::validate_on_program_cache_hit(const Attrs&, const Tensors& t) {
    for (const Tensor* x : {&t.input_tensor, &t.tern_a, &t.tern_b}) {
        TT_FATAL(x->storage_type() == StorageType::DEVICE && x->is_allocated(), "automatmul RS addcmul: unallocated io");
    }
}

void RsTernDeviceOperation::validate_on_program_cache_miss(const Attrs& attrs, const Tensors& t) {
    const auto& a = attrs.rs;
    const auto& in = t.input_tensor;
    ttnn::experimental::ccl::reduce_scatter_common_validates(in, a.topology, a.dim, a.num_links, a.ring_size,
                                                             a.output_mem_config, t.optional_output_tensor);
    TT_FATAL(a.dim == 3, "automatmul RS addcmul: dim 3 only");
    TT_FATAL(in.logical_shape().rank() == 4 && in.logical_shape()[0] == 1 && in.logical_shape()[1] == 1,
             "automatmul RS addcmul: p must be [1, 1, S, N], got {}", in.logical_shape());
    TT_FATAL(a.semaphore.size() == 3, "automatmul RS addcmul: 3 semaphores");
    TT_FATAL(a.mm_block_ht > 0 && a.mm_block_wt > 0, "automatmul RS addcmul: block sizes");
    const uint32_t S = in.logical_shape()[-2], Nr = in.logical_shape()[-1] / a.ring_size;
    for (const Tensor* x : {&t.tern_a, &t.tern_b}) {
        TT_FATAL(x->storage_type() == StorageType::DEVICE && x->is_allocated() && x->layout() == Layout::TILE &&
                     x->dtype() == in.dtype() && x->logical_shape()[-1] == Nr,
                 "automatmul RS addcmul: an operand must be [.., S, N / ring] in p's dtype, TILE");
    }
    TT_FATAL(t.tern_a.logical_shape().volume() == uint64_t(S) * Nr, "automatmul RS addcmul: a must hold S rows");
    const uint64_t b_rows = t.tern_b.logical_shape().volume() / Nr;
    TT_FATAL(b_rows == 1 || b_rows == S, "automatmul RS addcmul: b must be one row or S rows");
}

RsTernDeviceOperation::spec_return_value_t RsTernDeviceOperation::compute_output_specs(const Attrs& attrs,
                                                                                      const Tensors& t) {
    const auto& a = attrs.rs;
    const auto& in = t.input_tensor;
    auto inter_shape = in.logical_shape();
    inter_shape[0] = 1;  // ring: one batch at a time
    const MemoryConfig inter_mc = a.optional_intermediate_mem_config.value_or(in.memory_config());
    auto out_shape = in.logical_shape();
    out_shape[a.dim] /= a.ring_size;
    return {TensorSpec(inter_shape, TensorLayout(in.dtype(), in.tensor_spec().page_config(), inter_mc)),
            TensorSpec(out_shape, TensorLayout(in.dtype(), in.tensor_spec().page_config(), a.output_mem_config))};
}

RsTernDeviceOperation::tensor_return_value_t RsTernDeviceOperation::create_output_tensors(const Attrs& attrs,
                                                                                         const Tensors& t) {
    const auto specs = compute_output_specs(attrs, t);
    Tensor inter = t.optional_intermediate_tensor ? *t.optional_intermediate_tensor
                                                  : ttnn::create_device_tensor(specs[0], t.input_tensor.device());
    Tensor out = t.optional_output_tensor ? *t.optional_output_tensor
                                          : ttnn::create_device_tensor(specs[1], t.input_tensor.device());
    return {inter, out};
}

std::vector<tt::tt_metal::TensorTopology> RsTernDeviceOperation::compute_output_topologies(const Attrs& attrs,
                                                                                          const Tensors& t) {
    const auto& in_topo = t.input_tensor.tensor_topology();
    const auto out_topo = ttnn::operations::ccl::common::reduce_scatter_output_topology(
        t.input_tensor, attrs.rs.cluster_axis, static_cast<int32_t>(attrs.rs.dim));
    return {in_topo, out_topo.value_or(in_topo)};
}

ttsl::hash::hash_t RsTernDeviceOperation::compute_program_hash(const Attrs& attrs, const Tensors& t) {
    const auto& a = attrs.rs;
    return ttsl::hash::hash_objects(
        0xC9A5u, a.dim, a.num_links, a.ring_size, a.output_mem_config, a.optional_intermediate_mem_config, a.topology,
        a.barrier_semaphore.has_value(), a.using_persistent_buffers, a.cluster_axis, a.num_workers_per_link,
        a.num_buffers_per_channel, a.mm_cores_y, a.mm_block_ht, a.mm_block_wt, a.mm_N_full_block_wt,
        a.chunk_width_in_mm_blocks, attrs.scalar, t.input_tensor.tensor_spec(), t.tern_a.tensor_spec(),
        t.tern_b.tensor_spec(),
        t.optional_output_tensor ? std::optional<TensorSpec>(t.optional_output_tensor->tensor_spec()) : std::nullopt);
}

std::vector<Tensor> launch(
    const Tensor& p, const std::optional<Tensor>& output, uint32_t num_links, uint32_t ring_size,
    const tt::tt_metal::MemoryConfig& out_mc, std::vector<GlobalSemaphore> semaphores, GlobalSemaphore barrier,
    std::optional<uint32_t> cluster_axis, uint32_t mm_block_ht, uint32_t mm_block_wt, const Tensor& a, const Tensor& b,
    float scalar) {
    Attrs attrs;
    attrs.rs = srs::operation_attributes_t{
        3,
        num_links,
        ring_size,
        output ? output->memory_config() : out_mc,
        std::nullopt,
        ttnn::ccl::Topology::Ring,
        std::move(semaphores),
        std::move(barrier),
        output.has_value(),
        p.device()->get_sub_device_ids().at(0),
        cluster_axis,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        mm_block_ht,
        mm_block_wt,
        std::nullopt,
        std::nullopt};
    attrs.scalar = scalar;
    Tensors t{p, std::nullopt, output, a, b};
    return ttnn::device_operation::launch<RsTernDeviceOperation>(attrs, t);
}

}  // namespace ttnn::experimental::prim::automatmul::rs_tern
