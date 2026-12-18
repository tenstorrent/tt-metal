// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// GCL5 (C9, DESIGN.md 2.76): the reduce-scatter with tt-metal's fused addcmul, out = a + s RS(p) b, where tt-metal's
// minimal_matmul_strided_reduce_scatter_async applies it: its ring strided reduce-scatter program
// (build_ring_strided_reduce_scatter_async_program_artifacts with fused_ternary_scalar / addcmul_input_tensor1 / 2: the
// FUSE_RS_ADDCMUL reduction step and the reader's a / b reads), here as a standalone device operation on automatmul's
// matmul output p (tt-metal's standalone strided_reduce_scatter_async passes no ternary). Ring topology, dim 3.

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/strided_reduce_scatter_async_op_device_operation_types.hpp"
#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/strided_reduce_scatter_ring_program_factory.hpp"
#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim::automatmul::rs_tern {

namespace srs = ttnn::operations::experimental::ccl::strided_reduce_scatter_async::detail;

struct Attrs {
    srs::operation_attributes_t rs;
    float scalar = 1.0f;
    auto attributes() const {
        auto a = rs.attributes();
        a.emplace_back("scalar", scalar);
        return a;
    }
};

struct Tensors {
    Tensor input_tensor;
    std::optional<Tensor> optional_intermediate_tensor;
    std::optional<Tensor> optional_output_tensor;
    Tensor tern_a;
    Tensor tern_b;
};

struct Factory {
    using shared_variables_t = srs::StridedReduceScatterProgramArtifacts;
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;
    static cached_mesh_workload_t create_mesh_workload(
        const Attrs& attrs, const ttnn::MeshCoordinateRangeSet& coords, const Tensors& t, std::vector<Tensor>& out);
    static ttnn::device_operation::CachedProgram<shared_variables_t> create_at(
        const Attrs& attrs, const ttnn::MeshCoordinate& coord, const Tensors& t, std::vector<Tensor>& out);
    static void override_runtime_arguments(
        cached_mesh_workload_t& cached, const Attrs& attrs, const Tensors& t, std::vector<Tensor>& out);
};

struct RsTernDeviceOperation {
    using operation_attributes_t = Attrs;
    using tensor_args_t = Tensors;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<Factory>;

    static program_factory_t select_program_factory(const Attrs&, const Tensors&);
    static void validate_on_program_cache_hit(const Attrs&, const Tensors&);
    static void validate_on_program_cache_miss(const Attrs&, const Tensors&);
    static spec_return_value_t compute_output_specs(const Attrs&, const Tensors&);
    static tensor_return_value_t create_output_tensors(const Attrs&, const Tensors&);
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(const Attrs&, const Tensors&);
    static ttsl::hash::hash_t compute_program_hash(const Attrs&, const Tensors&);
};

// p [B = 1, 1, S, N] -> [intermediate, output [1, 1, S, N / ring]] with out = a + s RS(p) b; a [.., S, N / ring], b that or
// one row, both in p's dtype. semaphores: 3 (as tt-metal's strided RS), barrier: one.
std::vector<Tensor> launch(
    const Tensor& p, const std::optional<Tensor>& output, uint32_t num_links, uint32_t ring_size,
    const tt::tt_metal::MemoryConfig& out_mc, std::vector<GlobalSemaphore> semaphores, GlobalSemaphore barrier,
    std::optional<uint32_t> cluster_axis, uint32_t mm_block_ht, uint32_t mm_block_wt, const Tensor& a, const Tensor& b,
    float scalar);

}  // namespace ttnn::experimental::prim::automatmul::rs_tern
