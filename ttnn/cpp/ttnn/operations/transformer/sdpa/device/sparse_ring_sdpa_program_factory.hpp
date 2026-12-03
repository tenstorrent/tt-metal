// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/transformer/sdpa/device/sparse_ring_sdpa_device_operation_types.hpp"

namespace ttnn::prim {

// Head-group K/V chains (default on); TT_SPARSE_RING_KV_CHAINS=0 turns them off (see the program factory). Read on
// every call and keyed in the program hash.
inline bool sparse_ring_kv_chains_enabled() {
    const char* e = std::getenv("TT_SPARSE_RING_KV_CHAINS");
    return !(e != nullptr && e[0] == '0');
}

namespace detail {

struct SparseRingSDPADescriptorAdapterOperation {
    using operation_attributes_t = SparseRingSDPAParams;
    using tensor_args_t = SparseRingSDPAInputs;
    using spec_return_value_t = SparseRingSDPAResultSpec;
    using tensor_return_value_t = SparseRingSDPAResult;
};

}  // namespace detail

struct SparseRingSDPAProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const SparseRingSDPAParams& args,
        const SparseRingSDPAInputs& tensor_args,
        SparseRingSDPAResult& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

struct SparseRingSDPAMeshWorkloadFactory {
    using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
        detail::SparseRingSDPADescriptorAdapterOperation>::DescriptorMeshWorkloadAdapter<SparseRingSDPAProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const SparseRingSDPAParams& args,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SparseRingSDPAInputs& tensor_args,
        SparseRingSDPAResult& output_tensors);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SparseRingSDPAParams& args,
        const SparseRingSDPAInputs& tensor_args,
        SparseRingSDPAResult& output_tensors);
};

static_assert(ttnn::device_operation::MeshWorkloadFactoryConcept<SparseRingSDPAMeshWorkloadFactory>);

}  // namespace ttnn::prim
