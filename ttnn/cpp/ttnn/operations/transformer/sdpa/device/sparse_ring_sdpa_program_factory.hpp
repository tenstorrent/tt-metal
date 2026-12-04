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

// a51: GQA K/V sharing (TT_SPARSE_RING_GQA_SHARE=1, default off; keyed in the program hash). With GQA (NQH > NKH,
// chains off) the units are ordered (kv head, Q block, q head of the group) instead of (q head, Q block), so a core's
// consecutive units are the group's q heads on the same Q blocks: the reader streams each kept K/V piece once for all
// of them (a segment = one kv head) instead of once per q head. Load balancing is off with it.
inline uint32_t sparse_ring_gqa_share(uint32_t nqh, uint32_t nkh) {
    const char* e = std::getenv("TT_SPARSE_RING_GQA_SHARE");
    const bool on = e != nullptr && e[0] == '1';
    return (on && nkh > 0 && nqh > nkh && nqh % nkh == 0 && !sparse_ring_kv_chains_enabled()) ? nqh / nkh : 1u;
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
