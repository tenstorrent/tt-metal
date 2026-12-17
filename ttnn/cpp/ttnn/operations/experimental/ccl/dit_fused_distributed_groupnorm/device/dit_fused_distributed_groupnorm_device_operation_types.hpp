// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt_stl/reflection.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::prim {

// Mirrors GroupNormParams, plus CCL fields for stats all-gather on cluster_axis.
struct DitFusedDistributedGroupnormParams {
    float eps = 0.0f;
    uint32_t num_groups = 0;
    tt::tt_metal::MemoryConfig output_mem_config;
    DeviceComputeKernelConfig compute_kernel_config;
    // Optional unary activation fused into the POST stage (applied after gamma/beta, on the
    // output tile still in DEST). nullopt = plain GroupNorm.
    std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation;

    uint32_t cluster_axis = 0;
    uint32_t ring_size = 1;
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
    // Optional second mesh axis the input is also sharded on (2-D spatial
    // split). After merging the stats over cluster_axis, the op exchanges the
    // merged stats over this axis and merges again, so every device ends up
    // with the stats of the whole mesh. second_ring_size == 1 means there is no
    // second axis.
    uint32_t second_cluster_axis = 0;
    uint32_t second_ring_size = 1;
    ttnn::ccl::Topology second_topology = ttnn::ccl::Topology::Linear;
    // Padded / real element count of a group over the mesh, for input whose
    // spatial extent the caller padded with zeros. 1 means no such padding. It
    // reaches the kernels as a runtime arg, so the program hash leaves it out.
    float padded_to_real_ratio = 1.0f;
    // [0] serves the cluster_axis exchange, [1] the second_cluster_axis
    // exchange.
    std::vector<GlobalSemaphore> multi_device_global_semaphore;
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id;

    auto attributes() const {
        using ttsl::reflection::Attribute;
        std::vector<std::tuple<std::string, Attribute>> attrs;
        attrs.emplace_back("eps", eps);
        attrs.emplace_back("num_groups", num_groups);
        attrs.emplace_back("output_mem_config", output_mem_config);
        attrs.emplace_back("compute_kernel_config", compute_kernel_config);
        attrs.emplace_back("fused_activation", fused_activation);
        attrs.emplace_back("cluster_axis", cluster_axis);
        attrs.emplace_back("ring_size", ring_size);
        attrs.emplace_back("topology", topology);
        attrs.emplace_back("second_cluster_axis", second_cluster_axis);
        attrs.emplace_back("second_ring_size", second_ring_size);
        attrs.emplace_back("second_topology", second_topology);
        attrs.emplace_back("padded_to_real_ratio", padded_to_real_ratio);
        return attrs;
    }
};

// Mirrors GroupNormInputs (gamma/beta), plus persistent stats buffer for AG.
struct DitFusedDistributedGroupnormInputs {
    Tensor input;
    std::optional<Tensor> gamma;
    std::optional<Tensor> beta;
    std::optional<Tensor> input_mask;
    std::optional<Tensor> persistent_output_buffer;
};

// Multi-core mcast GroupNorm layout: cores split into num_virtual_cols group-columns × spatial-row
// stacks (exactly like the stock groupnorm_mcast layout). One mcast-group master per group-column
// owns num_groups/num_virtual_cols groups; masters = num_virtual_cols (for N==1). The column count
// comes from ttnn::operations::normalization::compute_num_virtual_cols so create_stats_buffer, the
// program factory, and the host-side gamma/beta/mask packing all agree.

// Stats stick: PER MASTER, bf16 [mean, var] over that master's num_groups/num_virtual_cols groups.
// stick_bytes = round_up(num_groups_per_core * 4, 64) — a multiple of NOC_DRAM_READ_ALIGNMENT_BYTES
// (64 on Blackhole) because each master NoC-reads its own sub-stick at DRAM offset slot*stick_bytes,
// and non-64-aligned offsets read back as zero on BH. A single forwarder coalesces all masters'
// sub-sticks into one packet (num_groups*4 B ≤ one fabric packet), so num_chunks_per_device = 1,
// total_pages = ring_size, and the DRAM page = num_masters * stick_bytes. With a second cluster
// axis, a second forwarder exchanges the merged stats over that axis into pages
// [ring_size, ring_size + second_ring_size) of the same buffer.
struct DitFusedDistributedGroupnormSizing {
    bool is_local = false;
    uint32_t num_groups = 0;
    uint32_t num_masters = 1;            // mcast-group senders per device = num_virtual_cols
    uint32_t num_groups_per_core = 0;    // groups owned by each master
    uint32_t num_forwarders = 0;         // one coalescing forwarder per
                                         // exchanged axis
    uint32_t num_chunks_per_device = 0;  // pages per device per axis
                                         // (max_rounds == 1)
    uint32_t stick_bytes = 0;            // per-master, 64 B-aligned
    uint32_t total_pages = 0;            // = ring_size + second_ring_size (if >
                                         // 1)
    uint32_t page_size_bytes = 0;        // = num_masters * stick_bytes
};

// Single source of truth for the stats-buffer geometry. Used by create_stats_buffer (host
// allocation), compute_output_specs, validate, and the program factory so they cannot drift.
DitFusedDistributedGroupnormSizing gn_make_sizing(
    uint32_t num_groups, uint32_t ring_size, uint32_t channels, uint32_t grid_x, uint32_t second_ring_size = 1);

DitFusedDistributedGroupnormSizing compute_sizing(const DitFusedDistributedGroupnormParams& args, const Tensor& input);

tt::tt_metal::TensorSpec make_stats_tensor_spec(const DitFusedDistributedGroupnormSizing& sizing);

}  // namespace ttnn::experimental::prim
