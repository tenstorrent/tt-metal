// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/operations/experimental/ccl/strided_all_gather_minimal_matmul_async/device/strided_all_gather_minimal_matmul_async_op.hpp"

/* All Gather Matmul fusion includes */
#include "ttnn/operations/experimental/ccl/strided_all_gather_async/device/strided_all_gather_async_op.hpp"
#include "ttnn/operations/experimental/minimal_matmul/device/minimal_matmul_device_operation.hpp"
#include "ttnn/device_operation_detail.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"

using matmul_device_operation_t = ttnn::experimental::prim::MinimalMatmulDeviceOperation;

namespace ttnn::experimental::prim {
void StridedAllGatherMinimalMatmulAsync::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    TT_FATAL(
        attributes.strided_all_gather_async_struct.dim == 3,
        "StridedAllGatherMinimalMatmulAsync requires dim=3 for the AllGather operations.");
    TT_FATAL(
        tensor_args.input_tensor.padded_shape()[0] == 1 && tensor_args.input_tensor.padded_shape()[1] == 1,
        "StridedAllGatherMinimalMatmulAsync requires input tensor to have batch size of 1.");

    TT_FATAL(
        attributes.gather_in1 || !attributes.transpose_b,
        "StridedAllGatherMinimalMatmulAsync transpose_b needs gather_in1");
    if (attributes.gather_in1) {
        const auto& in1 = tensor_args.input_tensor;
        const auto& in0 = tensor_args.weight_tensor;
        const auto& config = attributes.matmul_struct.config.value();
        TT_FATAL(
            !tensor_args.bias.has_value() && !tensor_args.fused_ternary_input_a.has_value() &&
                !attributes.matmul_struct.fused_ternary_scalar.has_value() && !attributes.matmul_struct.fuse_swiglu &&
                !attributes.matmul_struct.fused_activation.has_value() && attributes.matmul_struct.chunks == 1,
            "StridedAllGatherMinimalMatmulAsync gather_in1 does not support a bias, addcmul, SwiGLU, an activation or "
            "chunks.");
        TT_FATAL(
            attributes.read_local_slice_from_input,
            "StridedAllGatherMinimalMatmulAsync gather_in1 requires read_local_slice_from_input.");
        // With gather_in1 the tile multiply needs at least as many columns as rows, or a single column.
        TT_FATAL(
            config.subblock_h >= config.subblock_w || config.subblock_h == 1,
            "StridedAllGatherMinimalMatmulAsync gather_in1 requires subblock_h ({}) >= subblock_w ({}), or "
            "subblock_h == 1",
            config.subblock_h,
            config.subblock_w);
        TT_FATAL(
            in0.padded_shape()[0] == 1 && in0.padded_shape()[1] == 1,
            "StridedAllGatherMinimalMatmulAsync gather_in1 requires in0 to have batch size of 1.");
        const uint32_t K_per_device = in1.logical_shape()[strided_agmm_shards_are_rows(attributes) ? 2 : 3];
        const uint32_t K = K_per_device * attributes.strided_all_gather_async_struct.ring_size;
        // The shards are gathered tile by tile, so one that ends inside a tile would leave padding inside K.
        TT_FATAL(
            K_per_device % tt::constants::TILE_WIDTH == 0,
            "StridedAllGatherMinimalMatmulAsync gather_in1 requires K per device ({}) to be a multiple of {}",
            K_per_device,
            tt::constants::TILE_WIDTH);
        // The gather splits K blocks between at most two neighbouring devices.
        TT_FATAL(
            config.K_block_size <= K_per_device / tt::constants::TILE_WIDTH,
            "StridedAllGatherMinimalMatmulAsync gather_in1 requires K_block_size ({}) <= K tiles per device ({})",
            config.K_block_size,
            K_per_device / tt::constants::TILE_WIDTH);
        TT_FATAL(
            in0.logical_shape()[3] == K,
            "StridedAllGatherMinimalMatmulAsync gather_in1 inner dimensions must match, got K={} and {}",
            in0.logical_shape()[3],
            K);
        if (tensor_args.persistent_output_buffer.has_value()) {
            const auto& buffer = tensor_args.persistent_output_buffer.value();
            const auto expected = compute_output_specs(attributes, tensor_args).front().padded_shape();
            TT_FATAL(
                buffer.padded_shape() == expected && buffer.dtype() == in1.dtype() &&
                    buffer.layout() == tt::tt_metal::Layout::TILE,
                "StridedAllGatherMinimalMatmulAsync gather_in1 persistent_output_buffer must be a TILE tensor of "
                "in1's dtype and shape {} ([N, K]), got {} {}",
                expected,
                buffer.dtype(),
                buffer.padded_shape());
        }
    }
    TT_FATAL(
        tensor_args.fused_ternary_input_a.has_value() == tensor_args.fused_ternary_input_b.has_value(),
        "StridedAllGatherMinimalMatmulAsync fused addcmul requires both ternary inputs (a and b) or neither.");
    if (attributes.matmul_struct.config.has_value()) {
        const auto& config = attributes.matmul_struct.config.value();
        TT_FATAL(
            config.M_block_size > 0 && config.K_block_size > 0 && config.N_block_size > 0,
            "StridedAllGatherMinimalMatmulAsync requires block sizes > 0");
        TT_FATAL(
            config.subblock_h > 0 && config.subblock_w > 0,
            "StridedAllGatherMinimalMatmulAsync requires subblock sizes > 0");
        TT_FATAL(
            config.compute_with_storage_grid_size.x > 0 && config.compute_with_storage_grid_size.y > 0,
            "StridedAllGatherMinimalMatmulAsync requires a non-empty compute grid");
    }
    // MinimalMatmulConfig::transpose_core_grid pins minimal_matmul's grid
    // orientation; this op does not read it, so refuse it rather than silently
    // run the other orientation.
    TT_FATAL(
        !(attributes.matmul_struct.config.has_value() &&
          attributes.matmul_struct.config->transpose_core_grid.has_value()),
        "StridedAllGatherMinimalMatmulAsync chooses its own grid orientation, so the config must not set "
        "transpose_core_grid");

    // SwiGLU packs gate/up tile-pairs along the weight's N, so the weight width must be an even
    // number of tiles; each pair collapses to one output tile. Restated here because this op does
    // not route through MinimalMatmulDeviceOperation::validate_*.
    if (attributes.matmul_struct.fuse_swiglu) {
        TT_FATAL(
            !attributes.matmul_struct.fused_activation.has_value(),
            "StridedAllGatherMinimalMatmulAsync cannot combine fuse_swiglu with a unary fused_activation");
        TT_FATAL(
            !attributes.matmul_struct.fused_ternary_scalar.has_value() &&
                !tensor_args.fused_ternary_input_a.has_value(),
            "StridedAllGatherMinimalMatmulAsync cannot combine fuse_swiglu with fused ternary (addcmul)");
        const uint32_t N = tensor_args.weight_tensor.logical_shape()[-1];
        const int32_t chunks = attributes.matmul_struct.chunks;
        TT_FATAL(
            N % (2 * tt::constants::TILE_WIDTH) == 0,
            "StridedAllGatherMinimalMatmulAsync fuse_swiglu requires weight width N={} to be a multiple of "
            "2*TILE_WIDTH={}",
            N,
            2 * tt::constants::TILE_WIDTH);
        TT_FATAL(
            (N / chunks) % (2 * tt::constants::TILE_WIDTH) == 0,
            "StridedAllGatherMinimalMatmulAsync fuse_swiglu requires per-chunk weight width N/chunks={} to be a "
            "multiple of 2*TILE_WIDTH={}",
            N / chunks,
            2 * tt::constants::TILE_WIDTH);
    }
    if (tensor_args.fused_ternary_input_a.has_value()) {
        TT_FATAL(
            !attributes.matmul_struct.fused_activation.has_value(),
            "StridedAllGatherMinimalMatmulAsync cannot combine fused_activation with ternary (addcmul) inputs.");

        // Matmul output is [.., M, N]
        auto mm_specs = matmul_device_operation_t::compute_output_specs(
            attributes.matmul_struct, {tensor_args.input_tensor, tensor_args.weight_tensor});
        const auto& mm_logical = mm_specs[0].logical_shape();
        const uint32_t M = mm_logical[-2];
        const uint32_t N = mm_logical[-1];

        const auto& ternary_a = tensor_args.fused_ternary_input_a.value();
        const auto& ternary_b = tensor_args.fused_ternary_input_b.value();
        TT_FATAL(
            ternary_a.layout() == tt::tt_metal::Layout::TILE && ternary_b.layout() == tt::tt_metal::Layout::TILE,
            "StridedAllGatherMinimalMatmulAsync ternary inputs must be TILE layout.");
        const auto& a_logical = ternary_a.logical_shape();
        const auto& b_logical = ternary_b.logical_shape();
        TT_FATAL(
            a_logical[-2] == M && a_logical[-1] == N,
            "fused_ternary_input_a shape must match matmul output [M={}, N={}], got [{}, {}].",
            M,
            N,
            a_logical[-2],
            a_logical[-1]);
        TT_FATAL(
            (b_logical[-2] == 1 || b_logical[-2] == M) && b_logical[-1] == N,
            "fused_ternary_input_b shape must be [1, N={}] (broadcast) or [M={}, N={}] (full), got [{}, {}].",
            N,
            M,
            N,
            b_logical[-2],
            b_logical[-1]);
    }
}

StridedAllGatherMinimalMatmulAsync::spec_return_value_t StridedAllGatherMinimalMatmulAsync::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // All Gather shape
    tt::tt_metal::TensorSpec strided_all_gather_output_shape = StridedAllGatherAsync::compute_output_specs(
        attributes.strided_all_gather_async_struct, StridedAllGatherAsyncInputs{tensor_args.input_tensor});

    if (attributes.gather_in1) {
        const auto& in0 = tensor_args.weight_tensor;
        // The gather buffer has the layout the program gathers, [N, K]: with in1 held as [K / n, N], its transpose.
        ttnn::Shape gather_shape(tensor_args.input_tensor.logical_shape());
        if (strided_agmm_shards_are_rows(attributes)) {
            std::swap(gather_shape[-2], gather_shape[-1]);
        }
        gather_shape[-1] = gather_shape[-1] * attributes.strided_all_gather_async_struct.ring_size;
        // in0 @ gathered(in1): in0's shape with in1's N, the gather buffer's rows, as its last dim.
        ttnn::Shape output_shape(in0.logical_shape());
        output_shape[-1] = gather_shape[-2];
        return {
            tt::tt_metal::TensorSpec(gather_shape, strided_all_gather_output_shape.tensor_layout()),
            tt::tt_metal::TensorSpec(
                output_shape,
                tt::tt_metal::TensorLayout(
                    attributes.matmul_struct.output_dtype.value_or(in0.dtype()),
                    tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
                    attributes.matmul_struct.output_mem_config.value_or(in0.memory_config())))};
    }

    // Matmul specs: one per output chunk (chunks == 1 by default). They split N by chunks, and run before validate.
    TT_FATAL(
        attributes.matmul_struct.chunks >= 1,
        "StridedAllGatherMinimalMatmulAsync requires chunks >= 1, got chunks={}",
        attributes.matmul_struct.chunks);
    auto minimal_matmul_output_specs_vec = matmul_device_operation_t::compute_output_specs(
        attributes.matmul_struct, {tensor_args.input_tensor, tensor_args.weight_tensor});

    spec_return_value_t specs;
    specs.reserve(1 + minimal_matmul_output_specs_vec.size());
    specs.push_back(strided_all_gather_output_shape);
    for (auto& spec : minimal_matmul_output_specs_vec) {
        specs.push_back(spec);
    }
    return specs;
}

StridedAllGatherMinimalMatmulAsync::tensor_return_value_t StridedAllGatherMinimalMatmulAsync::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    if (attributes.gather_in1) {
        const auto specs = compute_output_specs(attributes, tensor_args);
        auto* device = tensor_args.input_tensor.device();
        return {
            tensor_args.persistent_output_buffer.has_value() ? tensor_args.persistent_output_buffer.value()
                                                             : create_device_tensor(specs[0], device),
            create_device_tensor(specs[1], device)};
    }

    // All Gather output tensor
    ttnn::Tensor strided_all_gather_output_tensor = StridedAllGatherAsync::create_output_tensors(
        attributes.strided_all_gather_async_struct,
        StridedAllGatherAsyncInputs{tensor_args.input_tensor, tensor_args.persistent_output_buffer});

    // Matmul outputs: one per chunk (chunks == 1 by default), appended after the all-gather output. The matmul
    // allocator splits N by chunks before validate runs.
    TT_FATAL(
        attributes.matmul_struct.chunks >= 1,
        "StridedAllGatherMinimalMatmulAsync requires chunks >= 1, got chunks={}",
        attributes.matmul_struct.chunks);
    auto minimal_matmul_output_tensors_vec = matmul_device_operation_t::create_output_tensors(
        attributes.matmul_struct, {strided_all_gather_output_tensor, tensor_args.weight_tensor});

    tensor_return_value_t outputs;
    outputs.reserve(1 + minimal_matmul_output_tensors_vec.size());
    outputs.push_back(strided_all_gather_output_tensor);
    for (auto& t : minimal_matmul_output_tensors_vec) {
        outputs.push_back(t);
    }
    return outputs;
}

tt::tt_metal::operation::Hash StridedAllGatherMinimalMatmulAsync::compute_program_hash(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // The all-gather `semaphore` is not hashed: its addresses are re-applied by
    // StridedAllGatherMinimalMatmulAsyncProgramFactory::override_runtime_arguments. matmul_struct is hashed whole,
    // so fused_ternary_scalar is part of the program structure.
    const auto& ag_attributes = attributes.strided_all_gather_async_struct;
    return tt::tt_metal::operation::hash_operation<StridedAllGatherMinimalMatmulAsync>(
        ag_attributes.dim,
        ag_attributes.num_links,
        ag_attributes.ring_size,
        ag_attributes.output_mem_config,
        ag_attributes.topology,
        ag_attributes.cluster_axis,
        ag_attributes.num_workers_per_link,
        ag_attributes.num_buffers_per_channel,
        ag_attributes.mm_cores_y,
        ag_attributes.mm_block_ht,
        ag_attributes.mm_block_wt,
        attributes.matmul_struct,
        attributes.all_gather_core_grid_offset,
        attributes.read_local_slice_from_input,
        attributes.mm_signal_aggregator_mode,
        attributes.gather_in1,
        attributes.transpose_b,
        tensor_args);
}

std::vector<tt::tt_metal::TensorTopology> StridedAllGatherMinimalMatmulAsync::compute_output_topologies(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    using tt::tt_metal::TensorTopology;
    // [0] the all_gather output, StridedAllGatherAsync's label over the attributes and inputs it is created from (the
    // input's own label when there is no honest gather label); then the minimal matmul's `chunks` outputs, as
    // compute_output_specs adds them. Every chunk is a column slice of the same matmul of the gathered activation by
    // the weight, so each takes the union label of {gathered activation, weight, bias, the fused addcmul's two ternary
    // operands when present}, as launch() would give a plain matmul: the addcmul, fused_ternary_input_a + scalar *
    // matmul * fused_ternary_input_b, is elementwise on the result, so a ternary operand sharded on an axis the result
    // replicates makes the chunk Shard there.
    // in1 as stored is gathered along its dim 2, not the program's dim 3.
    const auto gathered =
        strided_agmm_shards_are_rows(attributes)
            ? std::vector<TensorTopology>{ttnn::operations::ccl::common::all_gather_output_topology(
                                              tensor_args.input_tensor,
                                              attributes.strided_all_gather_async_struct.cluster_axis,
                                              2)
                                              .value_or(tensor_args.input_tensor.tensor_topology())}
            : StridedAllGatherAsync::compute_output_topologies(
                  attributes.strided_all_gather_async_struct,
                  StridedAllGatherAsyncInputs{tensor_args.input_tensor, tensor_args.persistent_output_buffer});
    // With gather_in1 the gathered operand is in1. A Shard of its N (its rows when it is held as its transpose) is a
    // Shard of the result's last dim, numbered in the result's rank, and of the rows of the gather buffer, [N, K].
    std::optional<TensorTopology> in1_in_result;
    std::optional<TensorTopology> in1_in_buffer;
    if (attributes.gather_in1) {
        const auto in1_rank = static_cast<uint32_t>(tensor_args.input_tensor.logical_shape().rank());
        const uint32_t in1_n_dim = in1_rank - (attributes.transpose_b ? 2 : 1);
        const auto with_n_at = [&](int dim) {
            auto placements = gathered.front().placements();
            for (auto& placement : placements) {
                if (ttnn::operations::ccl::common::placement_shards_tensor_dim(placement, in1_n_dim, in1_rank)) {
                    placement = tt::tt_metal::distributed::MeshMapperConfig::Shard{dim};
                }
            }
            return TensorTopology(
                gathered.front().distribution_shape(), std::move(placements), gathered.front().mesh_coords());
        };
        in1_in_result = with_n_at(static_cast<int>(tensor_args.weight_tensor.logical_shape().rank()) - 1);
        in1_in_buffer = with_n_at(static_cast<int>(in1_rank) - 2);
    }

    std::vector<std::reference_wrapper<const TensorTopology>> operands{
        std::cref(in1_in_result ? *in1_in_result : gathered.front()),
        std::cref(tensor_args.weight_tensor.tensor_topology())};
    if (tensor_args.bias.has_value()) {
        operands.emplace_back(tensor_args.bias->tensor_topology());
    }
    if (tensor_args.fused_ternary_input_a.has_value() && tensor_args.fused_ternary_input_b.has_value()) {
        operands.emplace_back(tensor_args.fused_ternary_input_a->tensor_topology());
        operands.emplace_back(tensor_args.fused_ternary_input_b->tensor_topology());
    }
    const TensorTopology matmul_topology = ttnn::operations::ccl::common::union_topology(
        operands, tensor_args.input_tensor.tensor_topology().mesh_coords());

    const auto num_chunks = static_cast<size_t>(std::max(attributes.matmul_struct.chunks, 0));
    std::vector<TensorTopology> topologies;
    topologies.reserve(1 + num_chunks);
    topologies.push_back(in1_in_buffer ? *in1_in_buffer : gathered.front());
    // gather_in1 has one output (compute_output_specs), validation then rejects chunks with its own message.
    topologies.insert(topologies.end(), attributes.gather_in1 ? 1 : num_chunks, matmul_topology);
    return topologies;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<Tensor> strided_all_gather_minimal_matmul_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const std::optional<ttnn::Tensor>& persistent_output_buffer,
    const uint32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const CoreCoord strided_all_gather_core_grid_offset,
    const uint32_t num_links,
    const std::optional<MemoryConfig>& memory_config_ag,
    const ttnn::ccl::Topology topology,
    std::optional<uint32_t> cluster_axis,
    const std::optional<const Tensor>& bias,
    const std::optional<MemoryConfig>& memory_config_mm,
    std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation,
    std::optional<const ttnn::experimental::prim::MinimalMatmulConfig> config,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    std::optional<bool> read_local_slice_from_input,
    const std::optional<const Tensor>& fused_ternary_input_a,
    const std::optional<const Tensor>& fused_ternary_input_b,
    std::optional<float> fused_ternary_scalar,
    int32_t chunks,
    ttnn::experimental::prim::MMSignalAggregatorMode mm_signal_aggregator_mode,
    bool fuse_swiglu,
    bool gather_in1,
    bool transpose_b) {
    using OperationType = ttnn::experimental::prim::StridedAllGatherMinimalMatmulAsync;
    // With gather_in1 the op gathers the caller's weight_tensor (in1) and reads its input_tensor (in0) from the device.
    const ttnn::Tensor& gathered_tensor = gather_in1 ? weight_tensor : input_tensor;
    const ttnn::Tensor& local_tensor = gather_in1 ? input_tensor : weight_tensor;

    // addcmul uses value=1 (torch default) when ternary inputs are given without an explicit scalar
    if (fused_ternary_input_a.has_value() && !fused_ternary_scalar.has_value()) {
        fused_ternary_scalar = 1.0f;
    }

    std::vector<std::optional<const Tensor>> optional_input_tensors = {};
    if (bias.has_value()) {
        optional_input_tensors.push_back(bias);
    } else {
        optional_input_tensors.push_back(std::nullopt);
    }

    /* AllGather setup */
    uint32_t num_devices = ::ttnn::ccl::get_topological_dimension(gathered_tensor, cluster_axis);
    ttnn::experimental::prim::StridedAllGatherAsyncParams strided_all_gather_async_struct =
        ttnn::experimental::prim::StridedAllGatherAsyncParams(
            dim,
            num_links,
            num_devices,
            memory_config_ag.value_or(gathered_tensor.memory_config()),
            topology,
            multi_device_global_semaphore,
            cluster_axis,
            num_workers_per_link,
            num_buffers_per_channel,
            config->compute_with_storage_grid_size.y,
            config->M_block_size,
            config->K_block_size);

    /* Matmul setup */
    auto matmul_struct = decltype(ttnn::experimental::prim::StridedAllGatherMinimalMatmulAsyncParams::matmul_struct){
        .config = config,
        .fused_activation = std::move(fused_activation),
        .output_mem_config = memory_config_mm,
        .fused_ternary_scalar = fused_ternary_scalar,
        .compute_kernel_config = compute_kernel_config.value(),
        .chunks = chunks,
        .fuse_swiglu = fuse_swiglu};
    ttnn::experimental::prim::StridedAllGatherAsync ag_op{};

    bool read_local_from_input = read_local_slice_from_input.value_or(false);

    auto operation_attributes = OperationType::operation_attributes_t{
        strided_all_gather_async_struct,
        matmul_struct,
        strided_all_gather_core_grid_offset,
        read_local_from_input,
        ag_op,
        mm_signal_aggregator_mode,
        gather_in1,
        transpose_b};
    auto tensor_args = OperationType::tensor_args_t{
        gathered_tensor, local_tensor, persistent_output_buffer, bias, fused_ternary_input_a, fused_ternary_input_b};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
