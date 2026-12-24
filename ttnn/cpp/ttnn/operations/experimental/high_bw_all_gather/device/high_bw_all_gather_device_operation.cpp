// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "high_bw_all_gather_device_operation.hpp"
#include "high_bw_all_gather_device_operation_types.hpp"
#include "ttnn/operations/ccl/shared_with_host/snake_ring.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"

#include <algorithm>

namespace ttnn::operations::experimental::high_bw_all_gather {

namespace CMAKE_UNIQUE_NAMESPACE {

void validate_external_semaphores(const HighBwAllGatherParams& args, const Tensor& input_tensor) {
    const bool has_ready = args.ready_semaphore.has_value();
    const bool has_data_valid = args.data_valid_semaphore.has_value();
    TT_FATAL(
        has_ready == has_data_valid,
        "high_bw_all_gather ready_semaphore and data_valid_semaphore must be supplied together or both omitted");
    if (!has_ready) {
        return;
    }

    const auto& ready = args.ready_semaphore.value();
    const auto& data_valid = args.data_valid_semaphore.value();
    TT_FATAL(
        ready.address() != data_valid.address(),
        "high_bw_all_gather ready_semaphore and data_valid_semaphore must be distinct");

    auto* mesh_device = input_tensor.device();
    TT_FATAL(
        ready.device() == mesh_device && data_valid.device() == mesh_device,
        "high_bw_all_gather external semaphores must be created on the input tensor's mesh device");

    // attribute_values() is a temporary tuple; copy the metadata before inspecting it.
    const auto ready_attributes = ready.attribute_values();
    const auto data_valid_attributes = data_valid.attribute_values();
    const auto ready_buffer_type = std::get<1>(ready_attributes);
    const auto data_valid_buffer_type = std::get<1>(data_valid_attributes);
    const bool has_l1_small = mesh_device->allocator()->get_bank_size(BufferType::L1_SMALL) > 0;
    const auto expected_buffer_type = has_l1_small ? BufferType::L1_SMALL : BufferType::L1;
    TT_FATAL(
        ready_buffer_type == expected_buffer_type && data_valid_buffer_type == expected_buffer_type,
        "high_bw_all_gather external semaphores must use buffer type {}, got ready={} and data_valid={}",
        expected_buffer_type,
        ready_buffer_type,
        data_valid_buffer_type);
}

tt::tt_metal::TensorTopology derive_output_topology(
    const Tensor& input_tensor, const std::optional<uint32_t>& cluster_axis, uint32_t gather_dim) {
    const auto& input_topology = input_tensor.tensor_topology();
    if (cluster_axis.has_value()) {
        // The same rule as all_gather: only the participating mesh axis becomes replicated, and another
        // mesh axis that independently shards the same tensor dimension stays sharded. The shared helper
        // first expands a collapsed 1-D label -- e.g. mesh_partition's output when both mesh axes now
        // shard one dimension -- to one placement per mesh axis. When no label describes the result
        // (nullopt, already reported) the output keeps the input's label, as all_gather does.
        return ttnn::operations::ccl::common::all_gather_output_topology(
                   input_tensor, cluster_axis, static_cast<int32_t>(gather_dim))
            .value_or(input_topology);
    }
    // A full-mesh ring consumes every shard placement of the gather dimension.
    auto output_placements = input_topology.placements();
    const uint32_t rank = input_tensor.logical_shape().rank();
    for (auto& placement : output_placements) {
        if (ttnn::operations::ccl::common::placement_shards_tensor_dim(placement, gather_dim, rank)) {
            placement = tt::tt_metal::distributed::MeshMapperConfig::Replicate{};
        }
    }
    return tt::tt_metal::TensorTopology(
        input_topology.distribution_shape(), std::move(output_placements), input_topology.mesh_coords());
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

using namespace CMAKE_UNIQUE_NAMESPACE;

ttsl::hash::hash_t HighBwAllGatherDeviceOperation::compute_program_hash(
    const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    // input_batch_index / gathered_dim_size alter only runtime page ranges and iterator strides;
    // exclude their values so changing cache slot or prefix does not recompile the program.
    // Routing is fixed for the lifetime of a cached program. Clear the program cache before
    // reconfiguring fabric routing. Include placement so a mesh reshape cannot reuse old routes.
    auto* device = tensor_args.input_tensor.device();
    std::vector<tt::tt_fabric::FabricNodeId> fabric_nodes;
    fabric_nodes.reserve(device->shape().mesh_size());
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(device->shape())) {
        fabric_nodes.push_back(device->get_fabric_node_id(coord));
    }
    return tt::tt_metal::operation::hash_operation<HighBwAllGatherDeviceOperation>(
        args.dim,
        args.output_mem_config,
        args.cluster_axis,
        args.linearized_mesh_ring,
        args.full_mesh_outer_axis,
        args.fabric_config,
        args.axis_num_devices,
        args.num_devices,
        args.num_links,
        args.packet_size,
        device->shape(),
        fabric_nodes,
        args.subdevice_id,
        args.resolved_worker_core_grid,
        args.ready_semaphore.has_value(),
        args.input_batch_index.has_value(),
        args.gathered_dim_size.has_value(),
        // Slot select via metadata changes the reader binary (it reads the page base on-device instead of
        // taking it as a runtime argument), so the PRESENCE is hashed. The value is not: it lives in a
        // tensor the kernel reads each dispatch, which is the whole point.
        tensor_args.has_batch_index_metadata(),
        // batch_slot_num_layers / batch_slot_layer_idx are deliberately NOT hashed. They are RUNTIME
        // arguments, re-patched every dispatch, so this shape-identical op keeps ONE cached program
        // across layers (that is why input_batch_index is hash-excluded too). The binding constraint is
        // the LAYER INDEX: hashing it would give one program PER LAYER, and each program allocates two
        // global semaphores -- which exhausts a tightly budgeted L1_SMALL region (GLM: 1152 B total) at
        // the second or third layer. The layer COUNT is constant per cache and would fork only per
        // distinct cache depth; it is left unhashed so one program also serves caches of different
        // depth, and so both terms share a single patch site.
        // Freezing them into a captured program is still correct: they are layer-constant, and each
        // layer is its own op instance in the captured graph. Only the per-REQUEST user id needs a tensor.
        // Same reasoning as the slot-select flag: reading the extent on-device changes the reader binary,
        // so the PRESENCE is hashed while the per-chunk value stays in the tensor. gathered_slab_global IS
        // hashed -- it is structural (chunk_local * sp), identical for every chunk and layer.
        tensor_args.has_gathered_prefix_metadata(),
        args.gathered_slab_global,
        tensor_args);
}

namespace {

// Structural checks for the trace-safe slot-select tensor. Mirrors the metadata validation on the other
// per-element-tensor ops (ring_indexer_score_dsa, topk_large_indices, update_padded_kv_cache): the value
// is read on-device, so only the container can be checked here.
void validate_batch_index_metadata(const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    if (!tensor_args.has_batch_index_metadata()) {
        return;
    }
    TT_FATAL(
        !args.input_batch_index.has_value(),
        "high_bw_all_gather: input_batch_index and input_batch_index_tensor are mutually exclusive -- pass the "
        "scalar OR the 1-element tensor, never both (the tensor is the trace-safe form)");
    const auto& meta = *tensor_args.input_batch_index_tensor;
    TT_FATAL(
        meta.storage_type() == StorageType::DEVICE,
        "high_bw_all_gather input_batch_index_tensor must be on device (the reader NoC-reads it)");
    TT_FATAL(
        meta.dtype() == DataType::UINT32,
        "high_bw_all_gather input_batch_index_tensor must be UINT32, got {}",
        meta.dtype());
    TT_FATAL(
        meta.layout() == Layout::ROW_MAJOR,
        "high_bw_all_gather input_batch_index_tensor must be ROW_MAJOR, got {}",
        meta.layout());
    TT_FATAL(
        meta.logical_volume() == 1,
        "high_bw_all_gather input_batch_index_tensor must hold exactly one element, got volume {}",
        meta.logical_volume());
    TT_FATAL(
        meta.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "high_bw_all_gather input_batch_index_tensor must be INTERLEAVED");
    // The reader bakes this buffer's TensorAccessorArgs in as COMPILE-TIME arguments while the program hash
    // records only that metadata is present, so an L1 tensor on one dispatch and a DRAM one on the next would
    // cache-hit a binary built for the other address space. Pin the placement, as indexer_score and
    // topk_large_indices do.
    TT_FATAL(
        meta.memory_config().buffer_type() == BufferType::DRAM,
        "high_bw_all_gather input_batch_index_tensor must be in DRAM");
}

// Structural checks for the trace-safe active-extent tensor.
void validate_gathered_prefix_metadata(const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    if (!tensor_args.has_gathered_prefix_metadata()) {
        TT_FATAL(
            args.gathered_slab_global == 0,
            "high_bw_all_gather gathered_slab_global is only meaningful with gathered_prefix_tensor");
        return;
    }
    TT_FATAL(
        !args.gathered_dim_size.has_value(),
        "high_bw_all_gather: gathered_dim_size and gathered_prefix_tensor are mutually exclusive -- pass the "
        "scalar extent OR the 1-element start-position tensor (the tensor is the trace-safe form)");
    TT_FATAL(
        args.gathered_slab_global > 0,
        "high_bw_all_gather gathered_prefix_tensor requires gathered_slab_global > 0 (the block-cyclic slab "
        "width in gathered-dim elements); the reader rounds the populated prefix up to whole slabs");
    TT_FATAL(
        args.gathered_slab_global % args.num_devices == 0,
        "high_bw_all_gather gathered_slab_global {} must divide evenly across {} devices",
        args.gathered_slab_global,
        args.num_devices);
    const auto& meta = *tensor_args.gathered_prefix_tensor;
    TT_FATAL(
        meta.storage_type() == StorageType::DEVICE,
        "high_bw_all_gather gathered_prefix_tensor must be on device (the reader NoC-reads it)");
    TT_FATAL(
        meta.device() == tensor_args.input_tensor.device(),
        "high_bw_all_gather gathered_prefix_tensor must be on the input's mesh (every chip reads its own copy)");
    TT_FATAL(
        meta.dtype() == DataType::UINT32,
        "high_bw_all_gather gathered_prefix_tensor must be UINT32, got {}",
        meta.dtype());
    TT_FATAL(
        meta.layout() == Layout::ROW_MAJOR,
        "high_bw_all_gather gathered_prefix_tensor must be ROW_MAJOR, got {}",
        meta.layout());
    TT_FATAL(
        meta.logical_volume() == 1,
        "high_bw_all_gather gathered_prefix_tensor must hold exactly one element, got volume {}",
        meta.logical_volume());
    TT_FATAL(
        meta.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "high_bw_all_gather gathered_prefix_tensor must be INTERLEAVED");
    // The reader bakes this buffer's TensorAccessorArgs in as COMPILE-TIME arguments while the program hash
    // records only that metadata is present, so an L1 tensor on one dispatch and a DRAM one on the next would
    // cache-hit a binary built for the other address space. Pin the placement, as indexer_score and
    // topk_large_indices do.
    TT_FATAL(
        meta.memory_config().buffer_type() == BufferType::DRAM,
        "high_bw_all_gather gathered_prefix_tensor must be in DRAM");
}

void validate_slot_extent_control_mix(const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    if (!tensor_args.has_gathered_prefix_metadata()) {
        return;
    }
    TT_FATAL(
        args.input_batch_index.value_or(0) == 0,
        "high_bw_all_gather: a non-zero scalar input_batch_index ({}) cannot be combined with "
        "gathered_prefix_tensor -- the reader derives its page range from the extent metadata and ignores the "
        "scalar slot, so this would silently gather slot 0. Pass input_batch_index_tensor instead.",
        args.input_batch_index.value_or(0));
}

// Ranks read their input while others write into the output, so the two must not share memory. Interleaved buffers
// take the same address range in every bank.
void validate_disjoint(const Tensor& source, const Tensor& destination) {
    const auto* input = source.buffer();
    const auto* output = destination.buffer();
    if (input->buffer_type() != output->buffer_type()) {
        return;
    }
    const tt::tt_metal::DeviceAddr input_begin = input->address();
    const tt::tt_metal::DeviceAddr output_begin = output->address();
    TT_FATAL(
        input_begin + input->aligned_size_per_bank() <= output_begin ||
            output_begin + output->aligned_size_per_bank() <= input_begin,
        "high_bw_all_gather tensor buffers must not overlap");
}

}  // namespace

void HighBwAllGatherDeviceOperation::validate_on_program_cache_miss(
    const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    validate_batch_index_metadata(args, tensor_args);
    validate_gathered_prefix_metadata(args, tensor_args);
    validate_slot_extent_control_mix(args, tensor_args);

    // Constraints on input tensor
    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Input tensor must to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Input tensor must be allocated in buffers on device!");
    validate_external_semaphores(args, input_tensor);

    // Constraints on other inputs (args.dim is already normalised to [0, rank))
    const int32_t rank = static_cast<int32_t>(input_tensor.logical_shape().rank());
    TT_FATAL(
        args.num_devices > 1,
        "high_bw_all_gather collective will only work for num_devices > 1, got {}",
        args.num_devices);

    // This op implements a single direct-neighbor line/ring. A full 2D mesh may
    // participate when it has been linearized into one Hamiltonian ring.
    const auto mesh_shape = input_tensor.device()->shape();
    if (args.linearized_mesh_ring) {
        TT_FATAL(
            mesh_shape.mesh_size() > 1,
            "high_bw_all_gather full-mesh path requires at least two devices; mesh={}",
            mesh_shape);
        TT_FATAL(
            ttnn::operations::ccl::common::has_row_major_mesh_coordinates(input_tensor),
            "high_bw_all_gather full-mesh ring currently requires row-major tensor mesh coordinates");
        TT_FATAL(
            ttnn::operations::ccl::common::tensor_dim_shard_factor(input_tensor, args.dim) == args.num_devices,
            "high_bw_all_gather full-mesh ring requires the input to be sharded over gather dim {} across all {} "
            "devices",
            args.dim,
            args.num_devices);
    } else {
        TT_FATAL(
            args.cluster_axis < 2 && args.cluster_axis < mesh_shape.dims() && mesh_shape[args.cluster_axis] > 1,
            "high_bw_all_gather requires cluster_axis to select a mesh axis with at least two devices; "
            "cluster_axis={}, mesh_shape={}",
            args.cluster_axis,
            mesh_shape);
        TT_FATAL(
            (args.axis_num_devices[0] > 1) != (args.axis_num_devices[1] > 1),
            "high_bw_all_gather is a one-dimensional all-gather along cluster_axis {}; it cannot gather across "
            "both mesh axes",
            args.cluster_axis);
    }

    TT_FATAL(
        input_tensor.layout() == ttnn::ROW_MAJOR_LAYOUT || input_tensor.layout() == ttnn::TILE_LAYOUT,
        "high_bw_all_gather requires row-major or tile-layout input");
    // The program moves whole pages, so every page of the output must come from one rank: a ROW_MAJOR gather along the
    // innermost dim (each rank owns part of every output row) is not supported.
    TT_FATAL(
        input_tensor.layout() != ttnn::ROW_MAJOR_LAYOUT || args.dim != rank - 1,
        "high_bw_all_gather cannot gather a ROW_MAJOR tensor along its innermost dim {} (each output page would mix "
        "ranks); gather a TILE_LAYOUT tensor or another dim",
        args.dim);
    TT_FATAL(input_tensor.buffer()->is_dram(), "high_bw_all_gather requires DRAM input");
    {
        const auto& output_tensor = tensor_args.output_tensor;

        TT_FATAL(output_tensor.storage_type() == StorageType::DEVICE, "Output tensor must be on device!");
        TT_FATAL(output_tensor.is_allocated(), "Output tensor must be allocated in buffers on device!");
        validate_disjoint(tensor_args.input_tensor, tensor_args.output_tensor);
        TT_FATAL(
            output_tensor.layout() == input_tensor.layout(),
            "Output tensor layout {} should be same as input tensor layout {}",
            output_tensor.layout(),
            input_tensor.layout());
        TT_FATAL(
            output_tensor.dtype() == input_tensor.dtype(),
            "Output tensor dtype {} should be same as input tensor dtype {}",
            output_tensor.dtype(),
            input_tensor.dtype());
        TT_FATAL(
            output_tensor.tensor_spec().page_config() == input_tensor.tensor_spec().page_config(),
            "Output tensor page config {} should be same as input tensor page config {}",
            output_tensor.tensor_spec().page_config(),
            input_tensor.tensor_spec().page_config());

        // Check the output tensor size
        auto output_shape = output_tensor.padded_shape();
        auto input_padded_shape = input_tensor.padded_shape();
        auto expected_output_shape = input_padded_shape;
        expected_output_shape[args.dim] = input_padded_shape[args.dim] * args.num_devices;
        TT_FATAL(
            output_shape.size() == input_padded_shape.size(),
            "Output tensor shape should have same number of dimensions as input tensor but has {}",
            output_shape.size());
        // The scalar and metadata slot-select paths share every STRUCTURAL constraint (they address the
        // same contiguous [1, ...] slot); only the value bound differs, since the metadata value is not
        // known host-side.
        if (args.input_batch_index.has_value() || tensor_args.has_batch_index_metadata()) {
            TT_FATAL(args.dim != 0, "high_bw_all_gather input_batch_index cannot be used when gathering dim 0");
            if (args.input_batch_index.has_value()) {
                TT_FATAL(
                    *args.input_batch_index < input_padded_shape[0],
                    "high_bw_all_gather input_batch_index {} must be < input batch {}",
                    *args.input_batch_index,
                    input_padded_shape[0]);
            } else {
                // Metadata path: the kernel recomposes user_id * num_layers + layer_idx, so bound what
                // the host CAN see. The user id itself is only known on-device; the caller is responsible
                // for keeping it < num_users, exactly as it is for the scalar form.
                TT_FATAL(
                    args.batch_slot_layer_idx < args.batch_slot_num_layers,
                    "high_bw_all_gather batch_slot_layer_idx {} must be < batch_slot_num_layers {}",
                    args.batch_slot_layer_idx,
                    args.batch_slot_num_layers);
                TT_FATAL(
                    args.batch_slot_num_layers <= input_padded_shape[0] &&
                        input_padded_shape[0] % args.batch_slot_num_layers == 0,
                    "high_bw_all_gather batch_slot_num_layers {} must divide the input batch {} (the cache batch "
                    "dim is user-major: num_users * num_layers)",
                    args.batch_slot_num_layers,
                    input_padded_shape[0]);
            }
            TT_FATAL(
                output_shape[0] == 1,
                "high_bw_all_gather selected-batch output must have batch 1, got {}",
                output_shape[0]);
            // The selected cache-slot path intentionally addresses one contiguous [1, ...] tensor.
            // Supporting arbitrary leading dimensions would make the selected page range discontinuous.
            for (int32_t i = 1; i < args.dim; ++i) {
                TT_FATAL(
                    input_padded_shape[i] == 1 && output_shape[i] == 1,
                    "high_bw_all_gather selected-batch path requires singleton dimensions between batch and dim; "
                    "input shape {}, output shape {}, dim {}",
                    input_padded_shape,
                    output_shape,
                    args.dim);
            }
            expected_output_shape[0] = 1;
        }
        // A bounded output: fewer rows than the worst case along dim, the same rows for every rank (rank r's at
        // r * output_shape[dim] / num_devices). Only a partial gather can fit it: the host extent, or the on-device
        // one, which the kernels clip to each rank's rows.
        const uint32_t output_dim_size = output_shape[args.dim];
        if (tensor_args.window_metadata) {
            expected_output_shape[args.dim] = output_shape[args.dim];
        }
        auto bounded_output_shape = expected_output_shape;
        bounded_output_shape[args.dim] = output_dim_size;
        TT_FATAL(
            output_shape == bounded_output_shape && output_dim_size > 0 &&
                output_dim_size <= expected_output_shape[args.dim] && output_dim_size % args.num_devices == 0,
            "Output tensor shape must be the worst-case gathered shape {}, or that with fewer rows along dim {} split "
            "evenly over {} devices; got {}",
            expected_output_shape,
            args.dim,
            args.num_devices,
            output_shape);
        if (output_dim_size < expected_output_shape[args.dim]) {
            TT_FATAL(
                args.gathered_dim_size.has_value() || tensor_args.has_gathered_prefix_metadata(),
                "high_bw_all_gather: an output of {} of the {} gathered rows needs a partial gather "
                "(gathered_dim_size or gathered_prefix_tensor)",
                output_dim_size,
                expected_output_shape[args.dim]);
            TT_FATAL(
                !tensor_args.has_gathered_prefix_metadata() || output_dim_size % args.gathered_slab_global == 0,
                "high_bw_all_gather: a bounded output of {} rows must hold whole KV slabs of {}",
                output_dim_size,
                args.gathered_slab_global);
        }

        if (args.gathered_dim_size.has_value()) {
            const uint32_t gathered_dim_size = *args.gathered_dim_size;
            TT_FATAL(
                gathered_dim_size > 0 && gathered_dim_size <= output_dim_size,
                "high_bw_all_gather gathered_dim_size {} must be in (0, {}]",
                gathered_dim_size,
                output_dim_size);
            TT_FATAL(
                gathered_dim_size % args.num_devices == 0,
                "high_bw_all_gather gathered_dim_size {} must divide evenly across {} devices",
                gathered_dim_size,
                args.num_devices);
        }
    }

    TT_FATAL(
        args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED &&
            args.output_mem_config.buffer_type() == BufferType::DRAM,
        "high_bw_all_gather requires interleaved DRAM output");
}

void HighBwAllGatherDeviceOperation::validate_on_program_cache_hit(
    const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    // The slot/prefix values are deliberately hash-excluded. Recheck only their cheap dynamic
    // bounds here; all tensor/layout/fabric structure belongs to the program key and was proven on
    // the miss path. This keeps a serving-loop cache hit to scalar validation plus direct RT-arg writes.
    if (args.linearized_mesh_ring) {
        TT_FATAL(
            ttnn::operations::ccl::common::has_row_major_mesh_coordinates(tensor_args.input_tensor),
            "high_bw_all_gather full-mesh ring currently requires row-major tensor mesh coordinates");
    }
    const auto& input_shape = tensor_args.input_tensor.padded_shape();
    validate_external_semaphores(args, tensor_args.input_tensor);
    const auto& output_tensor = tensor_args.output_tensor;
    TT_FATAL(output_tensor.is_allocated(), "Output tensor must be allocated in buffers on device!");
    validate_slot_extent_control_mix(args, tensor_args);
    validate_disjoint(tensor_args.input_tensor, tensor_args.output_tensor);
    // (the program key holds the prefix tensor's shape, not its mesh: a sibling mesh's tensor would hit)
    TT_FATAL(
        !tensor_args.has_gathered_prefix_metadata() ||
            tensor_args.gathered_prefix_tensor->device() == tensor_args.input_tensor.device(),
        "high_bw_all_gather gathered_prefix_tensor must be on the input's mesh (every chip reads its own copy)");
    if (args.input_batch_index.has_value()) {
        TT_FATAL(args.dim != 0, "high_bw_all_gather input_batch_index cannot be used when gathering dim 0");
        TT_FATAL(
            *args.input_batch_index < input_shape[0],
            "high_bw_all_gather input_batch_index {} must be < input batch {}",
            *args.input_batch_index,
            input_shape[0]);
    }
    if (tensor_args.has_batch_index_metadata()) {
        TT_FATAL(
            args.batch_slot_layer_idx < args.batch_slot_num_layers,
            "high_bw_all_gather batch_slot_layer_idx {} must be < batch_slot_num_layers {}",
            args.batch_slot_layer_idx,
            args.batch_slot_num_layers);
        TT_FATAL(
            args.batch_slot_num_layers <= input_shape[0] && input_shape[0] % args.batch_slot_num_layers == 0,
            "high_bw_all_gather batch_slot_num_layers {} must divide the input batch {} (the cache batch dim is "
            "user-major: num_users * num_layers)",
            args.batch_slot_num_layers,
            input_shape[0]);
    }
    if (args.gathered_dim_size.has_value()) {
        const uint32_t max_gathered = output_tensor.padded_shape()[args.dim];
        TT_FATAL(
            *args.gathered_dim_size > 0 && *args.gathered_dim_size <= max_gathered &&
                *args.gathered_dim_size % args.num_devices == 0,
            "high_bw_all_gather gathered_dim_size {} must be in (0, {}] and divide evenly across {} devices",
            *args.gathered_dim_size,
            max_gathered,
            args.num_devices);
    }
}

HighBwAllGatherDeviceOperation::spec_return_value_t HighBwAllGatherDeviceOperation::compute_output_specs(
    const HighBwAllGatherParams&, const HighBwAllGatherInputs& tensor_args) {
    // This op always writes the caller-provided persistent tensor.  In selected-batch mode its
    // batch dimension is intentionally smaller than the source cache, so its own spec—not one
    // re-derived from the input—is the authoritative output contract.
    return tensor_args.output_tensor.tensor_spec();
}

HighBwAllGatherDeviceOperation::topology_return_value_t HighBwAllGatherDeviceOperation::compute_output_topologies(
    const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args) {
    return {derive_output_topology(
        tensor_args.input_tensor,
        args.linearized_mesh_ring ? std::nullopt : std::optional<uint32_t>{args.cluster_axis},
        args.dim)};
}

HighBwAllGatherDeviceOperation::tensor_return_value_t HighBwAllGatherDeviceOperation::create_output_tensors(
    const HighBwAllGatherParams&, const HighBwAllGatherInputs& tensor_args) {
    return tensor_args.output_tensor;
}

HighBwAllGatherDeviceOperation::program_factory_t HighBwAllGatherDeviceOperation::select_program_factory(
    const HighBwAllGatherParams&, const HighBwAllGatherInputs&) {
    return program_factory_t{HighBwAllGatherFabricFactory{}};
}

std::tuple<HighBwAllGatherParams, HighBwAllGatherInputs> high_bw_all_gather_build_operation_args(
    const Tensor& input_tensor,
    const ttnn::Tensor& output_tensor,
    int32_t dim,
    std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id,
    const std::optional<CoreRangeSet>& sub_core_grid,
    std::optional<uint32_t> num_links,
    std::optional<uint32_t> input_batch_index,
    std::optional<uint32_t> gathered_dim_size,
    const std::optional<Tensor>& input_batch_index_tensor,
    uint32_t batch_slot_num_layers,
    uint32_t batch_slot_layer_idx,
    const std::optional<Tensor>& gathered_prefix_tensor,
    uint32_t gathered_slab_global,
    const std::optional<GlobalSemaphore>& ready_semaphore,
    const std::optional<GlobalSemaphore>& data_valid_semaphore,
    uint32_t full_mesh_outer_axis) {
    // Query the machine and Fabric setup info.
    // This info is also effectively part of CCL args and hence should be in the program-cache hash,
    // so we include it in HighBwAllGatherParams.
    auto* mesh_device = input_tensor.device();
    TT_FATAL(mesh_device != nullptr, "Input tensor should be on device for high_bw_all_gather operation");
    const auto mesh_shape = mesh_device->shape();
    TT_FATAL(
        mesh_shape.dims() == 2, "high_bw_all_gather requires a two-dimensional device mesh shape, got {}", mesh_shape);
    const bool linearized_mesh_ring = !cluster_axis.has_value();
    TT_FATAL(
        full_mesh_outer_axis < 2 && (linearized_mesh_ring || full_mesh_outer_axis == 0),
        "high_bw_all_gather full_mesh_outer_axis must be 0 or 1, and only applies when cluster_axis is None; "
        "got full_mesh_outer_axis={} with cluster_axis={}",
        full_mesh_outer_axis,
        cluster_axis);
    if (cluster_axis.has_value()) {
        TT_FATAL(
            *cluster_axis < 2 && *cluster_axis < mesh_shape.dims(),
            "high_bw_all_gather cluster_axis must be 0, 1, or None; got {} for mesh shape {}",
            *cluster_axis,
            mesh_shape);
        TT_FATAL(
            mesh_shape[*cluster_axis] > 1,
            "high_bw_all_gather cluster_axis {} selects a singleton mesh axis in mesh shape {}",
            *cluster_axis,
            mesh_shape);
    } else {
        // The route is not resolved yet, so more than one device is all that can be asserted here.
        TT_FATAL(
            mesh_shape.mesh_size() > 1,
            "high_bw_all_gather cluster_axis=None requires a mesh with more than one device, got {}",
            mesh_shape);
    }
    TT_FATAL(
        output_tensor.device() == mesh_device,
        "high_bw_all_gather input and output tensors must be on the same mesh device");

    const auto fabric_config = tt::tt_fabric::GetFabricConfig(*mesh_device);
    TT_FATAL(
        !linearized_mesh_ring || tt::tt_fabric::is_2d_fabric_config(fabric_config),
        "high_bw_all_gather cluster_axis=None requires a 2D fabric config (FABRIC_2D or "
        "FABRIC_2D_TORUS_X/Y/XY), got {}",
        fabric_config);
    // Resolve physical wiring only when creating a workload. Mesh shape, fabric configuration and
    // coordinate placement remain in the key; routing must stay fixed until the program cache is cleared.
    if (num_links.has_value()) {
        TT_FATAL(
            *num_links > 0, "high_bw_all_gather num_links must be greater than 0 when specified, got {}", *num_links);
    }
    std::array<uint32_t, 2> axis_num_devices{1u, 1u};
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (linearized_mesh_ring || *cluster_axis == axis) {
            axis_num_devices[axis] = mesh_shape[axis];
        }
    }
    const uint32_t num_devices = axis_num_devices[0] * axis_num_devices[1];
    const size_t packet_size = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();

    // Resolve negative gather dim
    const int32_t rank = static_cast<int32_t>(input_tensor.logical_shape().rank());
    TT_FATAL(dim >= -rank && dim < rank, "Invalid gather dim {} for {}D input tensor", dim, rank);
    const int32_t gather_dim = (dim < 0) ? rank + dim : dim;

    const auto subdevice_manager_id = mesh_device->get_active_sub_device_manager_id();
    const auto selected_subdevice_id = subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto active_subdevice_ids = mesh_device->get_sub_device_ids();
    TT_FATAL(
        std::find(active_subdevice_ids.begin(), active_subdevice_ids.end(), selected_subdevice_id) !=
            active_subdevice_ids.end(),
        "high_bw_all_gather subdevice_id {} is not part of active subdevice manager {}",
        selected_subdevice_id,
        subdevice_manager_id);
    const auto selected_subdevice_cores =
        mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, selected_subdevice_id);
    if (sub_core_grid.has_value()) {
        TT_FATAL(
            selected_subdevice_cores.contains(*sub_core_grid),
            "high_bw_all_gather sub_core_grid {} must be fully contained in TENSIX subdevice {} cores {}",
            *sub_core_grid,
            selected_subdevice_id,
            selected_subdevice_cores);
    }
    const auto resolved_worker_core_grid = sub_core_grid.value_or(selected_subdevice_cores);

    return {
        HighBwAllGatherParams{
            .dim = gather_dim,
            .output_mem_config = output_tensor.memory_config(),
            .cluster_axis = cluster_axis.value_or(0),
            .linearized_mesh_ring = linearized_mesh_ring,
            .full_mesh_outer_axis = full_mesh_outer_axis,
            .fabric_config = fabric_config,
            .axis_num_devices = axis_num_devices,
            .num_devices = num_devices,
            .num_links = num_links,
            .packet_size = packet_size,
            .subdevice_id = subdevice_id,
            .subdevice_manager_id = subdevice_manager_id,
            .resolved_worker_core_grid = resolved_worker_core_grid,
            .ready_semaphore = ready_semaphore,
            .data_valid_semaphore = data_valid_semaphore,
            .input_batch_index = input_batch_index,
            .gathered_dim_size = gathered_dim_size,
            .batch_slot_num_layers = batch_slot_num_layers,
            .batch_slot_layer_idx = batch_slot_layer_idx,
            .gathered_slab_global = gathered_slab_global},
        HighBwAllGatherInputs{
            .input_tensor = input_tensor,
            .output_tensor = output_tensor,
            .input_batch_index_tensor = input_batch_index_tensor,
            .gathered_prefix_tensor = gathered_prefix_tensor}};
}

Tensor gather_flash_window(
    const Tensor& local,
    const Tensor& metadata,
    const Tensor& ring,
    const std::optional<Tensor>& indices,
    const GlobalSemaphore& ready,
    const GlobalSemaphore& valid) {
    TT_FATAL(
        local.storage_type() == StorageType::DEVICE && local.is_allocated(),
        "Flash window input must be an allocated device tensor");
    auto validate = [&](const Tensor& t, DataType dtype, const ttnn::Shape& shape) {
        TT_FATAL(
            t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == local.device() &&
                t.device_storage().get_coords().size() == 32 && t.dtype() == dtype && t.layout() == Layout::ROW_MAJOR &&
                t.logical_shape() == shape && t.padded_shape() == shape &&
                t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                t.memory_config().buffer_type() == BufferType::DRAM,
            "Unexpected Flash window tensor specification");
    };
    TT_FATAL(
        local.device()->shape()[0] == 8 && local.device()->shape()[1] == 4 &&
            local.device()->arch() == tt::ARCH::BLACKHOLE,
        "Flash window requires an 8x4 Blackhole mesh");
    validate(local, DataType::BFLOAT16, ttnn::Shape{1, 1, 160, 512});
    validate(metadata, DataType::UINT32, ttnn::Shape{1, 1, 1, 3});
    TT_FATAL(ring.logical_shape().rank() == 4, "Flash window requires a rank-four ring");
    const uint32_t ring_rows = ring.logical_shape()[2];
    TT_FATAL(ring_rows && ring_rows % 5248 == 0, "Flash window ring must hold complete 5248-row slots");
    validate(ring, DataType::BFLOAT16, ttnn::Shape{1, 1, ring_rows, 512});
    auto require_replica = [](const Tensor& tensor) {
        const auto& topology = tensor.tensor_topology();
        const auto& placements = topology.placements();
        TT_FATAL(
            topology.distribution_shape().mesh_size() == 32 &&
                placements.size() == topology.distribution_shape().dims() &&
                std::all_of(
                    placements.begin(),
                    placements.end(),
                    [](const auto& placement) {
                        return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Replicate>(
                            placement);
                    }),
            "Flash window metadata and ring require replicated placement across the full mesh");
    };
    require_replica(metadata);
    require_replica(ring);
    validate_disjoint(metadata, ring);
    if (indices) {
        validate(*indices, DataType::UINT32, ttnn::Shape{1, 1, 160, 128});
        validate_disjoint(local, *indices);
        validate_disjoint(metadata, *indices);
        validate_disjoint(ring, *indices);
    }
    auto [params, inputs] = high_bw_all_gather_build_operation_args(
        local,
        ring,
        2,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        2,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        1,
        0,
        std::nullopt,
        0,
        ready,
        valid,
        0);
    inputs.window_metadata = metadata;
    inputs.window_indices = indices;
    return ttnn::device_operation::launch<HighBwAllGatherDeviceOperation>(params, inputs);
}

}  // namespace ttnn::operations::experimental::high_bw_all_gather

namespace ttnn::prim {

Tensor high_bw_all_gather(
    const Tensor& input_tensor,
    const ttnn::Tensor& output_tensor,
    int32_t dim,
    std::optional<uint32_t> cluster_axis,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id,
    const std::optional<CoreRangeSet>& sub_core_grid,
    std::optional<uint32_t> num_links,
    std::optional<uint32_t> input_batch_index,
    std::optional<uint32_t> gathered_dim_size,
    const std::optional<Tensor>& input_batch_index_tensor,
    uint32_t batch_slot_num_layers,
    uint32_t batch_slot_layer_idx,
    const std::optional<Tensor>& gathered_prefix_tensor,
    uint32_t gathered_slab_global,
    const std::optional<GlobalSemaphore>& ready_semaphore,
    const std::optional<GlobalSemaphore>& data_valid_semaphore,
    uint32_t full_mesh_outer_axis) {
    auto [params, inputs] = ttnn::operations::experimental::high_bw_all_gather::high_bw_all_gather_build_operation_args(
        input_tensor,
        output_tensor,
        dim,
        cluster_axis,
        subdevice_id,
        sub_core_grid,
        num_links,
        input_batch_index,
        gathered_dim_size,
        input_batch_index_tensor,
        batch_slot_num_layers,
        batch_slot_layer_idx,
        gathered_prefix_tensor,
        gathered_slab_global,
        ready_semaphore,
        data_valid_semaphore,
        full_mesh_outer_axis);
    return ttnn::device_operation::launch<
        ttnn::operations::experimental::high_bw_all_gather::HighBwAllGatherDeviceOperation>(params, inputs);
}

}  // namespace ttnn::prim
