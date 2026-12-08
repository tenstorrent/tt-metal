// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "narrow.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt_stl/fmt.hpp>

namespace ttnn {

ttnn::Tensor narrow(
    const ttnn::Tensor& input_tensor, const int32_t narrow_dim, const int32_t narrow_start, const uint32_t length) {
    const auto& input_tensor_shape = input_tensor.padded_shape();
    const auto& input_logical_shape = input_tensor.logical_shape();
    uint32_t dim = input_logical_shape.get_normalized_index(narrow_dim);
    // Check the raw start before wrapping: wrap_index returns uint32_t, so a start below -size would underflow
    // and the error would report a garbage index.
    TT_FATAL(
        narrow_start >= -static_cast<int64_t>(input_logical_shape[dim]),
        "Narrow start index {} out of bounds for dimension {} with size {}",
        narrow_start,
        dim,
        input_logical_shape[dim]);
    uint32_t start = operations::data_movement::wrap_index(narrow_start, input_logical_shape[dim]);

    // Early return if no narrowing needed
    if (start == 0 && length == input_logical_shape[dim]) {
        return input_tensor;
    }

    // Validate input parameters against the logical shape so the window never extends into tile padding
    TT_FATAL(
        start < input_logical_shape[dim],
        "Narrow start index {} out of bounds for dimension {} with size {}",
        start,
        dim,
        input_logical_shape[dim]);
    TT_FATAL(
        length > 0 && start + length <= input_logical_shape[dim],
        "Narrow length {} out of bounds for dimension {} with start index {} and size {}",
        length,
        dim,
        start,
        input_logical_shape[dim]);

    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "NarrowOperation currently only supports DEVICE tensors, got {}",
        input_tensor.storage_type());

    // A rank-1 TILE tensor has a rank-2 padded shape. dim is normalized against the logical rank, but the checks and
    // offsets below index the padded shape, so they would read the wrong dimension and return a wrong view.
    TT_FATAL(
        input_tensor_shape.size() == input_logical_shape.size(),
        "Narrow does not support tensors whose padded rank ({}) differs from the logical rank ({}), such as a rank-1 "
        "TILE tensor",
        input_tensor_shape.size(),
        input_logical_shape.size());

    auto output_tensor_shape = input_tensor.logical_shape();
    output_tensor_shape[dim] = length;
    bool narrow_width = dim == input_tensor_shape.size() - 1;
    bool narrow_height = dim == input_tensor_shape.size() - 2;
    const auto& storage = input_tensor.device_storage();
    Buffer* buffer = storage.get_buffer();

    TT_FATAL(
        input_tensor.layout() != ttnn::TILE_LAYOUT || !narrow_width ||
            (start % tt::constants::TILE_WIDTH == 0 && length % tt::constants::TILE_WIDTH == 0),
        "Narrowing on width for TILE layout requires start and length to be multiples of TILE_WIDTH ({}), "
        "got start {} and length {}",
        tt::constants::TILE_WIDTH,
        start,
        length);
    TT_FATAL(
        input_tensor.layout() != ttnn::TILE_LAYOUT || !narrow_height ||
            (start % tt::constants::TILE_HEIGHT == 0 && length % tt::constants::TILE_HEIGHT == 0),
        "Narrowing on height for TILE layout requires start and length to be multiples of TILE_HEIGHT ({}), "
        "got start {} and length {}",
        tt::constants::TILE_HEIGHT,
        start,
        length);
    // Checked before the byte-alignment check below, so an unaligned start still reports this restriction.
    TT_FATAL(
        input_tensor.layout() != ttnn::ROW_MAJOR_LAYOUT || !narrow_width ||
            input_tensor.memory_config().buffer_type() != ttnn::BufferType::DRAM ||
            input_tensor.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
        "Narrowing on the last dimension is not supported for ROW_MAJOR DRAM INTERLEAVED tensors, since each page "
        "holds a full row. Got dimension {} of a rank-{} tensor.",
        dim,
        input_tensor_shape.size());
    const uint64_t start_bytes = static_cast<uint64_t>(start) * input_tensor.element_size();
    TT_FATAL(
        input_tensor.layout() != ttnn::ROW_MAJOR_LAYOUT || !narrow_width || start_bytes % buffer->alignment() == 0,
        "Narrowing on width for ROW_MAJOR layout requires the start byte offset ({} = start {} * element size {}) "
        "to be aligned to buffer alignment ({} bytes)",
        start_bytes,
        start,
        input_tensor.element_size(),
        buffer->alignment());

    // Update global config for narrowed tensor. Only replicated MeshBuffers are supported:
    // replicated_config() fails for one created with the deprecated ShardedBufferConfig.
    tt::tt_metal::distributed::ReplicatedBufferConfig narrowed_global_config =
        storage.get_mesh_buffer().replicated_config();
    narrowed_global_config.size = narrowed_global_config.size / input_tensor_shape[dim] * length;

    // Handle INTERLEAVED DRAM buffers
    if (input_tensor.memory_config().buffer_type() == ttnn::BufferType::DRAM &&
        input_tensor.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        // For DRAM interleaved, narrowing is only supported on the first non-trivial dimension
        // (dimensions with size > 1). All preceding dimensions must be of size 1.
        bool all_preceding_dims_trivial = true;
        for (uint32_t i = 0; i < dim; ++i) {
            if (input_tensor_shape[i] != 1) {
                all_preceding_dims_trivial = false;
                break;
            }
        }
        TT_FATAL(
            all_preceding_dims_trivial,
            "Narrowing on dimension {} for DRAM INTERLEAVED tensors requires all preceding dimensions to be trivial "
            "(size 1). Got non-trivial dimensions before dimension {}.",
            dim,
            dim);

        // Compute internal block size (product of dimensions after narrowing dimension)
        uint64_t elements_per_block = 1;
        for (uint32_t i = dim + 1; i < input_tensor_shape.size(); ++i) {
            elements_per_block *= input_tensor_shape[i];
        }

        uint64_t element_size_bytes = input_tensor.element_size();
        uint32_t num_banks = buffer->allocator()->get_num_banks(buffer->buffer_type());

        // Calculate starting page ID and verify bank alignment
        uint64_t logical_page_size = (input_tensor.layout() == ttnn::TILE_LAYOUT)
                                         ? tt::constants::TILE_HW * element_size_bytes
                                         : buffer->page_size();
        uint64_t start_page_id = start * element_size_bytes * elements_per_block / logical_page_size;

        TT_FATAL(
            start_page_id % num_banks == 0,
            "Start page ID must be aligned with number of banks for INTERLEAVED DRAM buffer");

        uint64_t offset_bytes = (start_page_id / num_banks) * buffer->aligned_page_size();
        auto device_local_config = storage.get_mesh_buffer().device_local_config();

        auto subtensor_mesh = tt::tt_metal::distributed::MeshBuffer::create(
            narrowed_global_config,
            device_local_config,
            storage.get_mesh_buffer().device(),
            storage.get_mesh_buffer().address() + offset_bytes);

        tt::tt_metal::TensorSpec subtensor_spec = tt::tt_metal::TensorSpec(
            output_tensor_shape,
            tt::tt_metal::TensorLayout(
                input_tensor.dtype(),
                input_tensor.tensor_spec().page_config(),
                input_tensor.tensor_spec().memory_config()));

        ttnn::DeviceStorage subtensor_storage(
            storage,
            tt::tt_metal::mesh_tensor_from_buffer_with_topology(
                std::move(*subtensor_mesh), subtensor_spec, input_tensor.tensor_topology()));
        return Tensor(std::move(subtensor_storage));
    }

    // Handle sharded L1 buffers
    if (input_tensor.memory_config().buffer_type() == ttnn::BufferType::L1 && input_tensor.is_sharded()) {
        TT_FATAL(
            input_tensor.shard_spec().has_value(),
            "Narrowing is not supported for ND-sharded L1 tensors (memory layout {}); only HEIGHT, WIDTH and BLOCK "
            "sharded tensors with a 2D shard spec are supported",
            input_tensor.memory_config().memory_layout());

        // Compute internal block size for non-last dimensions
        uint64_t elements_per_row = 1;
        for (uint32_t i = dim + 1; i < input_tensor_shape.size() - 1; ++i) {
            elements_per_row *= input_tensor_shape[i];
        }

        auto current_shard_shape = input_tensor.shard_spec()->shape;
        auto narrowed_shard_shape = current_shard_shape;
        uint32_t page_offset = 0;

        // Extract device-local configuration early to get page_shape
        auto device_local_config = storage.get_mesh_buffer().device_local_config();
        auto& sharding_args = device_local_config.sharding_args;
        auto shard_spec_buffer = sharding_args.shard_spec().value();
        auto page_shape = shard_spec_buffer.page_shape;

        // Process narrowing based on dimension
        if (narrow_width) {
            // Narrowing on last dimension
            TT_FATAL(
                input_tensor.layout() != ttnn::ROW_MAJOR_LAYOUT ||
                    (start % current_shard_shape[1] == 0 && length % current_shard_shape[1] == 0),
                "Narrowing on last dimension for ROW_MAJOR L1 sharded tensor only supports full shards, since each "
                "page holds a full shard row. Got start {} and length {} with shard shape ({}, {})",
                start,
                length,
                current_shard_shape[0],
                current_shard_shape[1]);
            if (current_shard_shape[0] == page_shape[0] &&
                (start % current_shard_shape[1] + length) <= current_shard_shape[1]) {
                // Splitting shard on last dimension
                narrowed_shard_shape[1] = length;
                page_offset = (start % current_shard_shape[1]) / page_shape[1];
            } else if (start % current_shard_shape[1] == 0 && length % current_shard_shape[1] == 0) {
                // Using full shards on last dimension (no-op for shard shape)
            } else {
                TT_FATAL(
                    false,
                    "Narrowing on last dimension for L1 sharded tensor only supports full shards or splitting "
                    "within single shard. Got start {} and length {} with shard shape ({}, {})",
                    start,
                    length,
                    current_shard_shape[0],
                    current_shard_shape[1]);
            }
        } else {
            // Narrowing on non-last dimension
            uint64_t start_offset = start * elements_per_row;
            uint64_t length_offset = length * elements_per_row;

            if ((start_offset % current_shard_shape[0] + length_offset) <= current_shard_shape[0]) {
                // Splitting shard on non-last dimension
                narrowed_shard_shape[0] = length_offset;
                page_offset =
                    (start_offset % current_shard_shape[0]) / page_shape[0] * current_shard_shape[1] / page_shape[1];
            } else if (start_offset % current_shard_shape[0] == 0 && length_offset % current_shard_shape[0] == 0) {
                // Using full shards on non-last dimension (no-op for shard shape)
            } else {
                TT_FATAL(
                    false,
                    "Narrowing on non-last dimension for L1 sharded tensor only supports full shards or splitting "
                    "within single shard. Got start {} and length {} with shard shape ({}, {})",
                    start,
                    length,
                    current_shard_shape[0],
                    current_shard_shape[1]);
            }
        }

        // Extract device-local configuration
        auto buffer_distribution_spec = sharding_args.buffer_distribution_spec().value();
        const auto& cores_with_data = buffer_distribution_spec.cores_with_data();
        auto tensor_pages_shape = shard_spec_buffer.tensor2d_shape_in_pages;
        auto shard_pages_shape = shard_spec_buffer.shape_in_pages();

        uint32_t grid_width = tensor_pages_shape[1] / shard_pages_shape[1];

        // Filter cores that contain needed pages
        std::vector<CoreCoord> filtered_cores;
        filtered_cores.reserve(cores_with_data.size());

        for (uint32_t core_id = 0; core_id < cores_with_data.size(); ++core_id) {
            bool is_in_range = false;

            if (narrow_width) {
                // Last dimension narrowing: check page ID based on width
                uint32_t core_width = core_id % grid_width;
                uint64_t page_id = (core_width * current_shard_shape[1] / page_shape[1]) + page_offset;
                is_in_range = (page_id >= (start / page_shape[1])) && (page_id < ((start + length) / page_shape[1]));
            } else {
                // Non-last dimension narrowing: check page ID based on height
                uint32_t core_height = core_id / grid_width;
                uint64_t page_id = (core_height * current_shard_shape[0] / page_shape[0] +
                                    page_offset / (current_shard_shape[1] / page_shape[1])) %
                                   (input_tensor_shape[dim] * elements_per_row / page_shape[0]);
                uint64_t start_page = start * elements_per_row / page_shape[0];
                uint64_t end_page = (start + length) * elements_per_row / page_shape[0];
                is_in_range = (page_id >= start_page) && (page_id < end_page);
            }

            if (is_in_range) {
                filtered_cores.push_back(cores_with_data[core_id]);
            }
        }

        // Create new core grid
        // Block sharding requires a single rectangular grid, so merge the cores for it. Height/width sharding keeps
        // one range per core for COL_MAJOR: merging would change the core order the shard spec walks.
        // Data placement is driven by filtered_cores via BufferDistributionSpec.
        CoreRangeSet new_core_grid;
        if (shard_spec_buffer.orientation() == ShardOrientation::ROW_MAJOR ||
            sharding_args.buffer_layout() == TensorMemoryLayout::BLOCK_SHARDED) {
            new_core_grid = CoreRangeSet(filtered_cores);
        } else {
            std::vector<CoreRange> core_ranges;
            core_ranges.reserve(filtered_cores.size());
            for (const auto& core : filtered_cores) {
                core_ranges.push_back(CoreRange(core));
            }
            new_core_grid = CoreRangeSet(core_ranges);
        }

        // Update tensor shape in pages
        auto narrowed_pages_shape = tensor_pages_shape;
        if (narrow_width) {
            narrowed_pages_shape[1] = length / page_shape[1];
        } else {
            narrowed_pages_shape[0] =
                static_cast<uint32_t>(static_cast<uint64_t>(tensor_pages_shape[0]) * length / input_tensor_shape[dim]);
        }

        // Create new shard specifications
        tt::tt_metal::ShardSpec narrowed_shard_spec(
            new_core_grid, narrowed_shard_shape, shard_spec_buffer.orientation());
        tt::tt_metal::ShardSpecBuffer narrowed_shard_spec_buffer =
            tt::tt_metal::ShardSpecBuffer(narrowed_shard_spec, shard_spec_buffer.page_shape, narrowed_pages_shape);

        tt::tt_metal::Shape tensor_shape_pages(narrowed_pages_shape);
        tt::tt_metal::Shape shard_shape_pages(narrowed_shard_spec_buffer.shape_in_pages());
        tt::tt_metal::BufferDistributionSpec narrowed_buffer_dist_spec =
            tt::tt_metal::BufferDistributionSpec(tensor_shape_pages, shard_shape_pages, filtered_cores);

        tt::tt_metal::BufferShardingArgs narrowed_sharding_args(
            narrowed_buffer_dist_spec, narrowed_shard_spec_buffer, sharding_args.buffer_layout());

        // Create new device-local configuration
        tt::tt_metal::distributed::DeviceLocalBufferConfig narrowed_device_config = {
            .page_size = device_local_config.page_size,
            .buffer_type = device_local_config.buffer_type,
            .sharding_args = narrowed_sharding_args,
            .bottom_up = device_local_config.bottom_up};

        auto subtensor_mesh = tt::tt_metal::distributed::MeshBuffer::create(
            narrowed_global_config,
            narrowed_device_config,
            storage.get_mesh_buffer().device(),
            storage.get_mesh_buffer().address() + (page_offset * buffer->aligned_page_size()));

        auto narrowed_memory_config =
            MemoryConfig(input_tensor.memory_config().memory_layout(), BufferType::L1, narrowed_shard_spec);

        tt::tt_metal::TensorSpec subtensor_spec = tt::tt_metal::TensorSpec(
            output_tensor_shape,
            tt::tt_metal::TensorLayout(
                input_tensor.dtype(), input_tensor.tensor_spec().page_config(), narrowed_memory_config));

        ttnn::DeviceStorage subtensor_storage(
            storage,
            tt::tt_metal::mesh_tensor_from_buffer_with_topology(
                std::move(*subtensor_mesh), subtensor_spec, input_tensor.tensor_topology()));
        return Tensor(std::move(subtensor_storage));
    }

    // Unsupported tensor configuration
    TT_FATAL(
        false,
        "Narrowing for the given tensor configuration is not yet implemented."
        "Supported: DRAM INTERLEAVED tensors on first non-trivial dimension, L1 sharded tensors with restrictions.");
}

}  // namespace ttnn
