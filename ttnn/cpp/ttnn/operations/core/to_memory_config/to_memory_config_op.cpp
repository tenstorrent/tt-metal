// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "to_memory_config_op.hpp"

#include "ttnn/core.hpp"
#include "ttnn/operations/data_movement/sharded/reshard/reshard.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/device/interleaved_to_sharded_op.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/device/interleaved_to_sharded_program_factory.hpp"
#include "ttnn/operations/data_movement/sharded/sharded_to_interleaved/device/sharded_to_interleaved_device_operation.hpp"
#include "ttnn/operations/data_movement/sharded/reshard/device/reshard_device_operation.hpp"
#include "ttnn/operations/data_movement/copy/device/copy_device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/types.hpp"
#include <algorithm>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

namespace ttnn {

namespace {

bool can_use_sharded_to_interleaved(
    const Tensor& input_tensor,
    const MemoryConfig& output_mem_config,
    std::optional<DataType> output_dtype,
    const std::optional<Tensor>& output_tensor) {
    DataType resolved_dtype = output_dtype.value_or(input_tensor.dtype());
    auto [valid, msg] = ttnn::prim::ShardedToInterleavedDeviceOperation::validate_inputs(
        ttnn::prim::ShardedToInterleavedParams{output_mem_config, resolved_dtype},
        ttnn::prim::ShardedToInterleavedInputs{input_tensor, output_tensor});
    if (!valid) {
        return false;
    }

    //***  Check if the CB size is too large for the L1. If so, reroute this to use the default ttnn::copy ***//

    // CB L1 capacity check: output CB is only allocated when dtype conversion is needed
    bool convert_df = input_tensor.dtype() != resolved_dtype;
    if (convert_df) {
        auto shard_spec = input_tensor.shard_spec().value();
        tt::DataFormat output_cb_df = tt::tt_metal::datatype_to_dataformat_converter(resolved_dtype);

        uint32_t output_unit_size = (input_tensor.layout() == Layout::TILE)
                                        ? tt::tile_size(output_cb_df)
                                        : shard_spec.shape[1] * tt::datum_size(output_cb_df);

        uint32_t num_units_per_shard_height = (input_tensor.layout() == Layout::TILE)
                                                  ? shard_spec.shape[0] / input_tensor.tensor_spec().tile().get_height()
                                                  : shard_spec.shape[0];
        uint32_t num_units_per_shard_width = (input_tensor.layout() == Layout::TILE)
                                                 ? shard_spec.shape[1] / input_tensor.tensor_spec().tile().get_width()
                                                 : 1;
        uint32_t num_units_per_shard = num_units_per_shard_height * num_units_per_shard_width;

        MeshDevice* device = input_tensor.device();
        uint32_t output_buffer_alignment = device->allocator()->get_alignment(output_mem_config.buffer_type());
        uint32_t aligned_output_page_size = tt::align(output_unit_size, output_buffer_alignment);

        // Input CB aliases the shard buffer (no extra L1). Output CB is additional.
        uint32_t total_cb_size = num_units_per_shard * aligned_output_page_size;

        uint32_t max_l1_size = operations::data_movement::get_max_l1_space(input_tensor);

        if (total_cb_size >= max_l1_size) {
            return false;
        }
    }

    return true;
}

bool can_use_interleaved_to_sharded(
    const Tensor& input_tensor,
    const MemoryConfig& output_mem_config,
    std::optional<DataType> output_dtype,
    const std::optional<Tensor>& output_tensor) {
    DataType resolved_dtype = output_dtype.value_or(input_tensor.dtype());
    auto [valid, msg] = ttnn::prim::InterleavedToShardedDeviceOperation::validate_inputs(
        ttnn::prim::InterleavedToShardedParams{output_mem_config, resolved_dtype, false},
        ttnn::prim::InterleavedToShardedInputs{input_tensor, output_tensor});
    if (!valid) {
        return false;
    }

    //***  Check if the CB size is too large for the L1. If so, reroute this to use the default ttnn::copy ***//

    // CB L1 capacity check
    // When the MemoryConfig was created with an nd_shard_spec, the legacy shard_spec is not populated.
    // Construct the output tt::tt_metal::TensorSpec to get the normalized memory config with the legacy shard_spec.
    auto resolved_mem_config = output_mem_config;
    if (!output_mem_config.shard_spec().has_value()) {
        auto output_spec = ttnn::prim::InterleavedToShardedDeviceOperation::compute_output_specs(
            ttnn::prim::InterleavedToShardedParams{output_mem_config, resolved_dtype, false},
            ttnn::prim::InterleavedToShardedInputs{input_tensor, output_tensor});
        resolved_mem_config = output_spec.memory_config();
    }
    auto shard_spec = resolved_mem_config.shard_spec().value();
    bool convert_df = input_tensor.dtype() != resolved_dtype;
    bool dst_is_dram = output_mem_config.buffer_type() == BufferType::DRAM;

    MeshDevice* device = input_tensor.device();
    uint32_t src_alignment = device->allocator()->get_alignment(input_tensor.memory_config().buffer_type());
    uint32_t dst_alignment = device->allocator()->get_alignment(output_mem_config.buffer_type());
    uint32_t dram_alignment = tt::tt_metal::experimental::get_device_properties(*device).dram_alignment();

    tt::DataFormat input_cb_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    tt::DataFormat output_cb_df = tt::tt_metal::datatype_to_dataformat_converter(resolved_dtype);

    uint32_t input_unit_size;
    uint32_t output_unit_size;
    uint32_t num_units_per_shard;
    if (input_tensor.layout() == Layout::TILE) {
        input_unit_size = tt::tile_size(input_cb_df);
        output_unit_size = tt::tile_size(output_cb_df);
        num_units_per_shard = (shard_spec.shape[0] / input_tensor.tensor_spec().tile().get_height()) *
                              (shard_spec.shape[1] / input_tensor.tensor_spec().tile().get_width());
    } else {
        input_unit_size = shard_spec.shape[1] * input_tensor.element_size();
        output_unit_size = shard_spec.shape[1] * tt::datum_size(output_cb_df);
        num_units_per_shard = shard_spec.shape[0];
    }

    // Scratch CB is always created (keep_l1_aligned is hardcoded true in program factory)
    uint32_t scratch_page_size = tt::align(input_unit_size + dram_alignment, dram_alignment);
    constexpr uint32_t num_trids = 4;
    uint32_t total_cb_size = num_trids * scratch_page_size;
    if (input_tensor.layout() != Layout::TILE) {
        const uint32_t rows = static_cast<uint32_t>(input_tensor.logical_volume() / input_tensor.logical_shape()[-1]);
        const uint32_t num_cores = std::min(tt::div_up(rows, shard_spec.shape[0]), shard_spec.grid.num_cores());
        total_cb_size =
            ttnn::prim::interleaved_to_sharded_row_major_scratch(
                input_tensor, input_unit_size, shard_spec.shape[0], output_mem_config.memory_layout(), num_cores)
                .size_per_node;
    }

    // Input CB: extra L1 only when dtype conversion is needed
    if (convert_df) {
        uint32_t input_page_size = tt::align(input_unit_size, src_alignment);
        total_cb_size += num_units_per_shard * input_page_size;
    }

    // Output CB: aliases shard buffer when dst is L1, extra L1 when dst is DRAM
    if (dst_is_dram) {
        uint32_t output_page_size = tt::align(output_unit_size, dst_alignment);
        total_cb_size += num_units_per_shard * output_page_size;
    }

    // Sharded L1 outputs allocate one shard per core before CB placement; reserve that space.
    uint32_t pending_output_bytes_per_core = 0;
    if (!dst_is_dram) {
        uint32_t aligned_output_page_size = tt::align(output_unit_size, dst_alignment);
        pending_output_bytes_per_core = num_units_per_shard * aligned_output_page_size;
    }

    uint32_t max_l1_size = operations::data_movement::get_max_l1_space(input_tensor);

    return total_cb_size + pending_output_bytes_per_core < max_l1_size;
}

bool can_use_reshard(
    const Tensor& input_tensor,
    const MemoryConfig& output_mem_config,
    std::optional<DataType> output_dtype,
    const std::optional<Tensor>& output_tensor) {
    if (output_dtype.has_value()) {
        return false;
    }

    auto [valid, msg] = ttnn::prim::ReshardDeviceOperation::validate_inputs(
        ttnn::prim::ReshardParams{output_mem_config}, ttnn::prim::ReshardInputs{input_tensor, output_tensor});
    if (!valid) {
        return false;
    }

    //***  Check if the CB size is too large for the L1. If so, reroute this to use the default ttnn::copy ***//

    // CB L1 capacity checks for reshard program factories
    auto inp_mem_layout = input_tensor.memory_config().memory_layout();
    auto out_mem_layout = output_mem_config.memory_layout();
    auto inp_buffer_type = input_tensor.memory_config().buffer_type();
    auto out_buffer_type = output_mem_config.buffer_type();

    bool has_shard_specs =
        input_tensor.memory_config().shard_spec().has_value() && output_mem_config.shard_spec().has_value();

    bool legacy_reshard = false;
    if (has_shard_specs) {
        if (inp_mem_layout == out_mem_layout && inp_mem_layout != TensorMemoryLayout::BLOCK_SHARDED &&
            inp_mem_layout != TensorMemoryLayout::ND_SHARDED) {
            legacy_reshard = (inp_buffer_type == BufferType::L1 || out_buffer_type == BufferType::L1);
        } else {
            legacy_reshard = (out_buffer_type == BufferType::L1);
        }
    }

    // Same-width reshard (H→H) may allocate a scratch CB when page sizes are unaligned
    if (legacy_reshard && inp_mem_layout == TensorMemoryLayout::HEIGHT_SHARDED &&
        out_mem_layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        MeshDevice* device = input_tensor.device();
        auto inp_shard_spec = input_tensor.memory_config().shard_spec().value();
        auto out_shard_spec = output_mem_config.shard_spec().value();

        bool local_is_output = (out_buffer_type == BufferType::L1);
        auto& remote_shard_spec_ref = local_is_output ? inp_shard_spec : out_shard_spec;
        auto remote_buffer_type = local_is_output ? inp_buffer_type : out_buffer_type;

        tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
        uint32_t unit_size;
        uint32_t remote_units_per_shard;
        if (input_tensor.layout() == Layout::TILE) {
            unit_size = tt::tile_size(data_format);
            remote_units_per_shard = remote_shard_spec_ref.numel() / (input_tensor.tensor_spec().tile().get_height() *
                                                                      input_tensor.tensor_spec().tile().get_width());
        } else {
            unit_size = inp_shard_spec.shape[1] * input_tensor.element_size();
            remote_units_per_shard = remote_shard_spec_ref.shape[0];
        }

        uint32_t local_alignment =
            device->allocator()->get_alignment(local_is_output ? out_buffer_type : inp_buffer_type);
        uint32_t remote_alignment = device->allocator()->get_alignment(remote_buffer_type);
        uint32_t local_unit_size_padded = tt::align(unit_size, local_alignment);
        uint32_t remote_unit_size_padded = tt::align(unit_size, remote_alignment);

        bool unaligned = (remote_unit_size_padded != unit_size) || (local_unit_size_padded != unit_size);
        if (unaligned) {
            uint32_t scratch_cb_size = remote_units_per_shard * remote_unit_size_padded;
            uint32_t max_l1_size = operations::data_movement::get_max_l1_space(input_tensor);
            if (scratch_cb_size >= max_l1_size) {
                return false;
            }
        }
    }

    // ND reshard copy-pages path (both DRAM) allocates a 1-page CB
    if (!legacy_reshard && inp_buffer_type == BufferType::DRAM && out_buffer_type == BufferType::DRAM) {
        MeshDevice* device = input_tensor.device();
        uint32_t input_alignment = device->allocator()->get_alignment(BufferType::DRAM);
        tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

        uint32_t page_size;
        if (input_tensor.layout() == Layout::TILE) {
            page_size = tt::tile_size(data_format);
        } else {
            page_size = input_tensor.padded_shape()[-1] * input_tensor.element_size();
        }
        uint32_t aligned_page_size = tt::align(page_size, input_alignment);

        uint32_t max_l1_size = operations::data_movement::get_max_l1_space(input_tensor);
        if (aligned_page_size >= max_l1_size) {
            return false;
        }
    }

    return true;
}

}  // namespace

Tensor typecast_keeping_memory_config(
    const Tensor& tensor, DataType dtype, std::string_view op_name, const std::optional<CoreRangeSet>& sub_core_grids) {
    TT_FATAL(tensor.is_allocated(), "{}: cannot change the dtype of a deallocated tensor", op_name);
    TT_FATAL(
        tensor.layout() == Layout::TILE || (dtype != DataType::BFLOAT8_B && dtype != DataType::BFLOAT4_B),
        "{}: dtype {} requires TILE_LAYOUT, but the tensor is {}",
        op_name,
        dtype,
        tensor.layout());
    const auto current_mem_config = tensor.memory_config();
    // typecast supports sub_core_grids only for TILE inputs.
    const auto typecast_cores =
        tensor.layout() == Layout::TILE ? sub_core_grids : std::optional<CoreRangeSet>(std::nullopt);
    // typecast needs sharded pages aligned to L1, so a sharded tensor with unaligned pages is cast through an
    // interleaved DRAM copy and moved back to its sharded config.
    if (tensor.is_sharded() && tensor.buffer()->page_size() != tensor.buffer()->aligned_page_size()) {
        auto interleaved = ttnn::to_memory_config(tensor, ttnn::DRAM_MEMORY_CONFIG);
        auto casted = ttnn::typecast(interleaved, dtype, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, typecast_cores);
        return ttnn::to_memory_config(casted, current_mem_config);
    }
    return ttnn::typecast(tensor, dtype, current_mem_config, std::nullopt, typecast_cores);
}

Tensor to_memory_config(
    const Tensor& tensor,
    const MemoryConfig& memory_config,
    std::optional<DataType> dtype,
    const std::optional<Tensor>& output_tensor) {
    using namespace tt::tt_metal;

    // Temporary until we see why buffer data not being populated
    const auto original_memory_config = ttnn::get_memory_config(tensor);
    if (original_memory_config.has_value() && original_memory_config.value() == memory_config &&
        !output_tensor.has_value()) {
        if (!dtype.has_value() || dtype.value() == tensor.dtype()) {
            return tensor;
        }
        // Tiled FP32 to BF16 uses the datacopy packer's rounding on Wormhole and Blackhole.
        const bool use_rounding_datacopy =
            tensor.is_allocated() && tensor.layout() == Layout::TILE && tensor.dtype() == DataType::FLOAT32 &&
            dtype.value() == DataType::BFLOAT16 &&
            operations::data_movement::datacopy_rounds_fp32_to_bf16(
                tensor.device()->arch(), tt::DataFormat::Float32, tt::DataFormat::Float16_b);
        if (!use_rounding_datacopy) {
            // Changing the CB data format is not a value conversion for every dtype pair.
            return typecast_keeping_memory_config(tensor, dtype.value(), "ttnn::to_memory_config");
        }
    }

    // Legacy 2D-grid BLOCK_SHARDED on DRAM is unsupported across ttnn (a 2D block core-grid collides
    // on DRAM's 1D banks). Reject it at the dispatcher instead of silently falling through to the
    // ttnn::copy fallback, which produces wrong data. Block-shaped shards on DRAM are supported via
    // an ND shard spec (ND_SHARDED), which is not caught here.
    const auto is_dram_block_sharded = [](const std::optional<MemoryConfig>& mem_config) {
        return mem_config.has_value() && mem_config->memory_layout() == TensorMemoryLayout::BLOCK_SHARDED &&
               mem_config->buffer_type() == BufferType::DRAM;
    };
    TT_FATAL(
        !is_dram_block_sharded(original_memory_config) && !is_dram_block_sharded(memory_config),
        "We don't support DRAM block sharding");
    // Sharding lays tiles out on the default tile grid, so a tensor with whole padding tiles is rebuilt on it first.
    if (memory_config.is_sharded() && operations::data_movement::has_non_default_tile_padding(tensor)) {
        return to_memory_config(
            operations::data_movement::with_default_tile_padding(tensor), memory_config, dtype, output_tensor);
    }
    std::vector<std::optional<Tensor>> optional_output_tensors;
    if (output_tensor.has_value()) {
        optional_output_tensors.push_back(output_tensor);
    }

    if (memory_config.is_sharded()) {
        // to_sharded path
        if (tensor.is_sharded()) {
            // reshard
            const auto input_memory_config = ttnn::get_memory_config(tensor);
            bool has_legacy_shard_specs =
                input_memory_config.value().shard_spec().has_value() && memory_config.shard_spec().has_value();

            bool use_reshard_workaround = false;
            if (has_legacy_shard_specs) {
                const auto input_shard_spec = input_memory_config.value().shard_spec().value();
                const auto output_shard_spec = memory_config.shard_spec().value();
                // For row-major tensors where shard widths differ across different memory layouts,
                // the reshard op cannot handle the conversion directly.
                // Check if we need to use the s2i->i2s workaround
                use_reshard_workaround =
                    (input_shard_spec.shape[1] != output_shard_spec.shape[1]) &&
                    (input_memory_config.value().memory_layout() != memory_config.memory_layout() &&
                     tensor.layout() == Layout::ROW_MAJOR);
            }
            if (!use_reshard_workaround) {
                if (dtype.has_value()) {
                    return ttnn::prim::copy(
                        tensor,
                        memory_config,
                        dtype.value_or(tensor.dtype()),
                        optional_output_tensors.empty() ? std::nullopt : optional_output_tensors.at(0));
                }
                if (can_use_reshard(tensor, memory_config, dtype, output_tensor)) {
                    return ttnn::reshard(tensor, memory_config, output_tensor);
                }
            }  // for row-major tensors where shard-spec[1] is different for input shard and output shard

            // Workaround: sharded_to_interleaved -> interleaved_to_sharded.
            // Used when reshard cannot handle the conversion directly (e.g. row-major
            // with differing shard widths across memory layouts), or when reshard
            // validation fails.
            if (can_use_sharded_to_interleaved(
                    tensor, ttnn::DRAM_MEMORY_CONFIG, dtype.value_or(tensor.dtype()), std::nullopt)) {
                Tensor temp = ttnn::prim::sharded_to_interleaved(
                    tensor, ttnn::DRAM_MEMORY_CONFIG, dtype.value_or(tensor.dtype()));
                if (can_use_interleaved_to_sharded(
                        temp,
                        memory_config,
                        dtype.value_or(temp.dtype()),
                        optional_output_tensors.empty() ? std::nullopt : optional_output_tensors.at(0))) {
                    const bool keep_l1_aligned = false;
                    return ttnn::interleaved_to_sharded(
                        temp,
                        memory_config,
                        dtype.value_or(temp.dtype()),
                        keep_l1_aligned,
                        optional_output_tensors.empty() ? std::nullopt : optional_output_tensors.at(0));
                }
            }
        }

        if (can_use_interleaved_to_sharded(
                tensor,
                memory_config,
                dtype,
                optional_output_tensors.empty() ? std::nullopt : optional_output_tensors.at(0))) {
            const bool keep_l1_aligned = false;
            return ttnn::interleaved_to_sharded(
                tensor,
                memory_config,
                dtype.value_or(tensor.dtype()),
                keep_l1_aligned,
                optional_output_tensors.empty() ? std::nullopt : optional_output_tensors.at(0));
        }
    }
    // to_interleaved path
    if (tensor.is_sharded() && can_use_sharded_to_interleaved(tensor, memory_config, dtype, output_tensor)) {
        return ttnn::prim::sharded_to_interleaved(tensor, memory_config, dtype.value_or(tensor.dtype()), output_tensor);
    }
    // Fallback to ttnn::copy as the default general to_memory_config operation
    return ttnn::prim::copy(
        tensor,
        memory_config,
        dtype.value_or(tensor.dtype()),
        optional_output_tensors.empty() ? std::nullopt : optional_output_tensors.at(0));
}

}  // namespace ttnn
