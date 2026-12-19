// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include "ttnn/tensor/py_to_tt_tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"

#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt_stl/unreachable.hpp>

#include <tracy/Tracy.hpp>

using namespace tt::tt_metal;
using ttnn::Tensor;

namespace {
auto get_datatype_tile_size(DataType dtype) { return tt::tile_size(datatype_to_dataformat_converter(dtype)); }

TensorLayout compute_input_tensor_layout(
    DataType src_dtype,
    const ttnn::Shape& tensor_shape,
    const MemoryConfig& memory_config,
    const Layout& layout,
    const std::optional<Tile>& optional_tile) {
    auto default_tensor_layout = TensorLayout(src_dtype, PageConfig(ttnn::Layout::ROW_MAJOR), MemoryConfig{});

    // Check if we can create tensor layout with the given memory config and layout.
    if (!can_shard_align(memory_config, layout, optional_tile.value_or(Tile{}))) {
        return default_tensor_layout;
    }

    TensorLayout src_tensor_layout = TensorLayout(src_dtype, PageConfig(ttnn::Layout::ROW_MAJOR), memory_config);

    // Check if we can create tensor spec with the given tensor shape and tensor layout.
    if (!can_shape_fits_shard_grid(src_tensor_layout, tensor_shape)) {
        return default_tensor_layout;
    }
    return src_tensor_layout;
}

// Check if typecast and layout operations can be safely executed on the device
// for particular data type.
bool can_exec_ops_on_device(DataType type) {
    switch (type) {
        case DataType::UINT32:
        case DataType::INT32:
            // https://github.com/tenstorrent/tt-metal/issues/23407 (to_layout(RM) is not working for uint32/int32)
        case DataType::UINT16:
            // Tilize doesn't support uint16.
        case DataType::UINT8:
            // https://github.com/tenstorrent/tt-metal/issues/21682 (typecast doesn't support uint8)
        case DataType::INT8:
            // https://github.com/tenstorrent/tt-metal/issues/50401 (tilize/untilize doesn't support int8)
        case DataType::FP8_E4M3:
            // https://github.com/tenstorrent/tt-metal/issues/43909 (typecast uses TILE, but FP8_E4M3 is RM-only)
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2:
            // https://github.com/tenstorrent/tt-metal/issues/58157 (typecast/tilize don't produce MX yet;
            // MX tensors are packed on the host)
            return false;
        default: return true;
    }
};

bool can_construct_on_device(
    ttnn::distributed::MeshDevice* device,
    const ttnn::Shape& tensor_shape,
    DataType src_dtype,
    DataType dst_dtype,
    const std::optional<Tile>& optional_tile,
    bool enable_device_typecast,
    bool preserve_nan_values,
    const MemoryConfig& memory_config) {
    // Constructing on device builds the tensor in the *source* layout and converts it with ttnn
    // ops (tilize / typecast). Those ops rebuild the output MemoryConfig from a handful of named
    // fields and drop the experimental per-core allocation bit, so the caller would silently get
    // a lockstep-allocated buffer (#51133). No op understands per-core allocation today (#51354),
    // so there is nothing to preserve the bit through. Build on host instead: the subsequent
    // to_device() applies the caller's memory_config directly, with no op in between.
    if (experimental::per_core_allocation::is_per_core_allocation(memory_config)) {
        return false;
    }

    bool res = device != nullptr && !device->is_remote_only() &&
               (device->get_active_sub_device_manager_id() == device->get_default_sub_device_manager_id()) &&
               tensor_shape.volume() > 0 && can_exec_ops_on_device(src_dtype) && can_exec_ops_on_device(dst_dtype) &&
               enable_device_typecast &&
               // TODO: Remove preserve_nan_values check after
               // https://github.com/tenstorrent/tt-metal/issues/31406
               !preserve_nan_values;

    if (optional_tile.has_value()) {
        // on-device tiling operation expects tiles to be divisible by 32x32.
        res &= ((optional_tile->get_width() % tt::constants::TILE_WIDTH) == 0) &&
               ((optional_tile->get_height() % tt::constants::TILE_HEIGHT) == 0);
    }

    return res;
}

bool can_construct_on_single_device(
    const ttnn::Shape& tensor_shape, const TensorLayout& src_tensor_layout, const MemoryConfig& memory_config) {
    // If the memory config is sharded, the tensor must be constructed on the host. Even if we can borrow the
    // buffer, the sharding spec may require padding, including cases where the shard dimension is larger
    // than the shape dimension.
    if (memory_config.is_sharded()) {
        return false;
    }

    // Logical shape must match physical shape for the tensor to be constructed on the device(no padding
    // required). tt::tt_metal::TensorSpec creation must follow after memory_config.is_sharded() check to avoid fatal
    // error
    {
        const auto candidate_spec = tt::tt_metal::TensorSpec(tensor_shape, src_tensor_layout);
        if (!(candidate_spec.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
              candidate_spec.logical_2d_shape() == candidate_spec.physical_shape())) {
            return false;
        }
    }

    // When on-device strategy is used, tensor spec needs a default alignment based on the target layout.
    // Otherwise, the tensor loses the data in the `to_layout` conversion and type conversion. But, if the
    // default alignment is used, the tensors of rank 5 and above are squeezed down to the rank 4 in
    // `build_ndiml_tilize`, which causes the padding loss, and subqequently the failure to validate
    // tilize operation, which requires `physical_volume() % tt::constants::TILE_HW == 0`
    return tensor_shape.rank() <= 4;
}

// Estimates peak per-bank memory during the on-device conversion path and returns true when it
// fits within the bank capacity. During each stage the input and output buffers coexist, so peak
// memory is the sum of both.
//
// Possible on-device paths (see convert_python_tensor_to_tt_tensor):
//   target TILE, same dtype:  RM(src) → tilize → TILE(src)
//   target TILE, diff dtype:  RM(src) → tilize → TILE(src) → typecast → TILE(dst)
//   target RM,   diff dtype:  RM(src) → tilize → TILE(src) → typecast → TILE(dst) → untilize → RM(dst)
//   target RM,   same dtype:  RM(src)  (no conversion needed)
bool has_sufficient_device_memory(
    ttnn::distributed::MeshDevice* device,
    const TensorLayout& src_tensor_layout,
    const ttnn::Shape& tensor_shape,
    DataType src_dtype,
    DataType dst_dtype,
    Layout target_layout,
    const MemoryConfig& memory_config,
    const std::optional<Tile>& optional_tile) {
    if (device == nullptr) {
        return false;
    }
    if (device->is_remote_only()) {
        return false;
    }

    auto buffer_type = memory_config.buffer_type();
    auto alignment = device->allocator()->get_alignment(buffer_type);
    auto num_banks = device->allocator()->get_num_banks(buffer_type);
    auto bank_size = device->allocator()->get_bank_size(buffer_type);

    tt::tt_metal::TensorSpec src_rm_spec(tensor_shape, src_tensor_layout);
    auto src_rm_per_bank = src_rm_spec.compute_consumed_memory_bytes_per_bank(alignment, num_banks);

    size_t peak_per_bank = src_rm_per_bank;

    if (src_dtype != dst_dtype) {
        // Typecast requires TILE layout, so the path always goes through tilize → typecast,
        // regardless of the target layout.
        tt::tt_metal::TensorSpec src_tile_spec(
            tensor_shape, TensorLayout(src_dtype, PageConfig(Layout::TILE, optional_tile), memory_config));
        auto src_tile_per_bank = src_tile_spec.compute_consumed_memory_bytes_per_bank(alignment, num_banks);

        tt::tt_metal::TensorSpec dst_tile_spec(
            tensor_shape, TensorLayout(dst_dtype, PageConfig(Layout::TILE, optional_tile), memory_config));
        auto dst_tile_per_bank = dst_tile_spec.compute_consumed_memory_bytes_per_bank(alignment, num_banks);

        // Tilize: RM(src) + TILE(src) coexist.
        // Typecast: TILE(src) + TILE(dst) coexist.
        peak_per_bank = std::max(src_rm_per_bank + src_tile_per_bank, src_tile_per_bank + dst_tile_per_bank);

        if (target_layout == Layout::ROW_MAJOR) {
            // Untilize: TILE(dst) + RM(dst) coexist.
            tt::tt_metal::TensorSpec dst_rm_spec(
                tensor_shape, TensorLayout(dst_dtype, PageConfig(Layout::ROW_MAJOR), memory_config));
            auto dst_rm_per_bank = dst_rm_spec.compute_consumed_memory_bytes_per_bank(alignment, num_banks);
            peak_per_bank = std::max(peak_per_bank, dst_tile_per_bank + dst_rm_per_bank);
        }
    } else if (target_layout == Layout::TILE) {
        // Same dtype, target TILE: only tilize needed.
        // Tilize: RM(src) + TILE(src) coexist.
        tt::tt_metal::TensorSpec src_tile_spec(
            tensor_shape, TensorLayout(src_dtype, PageConfig(Layout::TILE, optional_tile), memory_config));
        auto src_tile_per_bank = src_tile_spec.compute_consumed_memory_bytes_per_bank(alignment, num_banks);
        peak_per_bank = src_rm_per_bank + src_tile_per_bank;
    }

    return peak_per_bank <= bank_size;
}

// Estimates the largest per-device shard shape from the mesh mapper configuration.
// For Shard placements the tensor dimension is ceiling-divided by the mesh dimension size;
// Replicate placements leave the dimension unchanged. Returns an upper bound suitable for memory checks.
ttnn::Shape estimate_per_device_shard_shape(
    const ttnn::Shape& global_shape,
    const ttnn::distributed::MeshMapperConfig& config,
    ttnn::distributed::MeshDevice* device) {
    if (device == nullptr) {
        return global_shape;
    }

    const auto distribution_shape = config.mesh_shape_override.value_or(device->shape());

    auto rank = global_shape.rank();
    std::vector<uint32_t> dims;
    dims.reserve(rank);
    for (size_t i = 0; i < rank; ++i) {
        dims.push_back(global_shape[i]);
    }

    for (size_t mesh_dim = 0; mesh_dim < distribution_shape.dims(); ++mesh_dim) {
        using Shard = ttnn::distributed::MeshMapperConfig::Shard;
        if (const auto* shard = std::get_if<Shard>(&config.placements[mesh_dim])) {
            auto tensor_dim = shard->dim < 0 ? shard->dim + static_cast<int>(rank) : shard->dim;
            auto num_chunks = distribution_shape[mesh_dim];
            dims[tensor_dim] = (dims[tensor_dim] + num_chunks - 1) / num_chunks;
        }
    }

    return ttnn::Shape(ttsl::Span<const uint32_t>(dims.data(), dims.size()));
}

Tensor create_tt_tensor_from_host_data(
    HostBuffer& host_buffer,
    DataType src_dtype,
    DataType dst_dtype,
    Layout layout,
    const ttnn::Shape& tensor_shape,
    const MemoryConfig& memory_config,
    const std::optional<Tile>& optional_tile,
    float pad_value,
    const ttnn::distributed::TensorToMesh* mesh_mapper,
    std::optional<ttnn::QueueId> cq_id,
    ttnn::distributed::MeshDevice* device,
    bool preserve_nan_values,
    bool enable_bfloat_opt) {
    // typecast to bfloat4_b is expected to lose precision, see
    // https://github.com/tenstorrent/tt-metal/issues/35048
    // user can choose to use enable_bfloat_opt=True to get the best performance, but the precision will be lost.
    const bool enable_device_typecast =
        (dst_dtype == DataType::BFLOAT4_B or dst_dtype == DataType::BFLOAT8_B) ? enable_bfloat_opt : true;

    using namespace tt::tt_metal;
    // A mock in a dry run (internal/dry_run.hpp) never reads the data it is sent: the tensor it gets has the spec and
    // topology of the real path, but its data is not converted (no tilize, no block-float packing).
    const bool dry_run = device != nullptr && internal::dry_run::active(*device);
    auto create_tensor_from_host_buffer = [&]<typename T>() -> Tensor {
        TensorLayout dst_tensor_layout(dst_dtype, PageConfig(layout, optional_tile), memory_config);

        const bool construct_on_device = can_construct_on_device(
            device,
            tensor_shape,
            src_dtype,
            dst_dtype,
            optional_tile,
            enable_device_typecast,
            preserve_nan_values,
            memory_config);

        if (mesh_mapper != nullptr) {
            const auto device_shard_shape =
                estimate_per_device_shard_shape(tensor_shape, mesh_mapper->config(), device);

            auto src_tensor_layout =
                compute_input_tensor_layout(src_dtype, device_shard_shape, memory_config, layout, optional_tile);

            const bool construct_on_mesh_device = construct_on_device && has_sufficient_device_memory(
                                                                             device,
                                                                             src_tensor_layout,
                                                                             device_shard_shape,
                                                                             src_dtype,
                                                                             dst_dtype,
                                                                             layout,
                                                                             memory_config,
                                                                             optional_tile);

            if (dry_run) {
                // The shards' shapes and topology from the mapper on the data as it is (row major, no conversion).
                const Tensor mapped = ttnn::distributed::create_distributed_tensor(
                    host_buffer.view_as<T>(),
                    tensor_shape,
                    host_buffer.pin(),
                    TensorLayout(convert_to_data_type<T>(), PageConfig(Layout::ROW_MAJOR), MemoryConfig{}),
                    *mesh_mapper,
                    std::nullopt,
                    std::nullopt,
                    static_cast<T>(pad_value));
                const TensorSpec spec(
                    mapped.logical_shape(), construct_on_mesh_device ? src_tensor_layout : dst_tensor_layout);
                const HostBuffer unread =
                    *HostTensor::allocate_for_overwrite(spec).buffer().get_shard(distributed::MeshCoordinate(0, 0));
                return Tensor(host_tensor_from_buffer_with_topology(
                                  mapped.host_tensor().buffer().transform(
                                      [&](const HostBuffer&) { return HostBuffer(unread); }),
                                  spec,
                                  mapped.tensor_topology()))
                    .to_device(device, spec.memory_config(), cq_id);
            }
            return ttnn::distributed::create_distributed_tensor(
                host_buffer.view_as<T>(),
                tensor_shape,
                host_buffer.pin(),
                construct_on_mesh_device ? src_tensor_layout : dst_tensor_layout,
                *mesh_mapper,
                device != nullptr ? std::make_optional(std::ref(*device)) : std::nullopt,
                cq_id,
                static_cast<T>(pad_value));
        }

        auto src_tensor_layout =
            compute_input_tensor_layout(src_dtype, tensor_shape, memory_config, layout, optional_tile);

        // TODO: #https://github.com/tenstorrent/tt-metal/issues/40850
        // For single-device tensors, we cannot enable layout/data type changes due to tt-sim CI failures
        // caused by limited support for the SFPLOADMACRO instruction.
        // LLK does not currently provide an alternative implementation with SFPLOADMACRO disabled
        // for all data type combinations.
        // Once tt-sim supports layout/data type transformations, or a workaround for SFPLOADMACRO
        // becomes available, this restriction can be removed.
        const bool is_data_transformation_required = layout != Layout::ROW_MAJOR ||
                                                     src_dtype != convert_to_data_type<T>() || src_dtype != dst_dtype ||
                                                     memory_config.is_sharded();
        // Borrow the Python buffer directly when possible, otherwise copy via from_span.
        // Borrowing sends the tensor to device in src_dtype ROW_MAJOR, then converts on-device.
        // This requires enough memory for both input and output to coexist during tilize/typecast.
        // Example: src_dtype = FLOAT32, dst_dtype = BFLOAT16.
        // The f32 tensor does not fit in L1, but bf16 does, so the typecast is performed on the host.
        const bool can_borrow =
            src_dtype == convert_to_data_type<T>() && construct_on_device && !is_data_transformation_required &&
            can_construct_on_single_device(tensor_shape, src_tensor_layout, memory_config) &&
            has_sufficient_device_memory(
                device, src_tensor_layout, tensor_shape, src_dtype, dst_dtype, layout, memory_config, optional_tile);

        if (can_borrow) {
            return Tensor::from_borrowed_data(host_buffer.view_as<T>(), tensor_shape, host_buffer.pin(), optional_tile);
        }

        if (dry_run) {
            return Tensor(HostTensor::allocate_for_overwrite(TensorSpec(tensor_shape, dst_tensor_layout)));
        }
        return Tensor::from_span(
            ttsl::make_const_span(host_buffer.view_as<T>()),
            tt::tt_metal::TensorSpec(tensor_shape, dst_tensor_layout),
            nullptr,
            std::nullopt,
            static_cast<T>(pad_value));
    };

    switch (src_dtype) {
        case DataType::BFLOAT8_B:
        case DataType::BFLOAT4_B: return create_tensor_from_host_buffer.operator()<float>();
        case DataType::UINT32: return create_tensor_from_host_buffer.operator()<uint32_t>();
        case DataType::INT32: return create_tensor_from_host_buffer.operator()<int32_t>();
        case DataType::UINT8: return create_tensor_from_host_buffer.operator()<uint8_t>();
        case DataType::INT8: return create_tensor_from_host_buffer.operator()<int8_t>();
        case DataType::UINT16: return create_tensor_from_host_buffer.operator()<uint16_t>();
        case DataType::FLOAT32: return create_tensor_from_host_buffer.operator()<float>();
        case DataType::BFLOAT16: return create_tensor_from_host_buffer.operator()<bfloat16>();
        default: TT_THROW("Unsupported data type");
    }
}

DataType compute_host_dtype(ttnn::PyDType src_dtype, const DataType& dst_dtype, bool is_sharded) {
    auto to_ttnn_dtype = [](ttnn::PyDType type) {
        switch (type) {
            case ttnn::PyDType::FLOAT32: return DataType::FLOAT32;
            case ttnn::PyDType::BFLOAT16: return DataType::BFLOAT16;
            case ttnn::PyDType::INT32: return DataType::INT32;
            case ttnn::PyDType::INT8: return DataType::INT8;
            case ttnn::PyDType::UINT32: return DataType::UINT32;
            case ttnn::PyDType::UINT8: return DataType::UINT8;
            case ttnn::PyDType::UINT16: return DataType::UINT16;
            case ttnn::PyDType::BOOL: return DataType::UINT8;
            case ttnn::PyDType::UINT64:
            case ttnn::PyDType::FLOAT64:
            case ttnn::PyDType::FLOAT16:
            case ttnn::PyDType::INT64:
            case ttnn::PyDType::INT16:
            default: return DataType::INVALID;
        }
        ttsl::unreachable();
    };

    // Block formats are packed from a plain host buffer. MX goes through FLOAT32 because the MX packers only
    // take float, and a BFLOAT16 hop would round twice.
    const DataType mapped_dst_type = (dst_dtype == DataType::BFLOAT4_B or dst_dtype == DataType::BFLOAT8_B)
                                         ? DataType::BFLOAT16
                                         : (is_mx(dst_dtype) ? DataType::FLOAT32 : dst_dtype);

    if (to_ttnn_dtype(src_dtype) == DataType::INVALID) {
        return mapped_dst_type;
    }

    if (is_sharded && get_datatype_tile_size(dst_dtype) != get_datatype_tile_size(to_ttnn_dtype(src_dtype))) {
        // Sharded typecast does not support conversion between tensors with types of different tile size:
        // See explicit assertion in the `TypecastShardedProgramFactory::create` method implementation.
        return mapped_dst_type;
    }

    return to_ttnn_dtype(src_dtype);  // borrow pytensor by default.
}
}  // namespace

namespace ttnn {

Tensor convert_python_tensor_to_tt_tensor(
    const ttnn::Shape& tensor_shape,
    DataType dst_dtype,
    Layout layout,
    const std::optional<Tile>& optional_tile,
    const MemoryConfig& memory_config,
    ttnn::PyDType src_data_type,
    const std::function<HostBuffer(DataType)>& get_host_tensor,
    std::optional<distributed::MeshDevice*> device,
    std::optional<ttnn::QueueId> cq_id,
    const ttnn::distributed::TensorToMesh* mesh_mapper,
    std::optional<float> pad_value,
    bool preserve_nan_values,
    bool col_tilize,
    bool enable_bfloat_opt) {
    ZoneScoped;
    if (dst_dtype == DataType::BFLOAT8_B || dst_dtype == DataType::BFLOAT4_B) {
        TT_FATAL(layout == Layout::TILE, "Layout must be Layout::TILE for bfloat8_b or bfloat4_b!");
    }
    if (is_mx(dst_dtype)) {
        TT_FATAL(layout == Layout::TILE, "Layout must be Layout::TILE for {}!", dst_dtype);
    }
    GraphTracker::instance().track_function_start(
        "ttnn::convert_python_tensor_to_tt_tensor",
        dst_dtype,
        layout,
        optional_tile,
        memory_config,
        device,
        cq_id,
        mesh_mapper,
        pad_value);

    auto host_dtype = compute_host_dtype(src_data_type, dst_dtype, memory_config.is_sharded());
    if (col_tilize) {
        host_dtype = DataType::FLOAT32;
    }
    auto host_buffer = get_host_tensor(host_dtype);

    ttnn::Shape effective_shape = tensor_shape;
    if (col_tilize) {
        // Transpose the last two dims of the float32 host buffer by creating a new
        // buffer and replacing host_buffer, so that BFP exponent grouping happens
        // along columns instead of rows.
        auto rank = tensor_shape.rank();
        TT_FATAL(rank >= 2, "col_tilize requires tensor rank >= 2, got {}", rank);
        TT_FATAL(
            dst_dtype == DataType::BFLOAT8_B || dst_dtype == DataType::BFLOAT4_B,
            "col_tilize requires BFP dtype (BFLOAT8_B or BFLOAT4_B)");

        const auto K = tensor_shape[-2];
        const auto N = tensor_shape[-1];
        size_t batch_size = 1;
        for (size_t i = 0; i < rank - 2; ++i) {
            batch_size *= tensor_shape[i];
        }

        const float* src = host_buffer.view_as<float>().data();
        std::vector<float> transposed(batch_size * K * N);
        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
                for (size_t j = 0; j < static_cast<size_t>(K); ++j) {
                    transposed[(b * N * K) + (i * K) + j] = src[(b * K * N) + (j * N) + i];
                }
            }
        }
        host_buffer = HostBuffer(std::move(transposed));

        // Build transposed shape: swap last two dims
        std::vector<uint32_t> new_dims;
        new_dims.reserve(rank);
        for (size_t i = 0; i < rank - 2; ++i) {
            new_dims.push_back(tensor_shape[i]);
        }
        new_dims.push_back(N);
        new_dims.push_back(K);
        effective_shape = ttnn::Shape(ttsl::Span<const uint32_t>(new_dims.data(), new_dims.size()));
    }

    Tensor output = create_tt_tensor_from_host_data(
        host_buffer,
        host_dtype,
        dst_dtype,
        layout,
        effective_shape,
        memory_config,
        optional_tile,
        pad_value.value_or(0.0f),
        mesh_mapper,
        cq_id,
        device.value_or(nullptr),
        preserve_nan_values,
        enable_bfloat_opt);

    auto set_layout = [&](Layout target) {
        if (output.layout() != target) {
            output =
                ttnn::to_layout(output, target, std::nullopt, memory_config, std::nullopt, pad_value.value_or(0.0f));
        }
    };

    if (device) {
        output = output.to_device(device.value(), memory_config, cq_id);

        if (output.dtype() != dst_dtype) {
            // Need to perform final data conversion on device, typecast requires TILE layout.
            set_layout(Layout::TILE);
            output = ttnn::typecast(output, dst_dtype);
        }

        set_layout(layout);
    } else {
        set_layout(layout);
    }

    TT_FATAL(output.dtype() == dst_dtype, "Output dtype mismatch. Expected: {}, Got: {}", dst_dtype, output.dtype());
    GraphTracker::instance().track_function_end(output);
    return output;
}

}  // namespace ttnn
