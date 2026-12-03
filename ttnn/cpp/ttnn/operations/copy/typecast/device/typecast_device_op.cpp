// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "typecast_device_op.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operation.hpp"

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::prim {

bool row_major_page_elements_match(const TensorSpec& input_spec, const TensorSpec& output_spec) {
    const auto elements_per_page = [](const TensorSpec& spec) {
        return spec.compute_page_size_bytes() / tt::datum_size(cb_dataformat_for(spec.data_type()));
    };
    return elements_per_page(input_spec) == elements_per_page(output_spec);
}

namespace {
bool can_use_sharded_optimized_factory(const TypecastParams& args, const TypecastInputs& tensor_args) {
    const auto& input = tensor_args.input;
    if (!input.shard_spec().has_value()) {
        return false;
    }
    const auto& shard_spec = input.shard_spec().value();

    tt::DataFormat act_df = cb_dataformat_for(args.input_dtype);
    tt::DataFormat out_df = cb_dataformat_for(args.output_dtype);

    if (tt::tile_size(act_df) != tt::tile_size(out_df)) {
        return false;
    }

    // Sharded optimized factory requires input buffer to be in L1.
    if (input.memory_config().buffer_type() == BufferType::DRAM) {
        return false;
    }
    // Sharded optimized factory also requires the effective output buffer to be in L1.
    // If the caller configures a DRAM output, fall back to a non-optimized factory.

    if (args.output_memory_config.buffer_type() == BufferType::DRAM) {
        return false;
    }
    // Input and output DFBs are borrowed from the shards, so both must share one shard layout.
    if (args.output_memory_config.memory_layout() != input.memory_config().memory_layout() ||
        args.output_memory_config.shard_spec() != input.shard_spec()) {
        return false;
    }

    // BFP and MX tiles have no per-datum size (datum_size() throws); their shards are whole tiles.
    if (args.input_dtype != DataType::BFLOAT8_B && args.input_dtype != DataType::BFLOAT4_B &&
        !is_mx(args.input_dtype)) {
        const uint32_t l1_alignment =
            tt::tt_metal::experimental::get_device_properties(*input.device()).node_local_mem_alignment();
        if ((shard_spec.shape[1] * tt::datum_size(act_df)) % l1_alignment != 0) {
            return false;
        }
        size_t shard_size_in_bytes = shard_spec.shape[0] * shard_spec.shape[1] * tt::datum_size(act_df);
        if (shard_size_in_bytes % tt::tile_size(act_df) != 0) {
            return false;
        }
    }

    return !args.sub_core_grids
                .has_value();  // Typecast operation has no sub_core_grids support for optimized 2D sharded input path.
}
}  // namespace

TypecastDeviceOperation::program_factory_t TypecastDeviceOperation::select_program_factory(
    const TypecastParams& args, const TypecastInputs& tensor_args) {
    if (args.output_layout.value_or(tensor_args.input.layout()) != tensor_args.input.layout()) {
        log_debug(tt::LogOp, "Using TypecastLayoutChangeProgramFactory");
        return TypecastLayoutChangeProgramFactory{};
    }
    if (tensor_args.input.is_sharded()) {
        if (can_use_sharded_optimized_factory(args, tensor_args)) {
            log_debug(tt::LogOp, "Using TypecastShardedProgramFactory");
            return TypecastShardedProgramFactory{};
        }
        log_debug(tt::LogOp, "Using TypecastProgramFactory");
        return TypecastProgramFactory{};
    }
    if (args.sub_core_grids.has_value()) {
        log_debug(tt::LogOp, "Using TypecastSubgridProgramFactory");
        return TypecastSubgridProgramFactory{};
    }

    if (tensor_args.input.layout() == Layout::ROW_MAJOR) {
        log_debug(tt::LogOp, "Using TypecastRowMajorChunkedProgramFactory");
        return TypecastRowMajorChunkedProgramFactory{};
    }

    log_debug(tt::LogOp, "Using TypecastProgramFactory");
    return TypecastProgramFactory{};
}

void TypecastDeviceOperation::validate_on_program_cache_miss(
    const TypecastParams& args, const TypecastInputs& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto& preallocated_output_tensor = tensor_args.preallocated_output;

    auto out_memory_config = args.output_memory_config;
    if (preallocated_output_tensor.has_value()) {
        out_memory_config = preallocated_output_tensor->memory_config();
    }

    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "Typecast operation requires input to be on Device. Input storage type: {}",
        static_cast<int>(input_tensor.storage_type()));

    TT_FATAL(
        input_tensor.is_allocated(),
        "Operands to Typecast need to be allocated in buffers on the device. Buffer is null.");

    // Quasar: UInt32/UInt16 are not supported DFB formats (is_supported_quasar, tt_backend_api_types.cpp), and
    // the generic Quasar typecast LLK path has no uint32/uint16 store mode. Remapping the output DFB to the
    // byte-size-equal RawUInt32/RawUInt16 lets the program build but the SFPU->pack conversion produces WRONG
    // values (verified: all-zero for uint32, bit-garbage for uint16). Reject here with a clear message instead
    // of silent wrong output. Cast to INT32 instead (supported on Quasar), or add a uint32/uint16 SFPU store
    // mode to the Quasar LLK. INT32/FLOAT32/BFLOAT16 outputs are unaffected.
    TT_FATAL(
        !(input_tensor.device()->arch() == tt::ARCH::QUASAR &&
          (args.output_dtype == DataType::UINT32 || args.output_dtype == DataType::UINT16)),
        "Typecast to {} is not supported on Quasar (no uint32/uint16 LLK store mode); cast to INT32 instead.",
        args.output_dtype);

    // MX data formats exist in TILE layout only, so both the input and the output must be TILE. The unpacker
    // expands MX to Float16_b and the packer converts back (the same as bf16 <-> MX in binary_ng), so
    // MX <-> bf16 / fp32 / MX goes through the plain copy + typecast_tile kernel. MX to or from an integer or
    // fp8 type is not validated: reject it.
    if (is_mx(args.input_dtype) || is_mx(args.output_dtype)) {
        TT_FATAL(
            input_tensor.layout() == Layout::TILE && args.output_layout.value_or(Layout::TILE) == Layout::TILE,
            "Typecast with an MX data format requires TILE layout (input dtype {}, output dtype {}, input layout {}, "
            "output layout {})",
            args.input_dtype,
            args.output_dtype,
            input_tensor.layout(),
            args.output_layout.value_or(input_tensor.layout()));
        const auto mx_partner_ok = [](DataType dt) {
            return is_mx(dt) || dt == DataType::BFLOAT16 || dt == DataType::FLOAT32;
        };
        TT_FATAL(
            mx_partner_ok(args.input_dtype) && mx_partner_ok(args.output_dtype),
            "Typecast supports an MX data format only to or from bfloat16, float32 or another MX format "
            "(input dtype {}, output dtype {}); convert integer / fp8 types through bfloat16 first",
            args.input_dtype,
            args.output_dtype);
    }

    if (args.output_layout.value_or(input_tensor.layout()) != input_tensor.layout()) {
        if (preallocated_output_tensor.has_value()) {
            const auto& output = preallocated_output_tensor.value();
            TT_FATAL(
                output.logical_shape() == input_tensor.logical_shape() && output.layout() == args.output_layout &&
                    output.dtype() == args.output_dtype,
                "Typecast preallocated output must be {} {} with shape {}, got {}",
                args.output_dtype,
                args.output_layout.value(),
                input_tensor.logical_shape(),
                output.tensor_spec());
        }
        TT_FATAL(
            can_fuse_typecast_layout_change(input_tensor, compute_output_specs(args, tensor_args)),
            "Typecast cannot change layout from {} to {} for input {} in one pass",
            input_tensor.layout(),
            args.output_layout.value(),
            input_tensor.tensor_spec());
        return;
    }

    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        TT_FATAL(
            args.sub_core_grids.has_value() == false,
            "Typecast operation does not support sub_core_grids when input tensor is in Row-Major layout.");

        // RM chunked factory: only inner-H may be padded on input; outer-dim or output inner-W
        // padding would alias padding into the output. h_logical>0 guards a kernel divide by zero.
        if (!input_tensor.is_sharded() && !args.sub_core_grids.has_value()) {
            const auto& logical = input_tensor.logical_shape();
            const auto& in_padded = input_tensor.padded_shape();
            const auto out_padded =
                preallocated_output_tensor.has_value() ? preallocated_output_tensor->padded_shape() : logical;
            const uint32_t rank = logical.rank();
            // Zero-volume tensors fall through to skip_launch; only guard non-empty RM inputs.
            TT_FATAL(
                rank < 2 || logical[rank - 2] > 0 || logical.volume() == 0,
                "Typecast RM requires logical rank-2 dim > 0 (got {})",
                logical);
            for (int i = 0; i + 2 < static_cast<int>(rank); ++i) {
                TT_FATAL(
                    in_padded[i] == logical[i] && out_padded[i] == logical[i],
                    "Typecast RM does not support outer-dim padding (dim {}): logical={} input_padded={} "
                    "output_padded={}",
                    i,
                    logical[i],
                    in_padded[i],
                    out_padded[i]);
            }
            TT_FATAL(
                rank < 1 || out_padded[-1] == logical[-1],
                "Typecast RM does not support inner-W padding on output: logical W={} output_padded W={}",
                logical[-1],
                out_padded[-1]);
        }
    }

    if (input_tensor.layout() == Layout::ROW_MAJOR && out_memory_config != input_tensor.memory_config()) {
        const auto output_spec = compute_output_specs(args, tensor_args);
        TT_FATAL(
            row_major_page_elements_match(input_tensor.tensor_spec(), output_spec),
            "Typecast ROW_MAJOR requires matching page widths, got input {} B and output {} B pages",
            input_tensor.tensor_spec().compute_page_size_bytes(),
            output_spec.compute_page_size_bytes());
    }

    if (input_tensor.is_sharded()) {
        const uint32_t l1_alignment =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
        const uint32_t page_size_bytes = input_tensor.mesh_buffer().page_size();
        TT_FATAL(
            page_size_bytes == input_tensor.mesh_buffer().aligned_page_size(),
            "Typecast operation requires sharded input tensor page size ({} bytes) to be aligned to L1 ({} bytes)",
            page_size_bytes,
            l1_alignment);
    }

    if (preallocated_output_tensor.has_value()) {
        TT_FATAL(
            preallocated_output_tensor.value().logical_shape() == input_tensor.logical_shape(),
            "Typecast operation requires input and preallocated output logical shapes to match. Input shape: {}, "
            "Preallocated output shape: {}",
            input_tensor.logical_shape(),
            preallocated_output_tensor.value().logical_shape());
        TT_FATAL(
            preallocated_output_tensor.value().layout() == input_tensor.layout(),
            "Typecast operation requires input and output layouts to match. Input layout: {}, Output layout: {}",
            input_tensor.layout(),
            preallocated_output_tensor.value().layout());
        TT_FATAL(
            input_tensor.layout() != Layout::TILE || input_tensor.is_sharded() ||
                preallocated_output_tensor.value().padded_shape() == input_tensor.padded_shape() ||
                (!operations::data_movement::padding_tiles_precede_data(input_tensor) &&
                 !operations::data_movement::has_non_default_tile_padding(preallocated_output_tensor.value())),
            "Typecast operation copies tiles in order, so an interleaved preallocated TILE output needs the input's "
            "padded shape. Input padded shape: {}, Preallocated output padded shape: {}",
            input_tensor.padded_shape(),
            preallocated_output_tensor.value().padded_shape());
    }
}

tt::tt_metal::TensorSpec TypecastDeviceOperation::compute_output_specs(
    const TypecastParams& args, const TypecastInputs& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }

    const Layout output_layout = args.output_layout.value_or(tensor_args.input.layout());

    const Shape output_shape = tensor_args.input.logical_shape();
    // The row-major factory maps logical rows to padded pages on both sides, so only TILE needs this, and only when a
    // whole padding tile comes before a data tile.
    if (args.output_memory_config.is_sharded() || output_layout != Layout::TILE ||
        !operations::data_movement::padding_tiles_precede_data(tensor_args.input)) {
        return tt::tt_metal::TensorSpec(
            output_shape, TensorLayout(args.output_dtype, output_layout, args.output_memory_config));
    }
    // Interleaved tiles are copied in order, so the output keeps the input's padded shape: whole padding tiles
    // before data tiles would otherwise shift every later tile row.
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            args.output_dtype,
            PageConfig(output_layout),
            args.output_memory_config,
            output_shape,
            tensor_args.input.padded_shape()));
}

Tensor TypecastDeviceOperation::create_output_tensors(const TypecastParams& args, const TypecastInputs& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return *tensor_args.preallocated_output;
    }
    return ttnn::create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input.device());
}

ttsl::hash::hash_t TypecastDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    if (!typecast_rm_chunked_is_shape_free(args, tensor_args)) {
        // The flag stays out of the full hash. Where it has no effect, the
        // program is the same either way. A new field must be copied here too.
        static_assert(reflect::size<TypecastParams>() == 9);
        const TypecastParams without_flag{
            .input_dtype = args.input_dtype,
            .output_dtype = args.output_dtype,
            .output_memory_config = args.output_memory_config,
            .fp32_dest_acc_en = args.fp32_dest_acc_en,
            .preserve_fp32_precision = args.preserve_fp32_precision,
            .bfp8_pack_precise = args.bfp8_pack_precise,
            .sub_core_grids = args.sub_core_grids,
            .output_layout = args.output_layout};
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<TypecastDeviceOperation>, without_flag, tensor_args);
    }
    // A shape-free call is one the row-major factory serves, which means an
    // interleaved row-major input without sub_core_grids or a layout change.
    TT_ASSERT(std::holds_alternative<TypecastRowMajorChunkedProgramFactory>(select_program_factory(args, tensor_args)));
    // The kernels take the row counts at run time. The row width sets the page
    // sizes, and with fewer rows than cores the core set follows the row count,
    // so those stay in the key.
    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint32_t num_rows = input.physical_volume() / input.padded_shape()[-1];
    const uint32_t rows_key = num_rows >= grid.x * grid.y ? 0 : num_rows;
    return tt::tt_metal::operation::hash_operation<TypecastDeviceOperation>(
        args,
        input.dtype(),
        input.memory_config(),
        input.logical_shape().rank(),
        input.padded_shape()[-1],
        input.tensor_spec().page_config(),
        input.tensor_spec().tensor_layout().get_alignment(),
        rows_key);
}

bool TypecastDeviceOperation::skip_launch(
    const operation_attributes_t& /*attributes*/,
    const tensor_args_t& /*tensor_args*/,
    const tensor_return_value_t& tensor_return_value) {
    return tensor_return_value.logical_shape().volume() == 0;
}

}  // namespace ttnn::prim

namespace ttnn::prim {
Tensor typecast(
    const Tensor& input,
    DataType output_dtype,
    const MemoryConfig& output_memory_config,
    bool fp32_dest_acc_en,
    bool preserve_fp32_precision,
    bool bfp8_pack_precise,
    const std::optional<Tensor>& preallocated_output,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<Layout>& output_layout,
    bool runtime_shapes) {
    return ttnn::device_operation::launch<TypecastDeviceOperation>(
        TypecastParams{
            .input_dtype = input.dtype(),
            .output_dtype = output_dtype,
            .output_memory_config = output_memory_config,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .preserve_fp32_precision = preserve_fp32_precision,
            .bfp8_pack_precise = bfp8_pack_precise,
            .sub_core_grids = sub_core_grids,
            .output_layout = output_layout,
            .runtime_shapes = runtime_shapes,
        },
        TypecastInputs{.input = input, .preallocated_output = preallocated_output});
}
}  // namespace ttnn::prim
