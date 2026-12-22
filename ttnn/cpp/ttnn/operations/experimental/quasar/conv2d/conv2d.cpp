// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>  // std::getenv (TT_METAL_QSR_CONV_SPLIT_PROGRAM Option-B two-program split)
#include <optional>
#include <string>
#include <utility>

#include <tt-metalium/mesh/allocator.hpp>  // Allocator::get_bank_size (real L1 bank, not nominal l1_size_per_core)
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/data_formats/data_format.hpp>  // tt::tile_size (DFB ring-extent cap for no-spill conv)
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <fmt/format.h>

#include "tt-metalium/utils/math.hpp"
#include "ttnn/operations/sliding_window/op_slicing/op_slicing.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/conv2d.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/conv2d_force.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_supported.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/conv2d_device_operation.hpp"
#include "ttnn/operations/experimental/quasar/reshape_view/reshape.hpp"
#include "ttnn/operations/experimental/quasar/to_layout/to_layout_op.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_op_program_factory_common.hpp"  // get_cb_info (L1-fit correction)
#include "ttnn/operations/conv/conv2d/prepare_conv2d_weights.hpp"
#include "ttnn/operations/data_movement/move/move.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/experimental/quasar/matmul/matmul.hpp"
#include "ttnn/operations/experimental/quasar/matmul/device/config/matmul_program_config_types.hpp"
#include "ttnn/operations/experimental/quasar/halo/halo.hpp"
#include "ttnn/operations/experimental/quasar/tilize/tilize.hpp"
#include "ttnn/operations/experimental/quasar/move/move.hpp"
#include "ttnn/operations/experimental/quasar/pad/pad.hpp"
#include "ttnn/operations/experimental/quasar/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/experimental/quasar/to_device/to_device.hpp"
#include "ttnn/operations/experimental/quasar/op_slicing/op_slicing.hpp"
#include "ttnn/operations/sliding_window/sliding_window.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

namespace ttnn::operations::conv {
// get_conv_padded_input_shape_and_mem_config has external linkage but is not declared in
// conv2d_utils.hpp (only used within conv2d_utils.cpp originally). Forward-declare it so the quasar
// shard_or_reshard fork can reuse it; resolves against conv2d_utils.cpp at link time.
std::tuple<ttnn::Shape, ttnn::MemoryConfig, bool> get_conv_padded_input_shape_and_mem_config(
    MeshDevice* device,
    const ttnn::Tensor& input_tensor_,
    const Conv2dConfig& conv_config,
    uint32_t batch_size,
    uint32_t height,
    uint32_t width,
    uint32_t in_channels,
    uint32_t out_channels,
    bool is_mm_conv);
}  // namespace ttnn::operations::conv

namespace ttnn::operations::experimental::quasar::detail {

// Shared conv host infrastructure (conv2d_utils.hpp, prepare_conv2d_weights.hpp) is reused from the
// original conv namespaces; bring it into scope so this impl's bare references resolve unchanged.
using namespace ttnn::operations::conv;          // conv2d_utils helpers (get_conv_configs, determine_*, ...)
using namespace ttnn::operations::conv::conv2d;  // prepare_conv2d_weights helpers, get_conv2d_slice_attr
using ttnn::operations::sliding_window::ParallelConfig;  // return/locals of shard_or_reshard fork

using ttnn::operations::experimental::quasar::Conv2dResult;
using ttnn::operations::experimental::quasar::Conv2dResultWithOptions;
using Result = Conv2dResult;
using ResultWithOptions = Conv2dResultWithOptions;

// Mirrors to_layout_op.cpp::requires_padding_change for a RM->TILE conversion: true when tiling the
// tensor would change its padded shape (i.e. needs val-padding, not just a layout repack).
static bool conv_act_requires_tile_padding_qsr(const ttnn::Tensor& tensor) {
    tt::tt_metal::PageConfig page_config = tt::tt_metal::PageConfig(Layout::TILE);
    if (tensor.layout() == Layout::TILE) {
        page_config = tt::tt_metal::PageConfig(Layout::TILE, tensor.tensor_spec().tile());
    }
    tt::tt_metal::TensorSpec padded_spec(
        tensor.padded_shape(), tt::tt_metal::TensorLayout(tensor.dtype(), page_config, tensor.memory_config()));
    return tensor.padded_shape() != padded_spec.padded_shape();
}

// Quasar variant of conv2d_utils::tilize_with_optional_deallocation. The original converts the conv
// activation to TILE via core to_layout, which dispatches the ORIGINAL tilize kernel. Both the common
// (already tile-aligned) case and the genuinely-needs-padding case are kept in the quasar tree: quasar
// tilize for the aligned case, and quasar to_layout for the padding case (which internally does quasar
// pad + tilize — the val-padding equivalent — including the height-sharded RM path where the activation
// height isn't a tile multiple, e.g. the 1x1 mm_conv at 28x28: 784 -> 800). This replaces the old shared
// tilize_with_val_padding fallback, which dispatched the generic pad op -> DataMovementKernel (unsupported
// on Quasar). Mirrors the block/width-sharded mm_conv tilize in the is_mm_conv branch below.
static void tilize_with_optional_deallocation_qsr(ttnn::Tensor& input_tensor_on_device, bool deallocate) {
    if (input_tensor_on_device.layout() == Layout::TILE) {
        return;
    }
    ttnn::Tensor input_tensor_tilized =
        conv_act_requires_tile_padding_qsr(input_tensor_on_device)
            ? ttnn::operations::experimental::quasar::to_layout(input_tensor_on_device, Layout::TILE)
            : ttnn::operations::experimental::quasar::tilize(input_tensor_on_device);
    if (deallocate) {
        input_tensor_on_device.deallocate(/*force*/ true);
    }
    input_tensor_on_device = std::move(input_tensor_tilized);
}

// Relocate a (0,0)-anchored CoreRangeSet onto the same-shaped ranges whose top-left is `offset`. The
// shared conv host helpers (get_conv_padded_input_shape_and_mem_config, determine_*_parallel_config)
// always build shard grids from (0,0); this shifts them onto conv_config.core_grid's origin so the
// conv's activation/output shards — and therefore the program factory's kernel placement, which follows
// the input shard grid — land on the requested cores instead of always starting at (0,0). No-op when
// offset == (0,0), so the default-grid path is unchanged.
static CoreRangeSet offset_core_range_set_qsr(const CoreRangeSet& crs, const CoreCoord& offset) {
    if (offset.x == 0 && offset.y == 0) {
        return crs;
    }
    std::vector<CoreRange> ranges;
    ranges.reserve(crs.ranges().size());
    for (const CoreRange& r : crs.ranges()) {
        ranges.emplace_back(
            CoreCoord(r.start_coord.x + offset.x, r.start_coord.y + offset.y),
            CoreCoord(r.end_coord.x + offset.x, r.end_coord.y + offset.y));
    }
    return CoreRangeSet(ranges);
}

// Rebuild a sharded MemoryConfig with its shard grid relocated to `offset` (shape/shard-shape preserved).
static ttnn::MemoryConfig offset_sharded_mem_config_qsr(const ttnn::MemoryConfig& mem_config, const CoreCoord& offset) {
    if ((offset.x == 0 && offset.y == 0) || !mem_config.shard_spec().has_value()) {
        return mem_config;
    }
    const auto& shard_spec = mem_config.shard_spec().value();
    return tt::tt_metal::MemoryConfig(
        mem_config.memory_layout(),
        mem_config.buffer_type(),
        tt::tt_metal::ShardSpec(
            offset_core_range_set_qsr(shard_spec.grid, offset), shard_spec.shape, shard_spec.orientation));
}

// Quasar variant of conv2d_utils::shard_or_reshard_tensor_if_required. Mirrors the shared function but
// routes the per-conv input pad / reshard / reallocation through the QUASAR pad / to_memory_config / move
// (hence the quasar reshard + interleaved<->sharded kernels). The BLOCK_SHARDED mm-conv tilize workaround
// (#13979) keeps the core to_layout, which quasar tilize does not yet replicate for block-sharded inputs.
// Shared decision helpers (get_conv_padded_input_shape_and_mem_config, flatten_4d_shape, ...) are reused.
static std::tuple<ttnn::Tensor, ParallelConfig, ParallelConfig> shard_or_reshard_tensor_if_required_qsr(
    MeshDevice* device,
    const ttnn::Tensor& input_tensor_,
    const Conv2dConfig& conv_config,
    uint32_t batch_size,
    uint32_t height,
    uint32_t width,
    uint32_t in_channels,
    uint32_t out_channels,
    bool is_mm_conv,
    bool auto_shard) {
    ttnn::Tensor input_tensor = input_tensor_;  // tensor to return
    bool input_tensor_on_device = ttnn::is_device_tensor(input_tensor_);
    auto compute_grid_size = device->compute_with_storage_grid_size();

    auto [input_padded_shape, input_tensor_sharded_memory_config, needs_shard_or_reshard] =
        get_conv_padded_input_shape_and_mem_config(
            device, input_tensor_, conv_config, batch_size, height, width, in_channels, out_channels, is_mm_conv);

    // Honor the OFFSET of conv_config.core_grid (the shared helper honors only its size, always anchoring
    // at (0,0)). Shift the activation shard grid onto that origin so the conv runs on the requested cores
    // — e.g. a 2-core sub-grid at logical y=1 on a small (emulated) device. For HEIGHT_SHARDED the output
    // parallel config == the input parallel config, so this offset propagates to the output shard (and
    // thus the program factory's placement) automatically.
    //
    // Apply it ONLY on the path where the shared helper actually anchors at (0,0):
    //   - Skip when override_sharding_config is set: get_conv_padded_input_shape_and_mem_config then builds
    //     parallel_config directly from conv_config.core_grid (conv2d_utils.cpp), so the returned config is
    //     ALREADY at the requested origin — offsetting again lands one grid-start too far (or off the device).
    //   - Skip when !needs_shard_or_reshard: the helper returns the tensor's ACTUAL memory_config, so an
    //     offset would describe a grid the input tensor is not on (no reshard is performed to move it).
    // (#51270 item 1 — the offset was previously applied unconditionally, double-shifting both cases.)
    if (needs_shard_or_reshard && !conv_config.override_sharding_config) {
        const CoreCoord core_grid_offset = conv_config.core_grid.has_value()
                                               ? conv_config.core_grid.value().bounding_box().start_coord
                                               : CoreCoord{0, 0};
        input_tensor_sharded_memory_config =
            offset_sharded_mem_config_qsr(input_tensor_sharded_memory_config, core_grid_offset);
    }

    ParallelConfig parallel_config = {
        .grid = input_tensor_sharded_memory_config.shard_spec().value().grid,
        .shard_scheme = input_tensor_sharded_memory_config.memory_layout(),
        .shard_orientation = input_tensor_sharded_memory_config.shard_spec().value().orientation};

    auto output_compute_grid_size = get_output_compute_grid_size(compute_grid_size, conv_config, parallel_config);
    ParallelConfig output_parallel_config = determine_output_parallel_config(
        parallel_config, output_compute_grid_size, out_channels, parallel_config.shard_orientation, is_mm_conv);

    // We can have flat and unflattened (n, h, w, c) tensors here
    const auto flattened_input_shape = flatten_4d_shape(input_tensor.logical_shape());
    const auto flattened_padded_input_shape = flatten_4d_shape(input_tensor.padded_shape());

    input_tensor = ttnn::operations::experimental::quasar::reshape(
        input_tensor, flattened_input_shape, flattened_padded_input_shape);
    const ttnn::Shape& input_shape = flattened_input_shape;

    if (needs_shard_or_reshard) {
        uint32_t tensor_height = input_shape[2];
        uint32_t tensor_width = input_shape[3];
        if (!input_tensor_on_device) {
            if (input_padded_shape[-2] != tensor_height || input_padded_shape[-1] != tensor_width) {
                input_tensor = ttnn::operations::experimental::quasar::pad(
                    input_tensor,
                    ttnn::Array4D({input_shape[0], input_shape[1], input_padded_shape[-2], input_padded_shape[-1]}),
                    ttnn::Array4D({0, 0, 0, 0}),
                    0);
            }
        }

        // In case we are in auto sharded codepath and convolution maps to matmul
        // Skip sharding of the input tensor and run the matmul out of interleaved tensor.
        bool auto_shard_mm = auto_shard && is_mm_conv;
        if (input_tensor_on_device) {
            if (is_mm_conv && input_tensor.layout() == Layout::ROW_MAJOR &&
                parallel_config.shard_scheme != TensorMemoryLayout::HEIGHT_SHARDED) {
                // Workaround #13979 ttnn::tilize doesn't support BLOCK_SHARDED layout.
                // Route the (already tile-aligned) common case through quasar tilize so its kernels run
                // from the quasar tree; fall back to quasar to_layout only when val-padding is required.
                Tensor input_tensor_tilized =
                    conv_act_requires_tile_padding_qsr(input_tensor)
                        ? ttnn::operations::experimental::quasar::to_layout(input_tensor, Layout::TILE)
                        : ttnn::operations::experimental::quasar::tilize(input_tensor);
                if (conv_config.deallocate_activation && !input_tensor.memory_config().is_dram()) {
                    input_tensor.deallocate(/*force*/ true);
                    input_tensor_tilized = ttnn::operations::experimental::quasar::move(input_tensor_tilized);
                }
                input_tensor = input_tensor_tilized;
            }
            if (!auto_shard_mm) {
                ttnn::MemoryConfig input_tensor_sharded_memory_config_to_layout = input_tensor_sharded_memory_config;
                tt::tt_metal::Alignment alignment = {};
                if (!input_tensor.is_sharded()) {
                    // In case we need to run Interleaved2Sharded, adjust the shard spec,
                    // in order to get smaller allocation size of sharded buffer.
                    const auto& shard_spec = input_tensor_sharded_memory_config.shard_spec().value();
                    input_tensor_sharded_memory_config_to_layout = tt::tt_metal::MemoryConfig(
                        input_tensor_sharded_memory_config_to_layout.memory_layout(),
                        input_tensor_sharded_memory_config_to_layout.buffer_type(),
                        tt::tt_metal::ShardSpec(shard_spec.grid, shard_spec.shape, shard_spec.orientation));
                    alignment = tt::tt_metal::Alignment{shard_spec.shape[0], shard_spec.shape[1]};
                }
                Tensor resharded_input_tensor = ttnn::create_device_tensor(
                    tt::tt_metal::TensorSpec(
                        input_tensor.logical_shape(),
                        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
                            input_tensor.dtype(),
                            tt::tt_metal::PageConfig(input_tensor.layout()),
                            input_tensor_sharded_memory_config_to_layout,
                            alignment)),
                    input_tensor.device());
                ttnn::operations::experimental::quasar::to_memory_config(
                    input_tensor, input_tensor_sharded_memory_config_to_layout, std::nullopt, resharded_input_tensor);
                if (conv_config.deallocate_activation && !input_tensor.memory_config().is_dram()) {
                    input_tensor.deallocate(/*force*/ true);
                    resharded_input_tensor = ttnn::operations::experimental::quasar::move(resharded_input_tensor);
                }
                input_tensor = resharded_input_tensor;
            }
        } else {
            input_tensor = ttnn::operations::experimental::quasar::to_device(
                input_tensor, device, (auto_shard_mm ? ttnn::DRAM_MEMORY_CONFIG : input_tensor_sharded_memory_config));
        }
    }
    return {input_tensor, parallel_config, output_parallel_config};
}

// Quasar variant of determine_matmul_op_config_from_conv_op_config (conv2d_utils): builds the
// QUASAR matmul program config (ttnn::operations::experimental::quasar::matmul) so the 1x1-conv
// GEMM runs on the quasar matmul/linear instead of the original. Mirrors the shared helper
// field-for-field; the config structs are identical copies.
ttnn::operations::experimental::quasar::matmul::MatmulProgramConfig determine_matmul_op_config_from_conv_op_config_qsr(
    Conv2dParallelizationConfig conv_parallelization_config,
    Conv2dBlockConfig conv_blocking_config,
    bool height_sharded,
    const std::optional<ttnn::operations::unary::UnaryWithParam>& activation,
    bool transpose_mcast,
    uint32_t /*grid_size_along_c*/) {
    namespace qmm = ttnn::operations::experimental::quasar::matmul;
    if (height_sharded) {
        qmm::MatmulMultiCoreReuseMultiCast1DProgramConfig matmul_config = {
            .compute_with_storage_grid_size = conv_parallelization_config.grid_size,
            .in0_block_w = conv_blocking_config.act_block_w_ntiles,
            .out_subblock_h = conv_blocking_config.out_subblock_h_ntiles,
            .out_subblock_w = conv_blocking_config.out_subblock_w_ntiles,
            .out_block_h = conv_parallelization_config.per_core_out_matrix_height_ntile,
            .out_block_w = conv_parallelization_config.per_core_out_matrix_width_ntile,
            .per_core_M = conv_parallelization_config.per_core_out_matrix_height_ntile,
            .per_core_N = conv_parallelization_config.per_core_out_matrix_width_ntile,
            .fuse_batch = true,
            .mcast_in0 = false};
        if (activation.has_value()) {
            matmul_config.fused_activation = activation.value();
        }
        return matmul_config;
    }
    qmm::MatmulMultiCoreReuseMultiCastProgramConfig matmul_config = {
        .compute_with_storage_grid_size = conv_parallelization_config.grid_size,
        .in0_block_w = conv_blocking_config.act_block_w_ntiles,
        .out_subblock_h = conv_blocking_config.out_subblock_h_ntiles,
        .out_subblock_w = conv_blocking_config.out_subblock_w_ntiles,
        .out_block_h = conv_parallelization_config.per_core_out_matrix_height_ntile,
        .out_block_w = conv_parallelization_config.per_core_out_matrix_width_ntile,
        .per_core_M = conv_parallelization_config.per_core_out_matrix_height_ntile,
        .per_core_N = conv_parallelization_config.per_core_out_matrix_width_ntile,
        .transpose_mcast = transpose_mcast};
    if (activation.has_value()) {
        matmul_config.fused_activation = activation.value();
    }
    return matmul_config;
}

// ---- Quasar L1-fit correction for the shared conv L1 estimate ----
// The shared estimator (conv2d_utils calculate_L1_usage_for_conv_op -> get_cb_info) counts the block-sharded
// ACT_ROW_MAJOR CB as overlapped onto ACT (0 B) whenever the conv input and output data formats match. This port
// DEFERS that overlap: conv2d_op_sharded_program_factory.cpp gives ACT_ROW_MAJOR its own DFB sized like ACT (see
// "DEFER the optimization" there), so every block-sharded conv really needs one extra ACT-sized buffer. Both
// consumers of the estimate -- the auto-shard layout choice and the DRAM auto-slicer -- therefore undercount a
// block-sharded conv by act_block_h * act_block_w tiles: they pick BLOCK_SHARDED over a HEIGHT_SHARDED config
// that is really cheaper, and stop slicing one slice too early; the per-slice conv then fails at program creation
// with "Statically allocated dataflow buffers ... clash with L1 buffers" (#56622: yolov8 l-model.6.m-40 and
// l-model.22.cv3.1.0-40 on the 2-core emulator). The helpers below add the missing bytes to the fork's copies of
// those two decisions; the shared estimator is untouched. The auto-shard copy only overrides the shared choice when
// the corrected BLOCK_SHARDED footprint no longer fits the free L1, so every decision that fits stays identical.
//
// Mirrors the parallel/block-config derivation inside calculate_L1_usage_for_conv_op so the ACT page count is the
// one the factory sizes DFB_ACT_RM from (`cb(ACT).num_pages` entries of the ACT_ROW_MAJOR page size).
static uint32_t block_sharded_act_rm_extra_bytes_qsr(
    const MeshDevice& device,
    uint32_t batch_size,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t input_height,
    uint32_t input_width,
    uint32_t output_height,
    uint32_t output_width,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& dilation,
    uint32_t groups,
    bool enable_bias,
    DataType input_datatype,
    DataType output_datatype,
    Layout input_layout,
    const CoreCoord& compute_grid_size,
    bool is_mm_conv,
    const DeviceComputeKernelConfig& compute_config,
    const Conv2dConfig& conv_config,
    const std::optional<ttnn::MemoryConfig>& halo_input_memory_config = std::nullopt) {
    // A 1x1 / matmul-shaped conv never runs the sharded conv factory: conv2d_L1 routes it to
    // quasar matmul::linear (the `!mm_conv` branch below), so no ACT_ROW_MAJOR DFB exists to charge for.
    if (is_mm_conv || conv_config.shard_layout != TensorMemoryLayout::BLOCK_SHARDED) {
        return 0;
    }
    if (is_1d_depthwise_conv(groups, in_channels, out_channels, kernel_size[0], input_height, enable_bias)) {
        return 0;  // depthwise convs are height-sharded only
    }
    const ShardOrientation shard_orientation =
        conv_config.transpose_shards ? ShardOrientation::COL_MAJOR : ShardOrientation::ROW_MAJOR;
    const uint32_t input_channels_alignment = get_input_channels_alignment(
        TensorMemoryLayout::BLOCK_SHARDED,
        input_layout,
        false,
        is_mm_conv,
        std::nullopt,
        tt::tt_metal::experimental::get_device_properties(device).node_local_mem_alignment());
    const uint32_t in_channels_aligned = tt::round_up(in_channels, input_channels_alignment);
    const uint32_t output_channels_padded = tt::round_up(out_channels, tt::constants::TILE_WIDTH);
    const ttnn::Shape weights_shape(
        {1, 1, in_channels_aligned * kernel_size[0] * kernel_size[1], output_channels_padded});

    const ParallelConfig input_parallel_config =
        halo_input_memory_config.has_value()
            ? ParallelConfig{
                  .grid = halo_input_memory_config->shard_spec().value().grid,
                  .shard_scheme = halo_input_memory_config->memory_layout(),
                  .shard_orientation = halo_input_memory_config->shard_spec().value().orientation}
            : determine_parallel_config(
                  TensorMemoryLayout::BLOCK_SHARDED,
                  batch_size,
                  in_channels,
                  output_height,
                  output_width,
                  out_channels,
                  input_channels_alignment,
                  compute_grid_size,
                  shard_orientation,
                  !is_mm_conv,
                  true,
                  true,
                  conv_config.act_block_h_override);
    const CoreCoord output_compute_grid_size =
        get_output_compute_grid_size(compute_grid_size, conv_config, input_parallel_config);
    const ParallelConfig output_parallel_config = determine_output_parallel_config(
        input_parallel_config, output_compute_grid_size, out_channels, shard_orientation, is_mm_conv);
    const uint32_t in_channels_padded = tt::round_up(
        in_channels, get_num_cores_channels_from_parallel_config(input_parallel_config) * input_channels_alignment);
    auto [parallelization_config, block_config, conv_out_memory_config] = get_conv_configs(
        conv_config,
        compute_config,
        input_parallel_config,
        output_parallel_config,
        in_channels_padded,
        out_channels,
        batch_size,
        output_height,
        output_width,
        kernel_size,
        compute_grid_size,
        false,
        false);
    (void)conv_out_memory_config;
    const std::vector<ttnn::prim::CBInfo> cb_info = ttnn::prim::get_cb_info(
        device,
        compute_config,
        block_config,
        parallelization_config,
        weights_shape,
        kernel_size,
        {input_height, input_width},
        dilation,
        conv_config,
        input_datatype,
        output_datatype,
        {0, 0},
        output_width,
        enable_bias,
        false,
        false,
        in_channels_padded);
    const ttnn::prim::CBInfo& act = ttnn::prim::get_cb_info_by_name(cb_info, ttnn::prim::Conv2dCb::ACT);
    const ttnn::prim::CBInfo& act_rm =
        ttnn::prim::get_cb_info_by_name(cb_info, ttnn::prim::Conv2dCb::ACT_ROW_MAJOR_BFLOAT16);
    // Overlapped (0 pages) in the shared estimate, but materialised ACT-sized by this port's factory.
    return act_rm.num_pages == 0 ? act.num_pages * act_rm.page_size : 0;
}

// Quasar variant of conv2d_utils::determine_conv_config_for_auto_shard: the same selection rule, but the
// BLOCK_SHARDED candidate is charged for the un-overlapped ACT_ROW_MAJOR DFB this port allocates.
static Conv2dConfig determine_conv_config_for_auto_shard_qsr(
    const MeshDevice& device,
    const Conv2dConfig& conv_config,
    bool is_mm_conv,
    uint32_t batch_size,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t output_height,
    uint32_t output_width,
    uint32_t /*weights_width*/,
    uint32_t input_height,
    uint32_t input_width,
    const CoreCoord& compute_grid_size,
    Layout input_layout,
    DataType input_datatype,
    DataType output_datatype,
    std::optional<const MemoryConfig> input_memory_config,
    const std::array<uint32_t, 2>& kernel_size,
    const std::array<uint32_t, 2>& stride,
    const std::array<uint32_t, 2>& dilation,
    const std::array<uint32_t, 4>& padding,
    uint32_t groups,
    bool enable_bias,
    const DeviceComputeKernelConfig& compute_config,
    uint64_t free_l1_bytes) {
    if ((input_memory_config.has_value() && input_memory_config.value().is_sharded()) ||
        conv_config.shard_layout.has_value()) {
        return conv_config;
    }
    const bool conv_is_1d_depthwise =
        is_1d_depthwise_conv(groups, in_channels, out_channels, kernel_size[0], input_height, enable_bias);
    auto get_l1_usage_for_sharding = [&](TensorMemoryLayout shard_layout) {
        return calculate_L1_usage_for_conv_op(
            device,
            batch_size,
            in_channels,
            out_channels,
            input_height,
            input_width,
            output_height,
            output_width,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            enable_bias,
            input_datatype,
            output_datatype,
            input_layout,
            compute_grid_size,
            is_mm_conv,
            shard_layout,
            compute_config,
            conv_config);
    };
    const core_count_and_size height = get_l1_usage_for_sharding(TensorMemoryLayout::HEIGHT_SHARDED);
    if (conv_is_1d_depthwise) {
        return height.conv_config;  // 1d depthwise convs support only height sharding
    }
    const core_count_and_size block = get_l1_usage_for_sharding(TensorMemoryLayout::BLOCK_SHARDED);
    const core_count_and_size width = get_l1_usage_for_sharding(TensorMemoryLayout::WIDTH_SHARDED);

    // Shared selection rule first (uncorrected totals), so every choice that still fits L1 is identical to the
    // shared helper's -- the correction must not reshuffle layouts on parts where the extra buffer is immaterial.
    core_count_and_size winning_config = height;
    // As in the shared helper: BS must also split the channels (core_count >= grid.x) to be selectable.
    if (block.total_size < winning_config.total_size && block.core_count >= compute_grid_size.x) {
        winning_config = block;
    }
    if (width.total_size < winning_config.total_size && !is_mm_conv) {
        winning_config = width;
    }
    if (winning_config.conv_config.shard_layout != TensorMemoryLayout::BLOCK_SHARDED) {
        return winning_config.conv_config;
    }
    const uint32_t block_act_rm_extra = block_sharded_act_rm_extra_bytes_qsr(
        device,
        batch_size,
        in_channels,
        out_channels,
        input_height,
        input_width,
        output_height,
        output_width,
        kernel_size,
        dilation,
        groups,
        enable_bias,
        input_datatype,
        output_datatype,
        input_layout,
        compute_grid_size,
        is_mm_conv,
        compute_config,
        block.conv_config);
    const uint64_t block_true_total = static_cast<uint64_t>(block.total_size) + block_act_rm_extra;
    if (block_true_total <= free_l1_bytes) {
        return winning_config.conv_config;  // still fits with the fork's extra buffer: keep the shared choice
    }
    // BLOCK_SHARDED no longer fits once the fork's ACT_ROW_MAJOR buffer is counted: take HEIGHT_SHARDED when it
    // fits, otherwise the cheaper of the two (the DRAM slicer re-evaluates this per slice count, so an over-budget
    // pick here only means one more slice).
    const bool prefer_height = height.total_size <= free_l1_bytes || height.total_size < block_true_total;
    log_debug(
        tt::LogOp,
        "conv2d Quasar auto-shard: BS {} B (+{} B un-overlapped ACT_ROW_MAJOR = {} B) exceeds free L1 {} B; HS {} B "
        "-> {}",
        block.total_size,
        block_act_rm_extra,
        block_true_total,
        free_l1_bytes,
        height.total_size,
        prefer_height ? "HEIGHT_SHARDED" : "BLOCK_SHARDED");
    return prefer_height ? height.conv_config : block.conv_config;
}

// Forward declaration: the Quasar split-program stem OOM guard in conv2d_L1 re-dispatches large
// per-core-M convs through the DRAM height-slicing path (defined later in this translation unit).
Result conv2d_DRAM(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config_,
    const std::optional<const Conv2dSliceConfig>& dram_slice_config_);

// [#48552] The quasar conv-as-matmul sets its output logical height to per_core_M * num_cores (the matmul's
// padded M), which OVER-COUNTS when the true output NHW (batch*oh*ow) is not a multiple of num_cores*TILE_H:
// e.g. a 28x28 output on 2 cores = 784 true rows, but per_core_M=13 tiles -> logical 2*13*32 = 832. The
// physical layout is last-core-partial (core0 full, the last core partial + tile padding), which ttnn
// sharding supports, so restoring the true logical NHW while KEEPING the padded physical shape is a valid
// metadata-only view. It is required, or callers see the padded height: the per-op test's
// reshape(1, oh, ow, -1) fails (size 832*C not divisible by oh*ow), and on the DRAM path slice_write's
// "slice volume must match sharded input volume" assert trips (true 392 vs padded 448). No-op when the
// logical height already equals the true NHW (the common tile-aligned-per-core case).
static ttnn::Tensor fix_conv_output_logical_nhw(
    const ttnn::Tensor& out, uint32_t batch_size, uint32_t output_height, uint32_t output_width) {
    const auto& logical = out.logical_shape();
    const uint32_t true_nhw = batch_size * output_height * output_width;
    // Only the flattened conv-as-matmul output form [1, 1, NHW, C] is over-counted here; leave anything else
    // (already-unflattened, rank != 4, or batch/H folded differently) untouched to avoid mislabeling a real
    // spatial dim as NHW.
    if (logical.rank() != 4 || logical[0] != 1 || logical[1] != 1) {
        return out;
    }
    if (static_cast<uint32_t>(logical[2]) == true_nhw || static_cast<uint32_t>(logical[2]) < true_nhw) {
        // Already correct, or somehow smaller (never over-count) -- do not touch.
        return out;
    }
    ttsl::SmallVector<uint32_t> new_logical{
        static_cast<uint32_t>(logical[0]),
        static_cast<uint32_t>(logical[1]),
        true_nhw,
        static_cast<uint32_t>(logical[3])};
    // Keep the padded (physical) shape so this is a pure relabel of the logical extent (last-core-partial),
    // not a re-tile: the sequential-fill conv parallelization makes core0 full and only the last core partial,
    // so logical NHW == sum of real per-core rows is a valid sharded shape over the same physical buffer.
    return ttnn::operations::experimental::quasar::reshape(out, ttnn::Shape(new_logical), out.padded_shape());
}

// The sharded factory always runs with the split reader off (it rejects a forced-on split reader), so the
// config must say so before any L1 estimate: get_cb_info() leaves an unset force_split_reader to the split-reader
// timing check, which throws for MX output dtypes.
static Conv2dConfig with_split_reader_resolved(Conv2dConfig conv_config) {
    if (!conv_config.force_split_reader.has_value()) {
        conv_config.force_split_reader = false;
    }
    return conv_config;
}

Result conv2d_L1(
    const ttnn::Tensor& input_tensor_,
    const ttnn::Tensor& weight_tensor_,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor_,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config) {
    Conv2dConfig conv_config = with_split_reader_resolved(conv_config_.value_or(Conv2dConfig()));
    const DataType output_dtype = dtype.value_or(input_tensor_.dtype());
    std::array<uint32_t, 4> padding_n4 = sliding_window::get_pair_n4_padding(padding);
    const auto& weight_tensor = weight_tensor_;
    std::optional<ttnn::Tensor> bias_tensor = bias_tensor_;
    bool mm_conv = use_matmul_for_1x1_conv(kernel_size, stride, padding_n4, dilation, groups, conv_config);
    // Store the original stride size for weight folding
    auto orig_stride = stride;

    auto input_tensor = fold_input_tensor_if_required(
        input_tensor_,
        device,
        batch_size,
        input_height,
        input_width,
        in_channels,
        kernel_size,
        stride,
        dilation,
        padding_n4,
        mm_conv,
        conv_config);

    if (conv_config.enable_activation_reuse) {
        if (conv_config.enable_act_double_buffer) {
            conv_config.enable_act_double_buffer = false;
            log_debug(
                tt::LogOp,
                "Activation double buffering is currently not supported when activation reuse optimization is enabled, "
                "disabling double buffering.");
        }

        if (conv_config.enable_weights_double_buffer) {
            conv_config.enable_weights_double_buffer = false;
            log_debug(
                tt::LogOp,
                "Weights are already fully buffered when activation reuse optimization is enabled, disabling weights "
                "double buffering.");
        }
    }
    auto [output_height, output_width] =
        calculate_output_image_size({input_height, input_width}, kernel_size, stride, padding_n4, dilation);

    // Use weights_dtype from config if set, otherwise use weight tensor's dtype
    DataType weight_dtype = conv_config.weights_dtype.value_or(weight_tensor_.dtype());
    DeviceComputeKernelConfig compute_config =
        compute_config_.value_or(get_conv_default_compute_kernel_config(device, input_tensor_.dtype(), weight_dtype));

    const auto compute_grid_size = device->compute_with_storage_grid_size();

    // The Quasar matmul has no width-sharded in0 path, so a 1x1 conv cannot run on a width-sharded input (e.g. a
    // 2x1 grid, where max_pool2d picks WIDTH_SHARDED). Move it to DRAM interleaved; the conv then runs as an
    // interleaved matmul, like a 1x1 conv on an interleaved input.
    if (mm_conv && !conv_config.shard_layout.has_value() && input_tensor.is_sharded() &&
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        Tensor interleaved_input =
            ttnn::operations::experimental::quasar::to_memory_config(input_tensor, ttnn::DRAM_MEMORY_CONFIG);
        if (conv_config.deallocate_activation && !input_tensor.memory_config().is_dram()) {
            input_tensor.deallocate(/*force*/ true);
        }
        input_tensor = interleaved_input;
    }

    bool auto_shard = false;
    if (!input_tensor.is_sharded() && !conv_config.shard_layout.has_value()) {
        if (!conv_config.weights_dtype.has_value()) {
            conv_config.weights_dtype = weight_tensor.dtype();
        }
        // In this case we deduce the shard layout.
        conv_config = determine_conv_config_for_auto_shard_qsr(
            *device,
            conv_config,
            mm_conv,
            batch_size,
            in_channels,
            out_channels,
            output_height,
            output_width,
            kernel_size[1],
            input_height,
            input_width,
            compute_grid_size,
            input_tensor.layout(),
            input_tensor.dtype(),
            output_dtype,
            ttnn::is_device_tensor(input_tensor) ? std::make_optional(input_tensor.memory_config()) : std::nullopt,
            kernel_size,
            stride,
            dilation,
            padding_n4,
            groups,
            bias_tensor.has_value(),
            compute_config,
            device->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_free_bytes);
        auto_shard = true;
    }
    const bool should_deallocate_act = conv_config.deallocate_activation && !input_tensor.memory_config().is_dram();
    auto [input_tensor_post_tm, parallel_config, output_parallel_config] = shard_or_reshard_tensor_if_required_qsr(
        device,
        input_tensor,
        conv_config,
        batch_size,
        output_height,
        output_width,
        in_channels,
        out_channels,
        mm_conv,
        auto_shard);

    const auto device_props = tt::tt_metal::experimental::get_device_properties(*device);
    const uint32_t input_channels_alignment = get_input_channels_alignment(
        input_tensor_post_tm.memory_config().memory_layout(),
        input_tensor_post_tm.layout(),
        false,
        mm_conv,
        input_tensor_post_tm.memory_config(),
        device_props.node_local_mem_alignment());
    const uint32_t in_channels_padded = tt::round_up(
        in_channels, get_num_cores_channels_from_parallel_config(parallel_config) * input_channels_alignment);

    const bool conv_is_1d_depthwise =
        is_1d_depthwise_conv(groups, in_channels, out_channels, kernel_size[0], input_height, bias_tensor.has_value());
    const bool coalesce_1d_depthwise_kw_reads = should_coalesce_1d_depthwise_conv_reads(
        conv_is_1d_depthwise,
        parallel_config.shard_scheme,
        in_channels_padded,
        kernel_size[1],
        dilation[1],
        input_tensor_post_tm.dtype(),
        device_props.arch());

    auto [opt_conv_op_parallel_config, opt_conv_op_block_config, conv_out_memory_config] = get_conv_configs(
        conv_config,
        compute_config,
        parallel_config,
        output_parallel_config,
        in_channels_padded,
        out_channels,
        batch_size,
        output_height,
        output_width,
        kernel_size,
        compute_grid_size,
        conv_is_1d_depthwise,
        coalesce_1d_depthwise_kw_reads);

    // ---- FIT-GUARDED Quasar "no-spill" (single K-block) conv path ----
    // The Quasar matmul-partials K-accumulate (RESTORE_PARTIALS_WR / QSR_RESTORE_WR g_dfb ring rewind in
    // conv_bmm_tilize_metal2.cpp) is a known-broken LLK path: the packer PACR0_TILE_INC in-place accumulate
    // mis-addresses the matmul_partials CB after the ring rewind and writes OOB in L1 (ERROR_TRISC1, opcode
    // 0x19). The reduction dim K is spilled into filter_h blocks (num_blocks_act_w = filter_h) only because a
    // height-sharded conv slices its inner dim by kernel row. When the WHOLE reduction dim
    // (filter_h*filter_w*in_channels) fits in one small K-block we can instead run a single matmul block, so
    // matmul_partials is never accumulated (compute kernel spill = in0_num_blocks_w > 1 stays false).
    //
    // Lever = full_inner_dim (same "don't slice the reduction dim" semantics block-sharded already uses):
    //   (i)   override block_config.act_block_w_ntiles to the FULL-K tile count (was one filter row),
    //   (ii)  conv_config.full_inner_dim = true  -> factory slice_inner_dim = false -> num_blocks_act_w = 1
    //         and the reader reads the full window per block,
    //   (iii) force the weight matrix into its full-inner-dim (single-block) layout below.
    // FIT GUARD: height-sharded, real conv (not 1x1-matmul, not depthwise), filter_h > 1 (so the sliced path
    // would actually spill), and the full single K-block is small enough to fit L1 / the uint16 DFB ring.
    // Deep/large-K convs (e.g. resnet layer2+ >32 K-tiles) fall through and keep the (validated) spilling path.
    // NOTE: this is Quasar-only (experimental/quasar/conv2d tree); the shared conv2d_utils / prepare_conv2d_weights
    // decisions are left untouched, so non-Quasar convs (which set full_inner_dim=true on height-sharded layers,
    // e.g. resnet50) are unaffected.
    // Max full-K (tiles) the no-spill/split path packs into ONE K-block. Below this force_conv_no_spill fires
    // and sets act_block_w = full_K; ABOVE it the split does NOT engage its act_block_w=full_K override, so if
    // full_inner_dim is still requested the split runs with act_block_w = window-row while the reader gathers
    // full_K -> ACT-CB overrun / tilize starvation hang (test_quasar_gap_deep_k_over_32, hangs on WH+Quasar at
    // tilize block 1). Raised 32 -> 64 to cover deeper 3x3 convs (in_channels 128, K=36 tiles). force_conv_no_spill
    // still caps act_block_h for the uint16 DFB ring; very deep convs (K > 64) remain a gap (need K-spill or more
    // L1). full-K tilize width up to 64 tiles is handled by the datacopy tilize (per-tile FPU-dvalid 0x19 fix)
    // and the single-K-block matmul (num_blocks==1, no partials accumulate).
    constexpr uint32_t kQuasarConvNoSpillMaxKTiles = 144;  // 144 covers ResNet layer4 (C=512 3x3, K=144). Real
    // layer4 is small-spatial (7x7) so per-core CBs (~ per_core_M*full_K) may still fit L1 at K=144 -> a limit
    // raise (not K-spill) suffices IF it fits. test_quasar_gap_deep_k_over_32 K144_layer4 pins this: PASS = done;
    // OOM = the biggest 3x3 needs K-spill / more L1. force_conv_no_spill still caps act_block_h for the DFB ring.
    const bool height_sharded_conv = parallel_config.shard_scheme == TensorMemoryLayout::HEIGHT_SHARDED;
    const bool block_sharded_conv =
        parallel_config.shard_scheme == TensorMemoryLayout::BLOCK_SHARDED;  // [#48552 Stage2]
    const uint32_t full_inner_dim_k_ntiles =
        tt::round_up(in_channels_padded * kernel_size[0] * kernel_size[1], tt::constants::TILE_WIDTH) /
        tt::constants::TILE_HEIGHT;
    // Quasar PIVOT (2026-07-15): the no-spill path packs the WHOLE reduction into ONE K-block, so the
    // in-kernel tilize_block runs over the full-K width (e.g. stem in0_block_w=16 tiles). That long tilize
    // trips the Quasar per-tile datacopy<->pack DEST-reuse race -> ERROR_TRISC1 0x19. Historically DISABLED on
    // Quasar in favor of K-SPILL + out_subblock 1x1.
    //
    // UPDATE (2026-07-17, split path): the datacopy tilize's 0x19 is now FIXED (per-tile FPU dest-dvalid clear,
    // tilize.h). In the SPLIT program (TT_METAL_QSR_CONV_SPLIT_PROGRAM) the tilize also runs in its OWN Metal
    // program (no interleaved matmul), so the full-K datacopy tilize is safe. And the split path REQUIRES
    // no-spill: with K-spill on Quasar, act_block_w stays a window-row but the reader gathers the full K per
    // row -> it writes act_block_h*full_K tiles into an act CB sized act_block_h*act_block_w -> 4x ACT-CB
    // OVERRUN (dprint_spe3: end-wptr=64 tiles vs nent=16) -> hang. So force no-spill on Quasar TOO when the
    // split is requested, matching the WH/BH config (act_block_w == full_K, reader gather == CB size).
    const bool arch_is_quasar = device->arch() == tt::ARCH::QUASAR;
    const bool split_env_requested = (std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") != nullptr);
    // [#48552 Stage2] Block-sharded convs also take the split path. CORRECTION (iter1->iter2): block-sharding
    // splits N (out_channels), NOT K -- the weights keep FULL K height (proven: Program B matmul demanded
    // b_height=2304=full-K while Program A had tilized only Cin=256 because act_block_w was not rewritten). So
    // block-sharded needs the SAME full-K activation as height-sharded; set act_block_w = full_K for BOTH. The
    // N-split lives in Program B's 2D config (per_core_N = N/num_cores_c). full_inner_dim -> single K-block.
    // [#48552 Stage2 REVERTED] Block-sharded convs split K across grid columns (in0_num_blocks_w>1) and reduce
    // across them, so they can't use the single-K-block split; keep force_conv_no_spill height-sharded-only.
    (void)block_sharded_conv;
    // [#48552] Wormhole fast-tilize width-8 bug: the WH fast-tilize corrupts ~1/8 of its tiled output
    // when the no-spill single-K-block tilize width == full_dim == 8 -- the folded 4x4 stem's case
    // (in0_block_w = full_K = 4*4*16ch/32 = 8). The unpacker leaves ~1/8 of the tiled faces unwritten;
    // MATH copies stale register leftover through, and the fused RELU turns the huge-positive leftover
    // into +inf -> resnet50 stem PCC 0. Root cause is the WH fast-tilize LLK (tt_llk_wormhole_b0
    // llk_unpack_tilize.h / tilize.h fast_tilize_block), confirmed on-device (MMIN0SCAN/PARTSCAN); a
    // source-level split fix was refuted, so it needs an LLK/HW fix (tracked separately). Only the
    // folded 4x4 stem hits width-8 no-spill; the 3x3 layers (full_K 18/36), Quasar (sliced by default),
    // and Blackhole (correct per-unit-reset unpacker) are unaffected. Until the LLK is fixed, route ONLY
    // the 4x4 stem off no-spill onto the validated per-kernel-row SLICED path on WH; layers keep no-spill
    // (no regression). Env escape TT_METAL_QSR_STEM_FORCE_NOSPILL=1 disables this opt-out so the eventual
    // LLK fix can be validated on the no-spill path without editing code.
    const bool arch_is_wormhole = device->arch() == tt::ARCH::WORMHOLE_B0;
    const bool force_stem_nospill = (std::getenv("TT_METAL_QSR_STEM_FORCE_NOSPILL") != nullptr);
    // The opt-out is keyed on the tilize width (full K == 8 tiles), not just the 4x4 kernel: a 4x4 conv with
    // more input channels has a wider full K and runs the no-spill path like the 3x3 layers.
    constexpr uint32_t kWhFastTilizeBadWidthTiles = 8;
    const bool stem_nospill_optout = arch_is_wormhole && !force_stem_nospill && (kernel_size[0] == 4) &&
                                     (kernel_size[1] == 4) && (full_inner_dim_k_ntiles == kWhFastTilizeBadWidthTiles);
    const bool force_conv_no_spill = (!arch_is_quasar || split_env_requested) && height_sharded_conv && !mm_conv &&
                                     !conv_is_1d_depthwise && (kernel_size[0] > 1) && !stem_nospill_optout &&
                                     (full_inner_dim_k_ntiles <= kQuasarConvNoSpillMaxKTiles);
    // A height-sharded conv with full_inner_dim but a one-kernel-row act_block_w makes the factory gather the
    // whole window into an ACT block sized for one row (overrun, and the compute kernel waits for tiles the
    // reader never pushes). The opt-out keeps act_block_w at one kernel row, so it also drops full_inner_dim and
    // the conv takes the per-kernel-row (sliced) path, which is what the original ttnn.conv2d does for every
    // height-sharded conv.
    if (stem_nospill_optout && height_sharded_conv && !mm_conv && !conv_is_1d_depthwise &&
        !conv_config.enable_activation_reuse) {
        conv_config.full_inner_dim = false;
    }
    if (force_conv_no_spill) {
        opt_conv_op_block_config.act_block_w_ntiles = full_inner_dim_k_ntiles;
        conv_config.full_inner_dim = true;

        // The no-spill path grows act_block_w from one filter row to the full K (filter_h*filter_w*Cin).
        // The ACT and ACT_TILIZED CBs are sized act_block_h * act_block_w tiles, so a large per-core output
        // height (act_block_h, e.g. the stem's 112 tiles) would push a CB's Quasar DFB TRISC ring extent
        // (capacity * entry_size, in 16-byte units) past the uint16_t limit (65536 units = 1 MB). Cap
        // act_block_h (more, smaller M-blocks: num_blocks_act_h grows) so the largest activation CB ring
        // stays under the limit. This splits only the OUTPUT-HEIGHT (M) axis; the reduction dim
        // (K / act_block_w / num_blocks_act_w) is untouched, so num_blocks_act_w stays 1 and NO
        // matmul-partials accumulate is reintroduced.
        const uint32_t act_in_units_per_tile =
            tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input_tensor_post_tm.dtype())) / 16u;
        const uint32_t act_tilized_units_per_tile =
            tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype)) / 16u;
        const uint32_t act_db = conv_config.enable_act_double_buffer ? 2u : 1u;
        // Worst-case ring units per act_block_h tile-row = act_block_w(full-K) * max(ACT CB, ACT_TILIZED CB).
        // ACT uses the input data format and may be double-buffered; ACT_TILIZED uses the output data format.
        const uint32_t act_db_units = act_db * act_in_units_per_tile;
        const uint32_t worst_units_per_h =
            full_inner_dim_k_ntiles *
            (act_db_units > act_tilized_units_per_tile ? act_db_units : act_tilized_units_per_tile);
        constexpr uint32_t kDfbRingUnitCap = 65535u;  // strictly below the 65536 uint16_t DFB ring limit
        const uint32_t per_core_h_ntiles = opt_conv_op_parallel_config.per_core_out_matrix_height_ntile;
        const uint32_t max_act_block_h =
            worst_units_per_h == 0 ? per_core_h_ntiles : (kDfbRingUnitCap / worst_units_per_h);
        uint32_t hi = max_act_block_h < per_core_h_ntiles ? max_act_block_h : per_core_h_ntiles;
        // Honor a user act_block_h_override (in rows) as an UPPER bound on the height block. QUASAR reader bug:
        // the no-spill full-window gather (read_activation_data) mis-reads output rows beyond ~4 M-tiles in a
        // SINGLE gather -> M-tiles >=4 come out wrong (tzrb_qsr: PCC by M-quarter 1,0,1,0). WH never hit it
        // (per_core_M=4). Capping act_block_h (=> more, smaller height blocks; the reader gathers each block
        // separately) keeps every gather inside the validated <=4-M-tile range. The real fix belongs in
        // read_activation_data; this bounds the gather until then.
        if (conv_config.act_block_h_override > 0) {
            const uint32_t override_tiles = conv_config.act_block_h_override / tt::constants::TILE_HEIGHT;
            if (override_tiles > 0 && override_tiles < hi) {
                hi = override_tiles;
            }
        }
        // UNCONDITIONAL reader-gather cap (gap 3): read_activation_data mis-reads > 4 M-tiles in ONE gather
        // -> M-tiles >= 4 come out wrong (test_quasar_gap_large_m_reader_gather: PCC by M-quarter 0.5,0,0.5,0;
        // per_core_M=16 tiles on Quasar's 2-core shard exposes it; WH shards over more cores so per_core_M stays
        // small). Cap act_block_h <= 4 tiles regardless of the override so every gather stays in the validated
        // range (more, smaller height blocks, gathered separately). This makes the split robust for large
        // per_core_M WITHOUT per-conv act_block_h_override (needed for the uniform model wiring). Remove once
        // the reader-indices / read_activation_data path handles > 4 M-tiles per gather.
        constexpr uint32_t kQuasarReaderMaxActBlockHTiles = 4;
        hi = std::min(hi, kQuasarReaderMaxActBlockHTiles);
        // Keep act_block_h a multiple of the (already-valid) out_subblock height AND a divisor of the per-core
        // output height, so the compute subblocking stays valid (factory asserts act_block_h % out_subblock_h
        // == 0) and no partial M-block is produced. out_subblock_h divides the per-core height, so it is
        // always a valid fallback.
        const uint32_t osh = opt_conv_op_block_config.out_subblock_h_ntiles;
        uint32_t capped_act_block_h = osh;
        for (uint32_t h = (hi / osh) * osh; h >= osh; h -= osh) {
            if (per_core_h_ntiles % h == 0) {
                capped_act_block_h = h;
                break;
            }
        }
        opt_conv_op_block_config.act_block_h_ntiles = capped_act_block_h;

        log_debug(
            tt::LogOp,
            "conv2d Quasar: no-spill full-inner-dim path (act_block_w_ntiles={} K-tiles, num_blocks_act_w=1) to "
            "avoid the broken matmul-partials K-accumulate; capped act_block_h_ntiles={} (per-core height {} "
            "tiles, num_blocks_act_h={}) to keep every activation CB DFB ring under the uint16_t limit.",
            full_inner_dim_k_ntiles,
            capped_act_block_h,
            per_core_h_ntiles,
            per_core_h_ntiles / capped_act_block_h);
    }

    // [#48552] Route the 1x1 conv that use_matmul_for_1x1_conv REJECTED (stride>1 => the layer4 downsample
    // 1024->2048 s2) through the SPLIT path (Program A gather+tilize -> Program B plain K-spill matmul) -- the
    // same proven path conv2 uses, and the same one the passing s1 1x1 convs effectively use. A 1x1 conv IS a
    // plain matmul (im2col is trivial), so setting full_inner_dim engages the split; this dodges the fused
    // conv's full-N HEIGHT_SHARDED weights overflow (the observed N-halving) AND the fused 0x19. 1x1 already
    // has act_block_w == full_K (single K-block, num_blocks_act_w == 1), so no act_block_w override is needed.
    // [#48552] Route the 1x1 conv that use_matmul_for_1x1_conv REJECTED (stride>1 => the layer4 downsample
    // 1024->2048 s2) through the SPLIT path (Program A gather+tilize -> Program B plain K-spill matmul) -- the
    // same proven path conv2 uses, and the same one the passing s1 1x1 convs effectively use. A 1x1 conv IS a
    // plain matmul (im2col is trivial), so setting full_inner_dim engages the split; this dodges the fused
    // conv's full-N HEIGHT_SHARDED weights overflow (the observed N-halving) AND the fused 0x19. 1x1 already
    // has act_block_w == full_K (single K-block, num_blocks_act_w == 1), so no act_block_w override is needed.
    // [#48552 Stage2 REVERTED-AGAIN] A block-sharded extension was tried (relax to block_sharded_conv + force
    // act_block_w=full_K), but the DPRINT proved block-sharding splits K across the GRID columns (nbw2 on the
    // 2-core grid) regardless of act_block_w -> the split never engages and act_block_w=full_K + nbw2 is an
    // inconsistent K config. HEIGHT_SHARDED is the only single-K-block shape, so keep this HS-only.
    // Applies on WH/BH as well as Quasar: under the split env the device op sizes the output as the tilized
    // activation [M, K] and the factory runs Program A for every single-K-block height-sharded conv on any chip,
    // so Program B must run too or the op returns the K-wide activation instead of the N-wide conv output.
    const bool force_1x1_nonmm_split = split_env_requested && height_sharded_conv && !mm_conv &&
                                       !conv_is_1d_depthwise && (kernel_size[0] == 1) && (kernel_size[1] == 1) &&
                                       (full_inner_dim_k_ntiles <= kQuasarConvNoSpillMaxKTiles);
    if (force_1x1_nonmm_split) {
        conv_config.full_inner_dim = true;
    }

    // ---- Quasar SPLIT-PROGRAM stem OOM guard: DRAM height-slicing for large per-core M ----
    // Program A of the split (TT_METAL_QSR_CONV_SPLIT_PROGRAM) gathers + tilizes and MATERIALIZES the
    // whole per-core tilized activation [per_core_M, full_K] as a resident L1 output tensor (see
    // conv2d_device_operation.cpp::compute_output_specs). For a large per-core M — the resnet stem
    // sharded over only the 2-core emulator (full_K = 16 tiles -> ~3.67 MB/core) — that buffer plus
    // the resident halo input overflows the L1 bank at create_output_tensors. On real 32+ core parts
    // per_core_M is tiny and it fits; it is specifically the small-core emulator that makes M huge.
    //
    // When the full [per_core_M, full_K] tilized activation will NOT fit, re-dispatch this conv
    // through the EXISTING DRAM output-height-slicing path (conv2d_DRAM -> op_slicing::run_sliced_op):
    // each output-height slice is a small sub-conv whose [M_slice, full_K] tilized activation fits
    // L1, quasar padded_slice extracts each input slice and quasar slice_write reassembles the [M, N]
    // conv result in a DRAM-interleaved output; we then reshard back to the height-sharded L1 output
    // the model (maxpool) expects. This PRESERVES the split's key property — a whole block is tilized
    // in its own Program A before Program B's matmul consumes it (no per-tile fused interleave -> no
    // 0x19) — while shrinking the peak tilized activation from per_core_M*full_K to
    // (per_core_M/num_slices)*full_K. run_L1_op re-enters conv2d_L1 per slice with a SMALL
    // input_height -> small per_core_M -> this guard is false -> the plain split runs (recursion
    // terminates). Quasar + split-env + genuine (non-1x1, non-depthwise) height-sharded conv only;
    // WH/BH and the fused path are untouched, and small-M shapes (all the gap tests) stay on the plain
    // in-L1 split so their validated behavior is unchanged.
    if (arch_is_quasar && split_env_requested && height_sharded_conv && !mm_conv && !conv_is_1d_depthwise &&
        conv_config.full_inner_dim) {
        const uint32_t per_core_m_ntiles = opt_conv_op_parallel_config.per_core_out_matrix_height_ntile;
        const uint32_t out_tile_bytes = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype));
        // Program A's resident output = per-core tilized activation [per_core_M, full_K] tiles.
        const uint64_t tilized_act_bytes =
            static_cast<uint64_t>(per_core_m_ntiles) * full_inner_dim_k_ntiles * out_tile_bytes;
        const uint64_t l1_bank = device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
        // Ceiling on the per-core tilized activation: L1 fit. The tilized-activation output alone crowds the
        // bank, so reserve ~20 % for the resident halo input, weights, matmul CBs and allocator fragmentation.
        // (A former uint16_t DFB ring-extent cap of ~1 MB -- Program A's borrowed DFB_OUT holds the WHOLE
        // per-core tilized activation in one single-buffered ring -- used to be the stricter limit here and
        // forced convs well under the bank onto the DRAM slice path. Main commit 6079b5f widened the DFB
        // ring_size field to uint32_t, so the ring extent is no longer binding and only L1 fit matters. This
        // also keeps such convs off the DRAM slice path, whose slice_write can't consume the per-core
        // tile-padding a height-sharded conv output carries for non-tile-aligned per-core heights.)
        // [#54488] Small banks have far less headroom for the tilized activation alongside the halo input,
        // weights, matmul CBs and allocator fragmentation, so slice more aggressively (60%) there; full-size
        // banks keep the validated ~80% ceiling. (60% of ~2.68 MB ~= 1.6 MB, below the ~1.7 MB layer1 conv2
        // tilized activation, so it now DRAM-slices instead of OOMing 31 KB short.)
        const bool small_bank = l1_bank < (3ull * 1024 * 1024);
        const uint64_t fit_threshold = small_bank ? (l1_bank * 60) / 100 : (l1_bank * 80) / 100;
        if (tilized_act_bytes > fit_threshold) {
            // Number of output-height slices so each slice's tilized activation ((per_core_M/num_slices)*full_K)
            // stays under half the bank, leaving ample room for the slice's halo input, weights and matmul CBs.
            // num_slices >= 2 (a single slice does not fit or we would not be here). Clamp to the number of
            // output image rows available to slice; run_sliced_op clamps further against its tile-row rounding.
            // NOTE: slices that hit this path still produce a height-sharded output whose per-core tile-padding
            // slice_write can't consume when per-core output height isn't tile-aligned (tracked separately);
            // with the DFB ring cap gone, far fewer convs reach here on the 2-core emulator.
            const uint64_t tilized_budget =
                l1_bank / 2;  // half the bank per slice; DFB ring extent no longer caps it (6079b5f)
            uint32_t num_slices =
                static_cast<uint32_t>(tt::div_up(tilized_act_bytes, std::max<uint64_t>(tilized_budget, 1)));
            num_slices = std::max<uint32_t>(num_slices, 2);
            num_slices = std::min<uint32_t>(num_slices, std::max<uint32_t>(output_height, 1));

            log_debug(
                tt::LogOp,
                "conv2d Quasar split: per-core tilized activation [{} x {}] tiles (~{} B) exceeds L1 fit threshold "
                "{} B (bank {} B); routing through DRAM height-slicing with num_slices={} (peak per-slice tilized "
                "~{} B).",
                per_core_m_ntiles,
                full_inner_dim_k_ntiles,
                tilized_act_bytes,
                fit_threshold,
                l1_bank,
                num_slices,
                tilized_act_bytes / num_slices);

            // conv2d_DRAM / run_sliced_op need a DRAM-interleaved source to padded_slice per slice.
            // Move the (already-folded, pre-halo) activation to DRAM interleaved; quasar
            // to_memory_config routes sharded L1 -> interleaved DRAM through the ported
            // sharded_to_interleaved. Use input_tensor_post_tm (the conv's sharded input): the folded
            // `input_tensor` may already have been deallocated by shard_or_reshard when
            // deallocate_activation is set, whereas input_tensor_post_tm is guaranteed live here.
            ttnn::Tensor dram_input = input_tensor_post_tm;
            if (!dram_input.memory_config().is_dram() ||
                dram_input.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
                dram_input = ttnn::operations::experimental::quasar::to_memory_config(
                    dram_input,
                    tt::tt_metal::MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM},
                    std::nullopt);
            }
            // padded_slice (the per-slice input gather in run_sliced_op) picks its program factory by INPUT
            // LAYOUT: ROW_MAJOR -> PaddedSliceRMProgramFactory (data-movement only, Quasar-safe); TILE ->
            // PaddedSliceTileProgramFactory, whose untilize ComputeKernel is UNPORTED on Quasar and throws
            // "ComputeKernel is not supported on Quasar. Use QuasarComputeKernel instead." The stem's input
            // was ROW_MAJOR (fold output) so it took the RM path; the layer1-4 3x3 convs feed a TILE
            // activation (prior conv/matmul output) and would hit the unported TILE factory. The conv im2col
            // reader consumes RM sticks and tilizes internally (Program A), so untilizing here is correct and
            // routes every sliced conv through the working RM padded_slice.
            if (dram_input.layout() != Layout::ROW_MAJOR) {
                dram_input = ttnn::operations::experimental::quasar::to_layout(dram_input, Layout::ROW_MAJOR);
            }

            const Conv2dSliceConfig height_slice_cfg{
                .slice_type = Conv2dSliceConfig::SliceType::DRAM_HEIGHT, .num_slices = num_slices};

            // conv2d_DRAM re-runs fold_input_tensor_if_required (a no-op for the stride-1 stem), slices
            // along output height, runs the split per slice (the env var still selects it), and
            // slice_writes the [M, N] result into a DRAM-interleaved output. Pass the ORIGINAL
            // conv_config_ so each per-slice conv2d_L1 re-derives its own (small) sharding and
            // re-enables the split via force_conv_no_spill; conv2d_DRAM always outputs DRAM interleaved
            // (memory_config ignored there), so we pass nullopt and reshard below.
            Result dram_result = conv2d_DRAM(
                dram_input,
                weight_tensor,
                device,
                in_channels,
                out_channels,
                batch_size,
                input_height,
                input_width,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                dtype,
                bias_tensor,
                conv_config_,
                compute_config_,
                std::nullopt,
                height_slice_cfg);

            ttnn::Tensor sliced_output = std::get<0>(dram_result);
            // Final reshard: the model consumes a height-sharded L1 activation (the maxpool input).
            // Reshard the DRAM-interleaved [M, N] conv result to the height-sharded conv output config
            // (or the caller's memory_config when supplied).
            const tt::tt_metal::MemoryConfig target_mem_config =
                memory_config.has_value() ? memory_config.value() : conv_out_memory_config;
            if (sliced_output.memory_config() != target_mem_config) {
                sliced_output = ttnn::operations::experimental::quasar::to_memory_config(
                    sliced_output, target_mem_config, std::nullopt);
            }
            return {
                sliced_output,
                std::get<1>(dram_result),
                std::get<2>(dram_result),
                std::get<3>(dram_result),
                std::get<4>(dram_result)};
        }
    }

    ttnn::Tensor weight_tensor_on_device = weight_tensor;
    std::optional<ttnn::Tensor> bias_tensor_on_device = bias_tensor;

    // Configure weight and bias preparation parameters
    Conv2dWeightsBiasPrepConfig params(
        input_channels_alignment,
        conv_config.weights_dtype,
        opt_conv_op_block_config.act_block_w_ntiles,
        opt_conv_op_block_config.out_subblock_w_ntiles,
        parallel_config,
        output_parallel_config,
        groups,
        opt_conv_op_block_config.act_block_h_ntiles,
        input_height,
        input_width,
        mm_conv && auto_shard,
        out_channels,
        bias_tensor.has_value(),
        conv_config.enable_kernel_stride_folding.value(),
        conv_config.full_inner_dim,
        // Height-sharded weight layout picks full-inner-dim (single-block, [r][s][c] flattened, no per-kernel-row
        // tile padding) vs sliced-by-kernel-row via this activation-reuse arg (to_weight_special_padding_tile_layout).
        // For the no-spill path we need the full-inner-dim layout so it matches act_block_w_ntiles = full K and the
        // factory's single-block reader. We only borrow the layout here; enable_activation_reuse is NOT passed on to
        // the device op (line below), so the deferred split-reader reuse optimization stays off.
        conv_config.enable_activation_reuse || force_conv_no_spill,
        coalesce_1d_depthwise_kw_reads,
        orig_stride);

    // Prepare weights and move to device if necessary
    if (!is_device_tensor(weight_tensor)) {
        log_trace(tt::LogOp, "conv2d: Preprocessing weights on host and moving to device.");
        std::tie(weight_tensor_on_device, bias_tensor_on_device) =
            prepare_conv_weights_biases_and_move_to_device(weight_tensor, bias_tensor, params, device);
    } else {
        // Check if device weights are properly prepared
        if (is_valid_device_conv_weights(
                weight_tensor_on_device, in_channels, out_channels, conv_config.weights_dtype)) {
            log_debug(tt::LogOp, "conv2d: Using preprocessed weights from device.");
        } else {
            log_warning(
                tt::LogOp,
                "conv2d: Device weights not properly prepared, pulling back to host and trying to reprocess.");
            // Pull weights back to host, prepare them, and push back to device
            ttnn::Tensor host_weight_tensor = ttnn::operations::core::from_device(weight_tensor_on_device);
            std::tie(weight_tensor_on_device, bias_tensor_on_device) =
                prepare_conv_weights_biases_and_move_to_device(host_weight_tensor, bias_tensor, params, device);
        }
    }

    // Prepare bias tensor if it exists and is not yet on device
    if (bias_tensor_on_device.has_value()) {
        if (!is_device_tensor(bias_tensor_on_device.value())) {
            log_trace(tt::LogOp, "conv2d: Preprocessing bias on host and moving to device.");

            bias_tensor_on_device = prepare_conv_bias_internal(
                bias_tensor_on_device, out_channels, params, weight_tensor_on_device.dtype(), device);
        } else {
            // Check if device bias is properly prepared
            if (is_valid_device_conv_bias(bias_tensor_on_device.value(), out_channels, conv_config.weights_dtype)) {
                log_debug(tt::LogOp, "conv2d: Using preprocessed bias from device.");
            } else {
                log_warning(
                    tt::LogOp, "conv2d: Device bias not properly prepared, pulling back to host and reprocessing.");
                // Pull bias back to host, prepare it, and push back to device
                ttnn::Tensor host_bias_tensor = ttnn::operations::core::from_device(bias_tensor_on_device.value());
                bias_tensor_on_device = prepare_conv_bias_internal(
                    std::optional<const ttnn::Tensor>(host_bias_tensor),
                    out_channels,
                    params,
                    weight_tensor_on_device.dtype(),
                    device);
            }
        }
    }

    // call conv op or matmul micro op
    bool input_is_on_device = ttnn::is_device_tensor(input_tensor_post_tm);
    TT_ASSERT(input_is_on_device);

    if (!mm_conv) {
        // call halo op
        sliding_window::SlidingWindowConfig sliding_window_config = sliding_window::SlidingWindowConfig{
            .batch_size = batch_size,
            .input_hw = {input_height, input_width},
            .window_hw = {kernel_size[0], kernel_size[1]},
            .stride_hw = {stride[0], stride[1]},
            .padding = {{padding_n4[0], padding_n4[1], padding_n4[2], padding_n4[3]}},
            .dilation_hw = {dilation[0], dilation[1]},
            .num_cores_nhw = opt_conv_op_parallel_config.num_cores_nhw,
            .core_range_set = input_tensor_post_tm.memory_config().shard_spec().value().grid,
            .snap_to_tile = true,
            .padding_mode = conv_config.padding_mode,
        };

        if (parallel_config.shard_scheme != TensorMemoryLayout::WIDTH_SHARDED ||
            input_tensor_post_tm.layout() != Layout::ROW_MAJOR || sliding_window_config.get_pad_h() != 0 ||
            sliding_window_config.get_pad_w() != 0) {
            ttnn::Tensor halo_output = ttnn::operations::experimental::quasar::halo(
                input_tensor_post_tm,
                sliding_window_config,
                compute_config,
                0,
                false,
                parallel_config.shard_orientation == ShardOrientation::COL_MAJOR,
                true,
                conv_config.config_tensors_in_dram);

            // In cases where input tensor is in DRAM and it gets sharded, we need to deallocate the sharded input
            // tensor at this point (it will be deallocated automatically because nothing is using it, but reallocating
            // halo output will be affected so we need to deallocate it manually before reallocating halo output)
            if (conv_config.deallocate_activation && !input_tensor_post_tm.memory_config().is_dram()) {
                input_tensor_post_tm.deallocate(/*force*/ true);
            }

            input_tensor_post_tm = std::move(halo_output);

            if (conv_config.reallocate_halo_output) {
                input_tensor_post_tm = ttnn::operations::experimental::quasar::move(input_tensor_post_tm);
            }
        }

        const std::array<std::uint32_t, 4> input_tensor_shape = {
            batch_size,
            input_height,
            input_width,
            in_channels,
        };

        // call conv micro op
        auto conv_output = ttnn::prim::qsr::conv2d(
            input_tensor_post_tm,
            weight_tensor_on_device,
            bias_tensor_on_device,
            sliding_window_config,
            out_channels,
            groups,
            conv_config.output_layout == Layout::ROW_MAJOR,
            conv_config.activation,
            opt_conv_op_parallel_config,
            opt_conv_op_block_config,
            conv_out_memory_config,
            output_dtype,
            input_tensor_shape,
            compute_config,
            conv_config.enable_act_double_buffer,
            conv_config.enable_weights_double_buffer,
            conv_config.full_inner_dim,
            conv_config.enable_activation_reuse,
            conv_config.config_tensors_in_dram,
            conv_config.force_split_reader);

        // OPTION B — PROGRAM B (two-program split). Under TT_METAL_QSR_CONV_SPLIT_PROGRAM the conv op above ran
        // TILIZE-ONLY (Program A: reader gather + UnpackToDestEn tilize) and `conv_output` is the tilized
        // activation [M, K] (K = in0_block_w). The tilize and matmul can't share one kernel on Quasar (the
        // dvalid-synced tilize + semaphore-synced matmul re-fault the 0x19), so the matmul runs here as a
        // SEPARATE op: conv_output @ weights -> conv result [M, N], reusing the same quasar matmul::linear the
        // 1x1-conv path uses (bias + activation folded into the matmul program config). Gate must match the
        // factory's split_program_tilize_only eligibility (height-sharded + full_inner_dim single-K-block; this
        // is the !mm_conv, non-depthwise branch already).
        // NOTE: the arch==QUASAR restriction was REMOVED so the split runs on WH/BH too (bring-up/validation with
        // working LLK). It MUST match the sharded factory's split_program_tilize_only gate, which is env-only (no
        // arch check). The env var is the explicit opt-in (only tests set it), so production convs on any arch
        // are unaffected.
        // [#48552 Stage2 REVERTED] block-sharded can't use the single-K-block split (in0_num_blocks_w>1 ->
        // needs cross-column K-reduction the split path deliberately avoids); keep height-sharded-only.
        const bool split_program_active = (std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") != nullptr) &&
                                          parallel_config.shard_scheme == TensorMemoryLayout::HEIGHT_SHARDED &&
                                          conv_config.full_inner_dim;
        if (split_program_active) {
            std::optional<ttnn::operations::experimental::quasar::matmul::MatmulProgramConfig> program_config =
                std::nullopt;
            std::optional<MemoryConfig> mm_output_memory_config = std::nullopt;
            if (conv_output.is_sharded()) {
                uint32_t num_cores_c = get_num_cores_channels_from_parallel_config(parallel_config);
                program_config = determine_matmul_op_config_from_conv_op_config_qsr(
                    opt_conv_op_parallel_config,
                    opt_conv_op_block_config,
                    parallel_config.shard_scheme == TensorMemoryLayout::HEIGHT_SHARDED,
                    conv_config.activation,
                    parallel_config.shard_orientation == ShardOrientation::COL_MAJOR,
                    num_cores_c);
                // QUASAR: Program A tilized the FULL im2col K (act_block_w * filter_h) contiguously into
                // conv_output. The linear MUST contract it in ONE K-block (in0_block_w == full_K -> num_blocks
                // == 1) to avoid the Quasar matmul interm0/mm-partials K-SPILL ACCUMULATE, which faults (the
                // same constraint that made test_linear pass with a single K-block). The shared helper sets
                // in0_block_w = act_block_w_ntiles (== full_K only for 1x1, filter_h=1); here full_K =
                // act_block_w * filter_h, so override. mcast_in0 is false on the 1D height-sharded path, so K is
                // NOT width-sharded across the grid -> in0_block_w == full_K really does give num_blocks == 1.
                // Program B contracts the FULL K in ONE block (num_blocks == 1) to dodge the Quasar matmul
                // K-spill accumulate. in0_block_w MUST be the intrinsic full K (= in_ch_padded*kh*kw/32), NOT
                // act_block_w * kernel_size[0]: on WH/BH act_block_w is ALREADY the full K, so multiplying by
                // kernel_size[0] over-counted 4x and made Program B's K (64) disagree with the weights' K (16).
                // full_inner_dim_k_ntiles is that intrinsic K on every arch.
                // Program A tilized the FULL im2col K contiguously; Program B contracts it in ONE K-block
                // (in0_block_w == full_K) to dodge the Quasar matmul K-spill accumulate. Program A's output is
                // [M, K], so the helper's per_core_N is the tilized-activation WIDTH K, not the real N
                // (out_channels) -> override the N dims below (else the output is K-wide and scrambled).
                const uint32_t full_k_ntiles_mm = full_inner_dim_k_ntiles;
                const uint32_t n_ntiles_mm =
                    tt::round_up(out_channels, tt::constants::TILE_WIDTH) / tt::constants::TILE_WIDTH;
                const auto& a_shard = conv_out_memory_config.shard_spec().value();
                if (auto* mm1d_cfg = std::get_if<
                        ttnn::operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
                        &program_config.value())) {
                    // 1D (height-sharded): FULL N per core. out_block_w == per_core_N (matmul assert); out_subblock_w
                    // = largest divisor of per_core_N <= 8 (DEST limit). KNOWN LIMITATION: wide-N (>=8 tiles) + FUSED
                    // bias HANGS on Quasar (fused-bias wide-N epilogue); pure N>=8 and bias N<=4 pass.
                    uint32_t osw_mm = n_ntiles_mm;
                    while (osw_mm > 8 || (n_ntiles_mm % osw_mm) != 0) {
                        osw_mm--;
                    }
                    // [#48552] K-SPILL the plain-matmul Program B when the full-K single block of weights would
                    // not fit L1 (layer4 conv2 512->512 3x3: per_core_N*full_K = 16*144 = 2304 tiles ~= 4.6 MB).
                    // Streaming weights from DRAM K-block-by-K-block (in0_block_w < full_K, num_blocks > 1) drops
                    // the resident weights to in0_block_w*N (e.g. 8*16 = 128 tiles ~= 256 KB) and routes through the
                    // plain matmul's DRAM-weights K-spill accumulate -- the capability validated by
                    // test_matmul_dram_weights_kspill.py (Blocker A). This is what lets a "would-be block-sharded"
                    // layer4 conv run HEIGHT_SHARDED through the plain matmul, dodging the fused conv_bmm 0x19
                    // (Blocker B) entirely -- no cross-core K-reduction (all K stays on one core, just streamed).
                    // Small-K convs (layers 1-3, weights well under L1) KEEP the full-K single block (no spill, no
                    // dependence on the K-spill accumulate), so they are unaffected.
                    // Boundary: a single-buffered weights block up to 512 tiles (1 MB / 65536 ring units) fits on
                    // the emulator (the passing 1x1 1024->512 sits exactly there); above it, silent overflow. So
                    // K-spill when full-K weights EXCEED 512 tiles, and when spilling keep the resident block well
                    // under (<=256 tiles) by picking the largest divisor of full_K with in0_block_w*N <= 256.
                    uint32_t in0_blk_w_mm = full_k_ntiles_mm;
                    // If have less memory to use per L1 bank (e.g. ~2.68 MB) the matmul's
                    // weights + activation CBs, sized by in0_block_w, alongside the resident tilized activation
                    // overflow / clash with L1 (validate_dataflow_buffer_region: static DFBs overlap an L1
                    // buffer). Spill harder there -- lower single-block ceiling AND smaller resident K-block --
                    // to shrink the matmul CB footprint below the bank. NOTE: more K-blocks = more DRAM-weights
                    // K-spill-accumulate steps (watch for the 0x10000 tile-counter HW race, though layer4
                    // already K-spills fine). Full-size banks keep the validated 512/256 tuning.
                    const bool small_bank_mm =
                        device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1) < (3ull * 1024 * 1024);
                    const uint32_t kSingleBlockFitTiles = small_bank_mm ? 256u : 512u;
                    const uint32_t kSpillTargetTiles = small_bank_mm ? 64u : 256u;
                    if (n_ntiles_mm * full_k_ntiles_mm > kSingleBlockFitTiles) {
                        uint32_t k_blk = full_k_ntiles_mm;
                        while (k_blk > 1 &&
                               ((full_k_ntiles_mm % k_blk) != 0 || k_blk * n_ntiles_mm > kSpillTargetTiles)) {
                            k_blk--;
                        }
                        in0_blk_w_mm = k_blk;
                    }
                    mm1d_cfg->in0_block_w = in0_blk_w_mm;
                    mm1d_cfg->per_core_N = n_ntiles_mm;
                    mm1d_cfg->out_block_w = n_ntiles_mm;
                    mm1d_cfg->out_subblock_w = osw_mm;
                    mm1d_cfg->out_subblock_h = 1;
                    const std::array<uint32_t, 2> mm_shard_shape = {
                        a_shard.shape[0], n_ntiles_mm * tt::constants::TILE_WIDTH};
                    mm_output_memory_config = tt::tt_metal::MemoryConfig(
                        conv_out_memory_config.memory_layout(),
                        conv_out_memory_config.buffer_type(),
                        tt::tt_metal::ShardSpec{a_shard.grid, mm_shard_shape, a_shard.orientation});
                } else if (
                    auto* mm2d_cfg = std::get_if<
                        ttnn::operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>(
                        &program_config.value())) {
                    // [#48552 Stage2 ITERATION 1] 2D (block-sharded): block-sharding splits N (out_channels)
                    // across num_cores_c grid columns -> full K per core, per_core_N = ceil(N / num_cores_c). The
                    // N-split keeps the per-core weights DFB under the uint16 ring (why layer3/4 block-shard).
                    // per_core_M / out_block_h / transpose_mcast are trusted from the helper. Output is
                    // block-sharded [M_row, N_col]. Geometry NOT yet emulator-validated -- refine from layer3/4.
                    const uint32_t n_col_ntiles = tt::div_up(n_ntiles_mm, num_cores_c);
                    uint32_t osw_mm = n_col_ntiles;
                    while (osw_mm > 8 || (n_col_ntiles % osw_mm) != 0) {
                        osw_mm--;
                    }
                    mm2d_cfg->in0_block_w = full_k_ntiles_mm;
                    mm2d_cfg->per_core_N = n_col_ntiles;
                    mm2d_cfg->out_block_w = n_col_ntiles;
                    mm2d_cfg->out_subblock_w = osw_mm;
                    mm2d_cfg->out_subblock_h = 1;
                    const std::array<uint32_t, 2> mm_shard_shape = {
                        a_shard.shape[0], n_col_ntiles * tt::constants::TILE_WIDTH};
                    mm_output_memory_config = tt::tt_metal::MemoryConfig(
                        conv_out_memory_config.memory_layout(),
                        conv_out_memory_config.buffer_type(),
                        tt::tt_metal::ShardSpec{a_shard.grid, mm_shard_shape, a_shard.orientation});
                } else {
                    TT_FATAL(false, "QUASAR split conv Program B: unexpected matmul program config variant");
                }
            }
            ttnn::Tensor matmul_output = ttnn::operations::experimental::quasar::matmul::linear(
                conv_output,  // Program A output = tilized activation [M, K]
                weight_tensor_on_device,
                bias_tensor_on_device,
                false,
                false,
                mm_output_memory_config,
                output_dtype,
                program_config,
                conv_output.is_sharded() ? std::nullopt : conv_config.activation,
                compute_config);
            if (memory_config.has_value() && memory_config.value() != matmul_output.memory_config()) {
                matmul_output = ttnn::operations::experimental::quasar::to_memory_config(
                    matmul_output, memory_config.value(), std::nullopt);
            }
            return {
                fix_conv_output_logical_nhw(matmul_output, batch_size, output_height, output_width),
                output_height,
                output_width,
                weight_tensor_on_device,
                bias_tensor_on_device};
        }

        if (memory_config.has_value() && memory_config.value() != conv_output.memory_config()) {
            conv_output = ttnn::operations::experimental::quasar::to_memory_config(
                conv_output, memory_config.value(), std::nullopt);
        }
        return {
            fix_conv_output_logical_nhw(conv_output, batch_size, output_height, output_width),
            output_height,
            output_width,
            weight_tensor_on_device,
            bias_tensor_on_device};
    }  // Matmul expects inputs to be in Tile Layout
    tilize_with_optional_deallocation_qsr(input_tensor_post_tm, should_deallocate_act);

    // run conv as matmul
    std::optional<ttnn::operations::experimental::quasar::matmul::MatmulProgramConfig> program_config = std::nullopt;
    std::optional<MemoryConfig> mm_output_memory_config = std::nullopt;

    if (input_tensor_post_tm.is_sharded()) {
        uint32_t num_cores_c = get_num_cores_channels_from_parallel_config(parallel_config);
        program_config = determine_matmul_op_config_from_conv_op_config_qsr(
            opt_conv_op_parallel_config,
            opt_conv_op_block_config,
            parallel_config.shard_scheme == TensorMemoryLayout::HEIGHT_SHARDED,
            conv_config.activation,
            parallel_config.shard_orientation == ShardOrientation::COL_MAJOR,
            num_cores_c);
        mm_output_memory_config = conv_out_memory_config;
        // [#48552] K-spill this 1x1-conv matmul exactly like the split path's Program B: when the full-K single
        // weights block exceeds 512 tiles (1 MB / 65536 ring units) it silently overflows the resident block on
        // the emulator (the observed ~0.35-PCC conv1 2048->512 K=64 and conv3 512->2048 N=64, both 1024 tiles).
        // Stream weights from DRAM per K-block (in0_block_w < full_K) so only in0_block_w*N tiles are resident.
        // This is the plain matmul (no fused conv_bmm, no 0x19); its DRAM-weights K-spill accumulate is the
        // Blocker-A capability (DPRINT-masked). Small 1x1 (<=512t, e.g. 1024->512 at 512t) keep the full-K single
        // block, unchanged and still passing.
        //
        // HEIGHT-SHARDED ONLY: block-sharded splits K across grid columns, so the per-core shard K is
        // full_K / num_cores_c (< full_K). Forcing in0_block_w = full_K then exceeds the per-core K and trips
        // the matmul divisibility check ((shard_K_tiles) % in0_block_w == 0) — e.g. WH block-sharded layer3
        // 1x1 with shard_K=2 tiles vs in0_block_w=16. Block-sharded also keeps per-core K small, so no DRAM
        // spill is needed there. This mirrors the split-path Program B K-spill above, which is likewise
        // height-sharded-only. On block-sharded convs (WH/BH layer3/4) the matmul config from
        // determine_matmul_op_config_from_conv_op_config_qsr is used unchanged.
        if (height_sharded_conv && kernel_size[0] == 1 && kernel_size[1] == 1) {
            const uint32_t full_k_mm = full_inner_dim_k_ntiles;  // 1x1: = in_ch_padded/32
            // [#54488] Same small-bank spill as the split-path Program B above: on a ~2.68 MB Quasar bank the
            // wide 1x1 weights CB (conv3 256->1024 / 512->2048, downsample) clashes with L1, so spill harder.
            const bool small_bank_mm =
                device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1) < (3ull * 1024 * 1024);
            const uint32_t kSingleBlockFitTiles = small_bank_mm ? 256u : 512u;
            const uint32_t kSpillTargetTiles = small_bank_mm ? 64u : 256u;
            auto kspill_in0_bw = [&](uint32_t per_core_n) -> uint32_t {
                if (per_core_n == 0 || per_core_n * full_k_mm <= kSingleBlockFitTiles) {
                    return full_k_mm;
                }
                uint32_t k_blk = full_k_mm;
                while (k_blk > 1 && ((full_k_mm % k_blk) != 0 || k_blk * per_core_n > kSpillTargetTiles)) {
                    k_blk--;
                }
                return k_blk;
            };
            if (auto* c1 = std::get_if<
                    ttnn::operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
                    &program_config.value())) {
                c1->in0_block_w = kspill_in0_bw(c1->per_core_N);
            } else if (
                auto* c2 = std::get_if<
                    ttnn::operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCastProgramConfig>(
                    &program_config.value())) {
                c2->in0_block_w = kspill_in0_bw(c2->per_core_N);
            }
        }
    }

    ttnn::Tensor matmul_output = ttnn::operations::experimental::quasar::matmul::linear(
        input_tensor_post_tm,
        weight_tensor_on_device,
        bias_tensor_on_device,
        false,
        false,
        mm_output_memory_config,
        output_dtype,
        program_config,
        // for sharded input, activation is set on program config
        input_tensor_post_tm.is_sharded() ? std::nullopt : conv_config.activation,
        compute_config);

    if (should_deallocate_act) {
        input_tensor_post_tm.deallocate(/*force*/ true);
    }
    if (memory_config.has_value() && memory_config.value() != matmul_output.memory_config()) {
        matmul_output = ttnn::operations::experimental::quasar::to_memory_config(
            matmul_output, memory_config.value(), std::nullopt);
    }

    return {
        fix_conv_output_logical_nhw(matmul_output, batch_size, output_height, output_width),
        output_height,
        output_width,
        weight_tensor_on_device,
        bias_tensor_on_device};
}

ResultWithOptions result_to_result_with_options(
    const Result& result, const bool return_output_dim, const bool return_weights_and_bias) {
    if (return_output_dim && return_weights_and_bias) {
        return std::make_tuple(
            std::get<0>(result),
            std::make_tuple(std::get<1>(result), std::get<2>(result)),
            std::make_tuple(std::get<3>(result), std::get<4>(result)));
    }
    if (return_output_dim) {
        return std::make_tuple(std::get<0>(result), std::make_tuple(std::get<1>(result), std::get<2>(result)));
    }
    if (return_weights_and_bias) {
        return std::make_tuple(std::get<0>(result), std::make_tuple(std::get<3>(result), std::get<4>(result)));
    }
    return std::get<0>(result);
}

class Conv2dSliceAttr : public ttnn::operations::op_slicing::OpSliceAttr {
    using OptionalRefTensor = std::optional<std::reference_wrapper<ttnn::Tensor>>;

    Conv2dConfig auto_slice_conv_config;
    uint32_t batch_size;
    IOShape input_shape;
    uint32_t input_channels;
    uint32_t output_channels;
    std::array<uint32_t, 2> kernel_size;
    std::array<uint32_t, 2> stride;
    std::array<uint32_t, 4> padding_n4;
    std::array<uint32_t, 2> dilation;
    uint32_t groups;
    tt::tt_metal::Layout input_layout;
    tt::tt_metal::DataType input_dtype;
    tt::tt_metal::DataType output_dtype;
    Tensor& weight_tensor;
    OptionalRefTensor bias_tensor;
    Conv2dConfig conv_config;
    DeviceComputeKernelConfig compute_config;
    MeshDevice* device;

public:
    Conv2dSliceAttr(
        uint32_t batch_size,
        IOShape input_shape,
        uint32_t input_channels,
        uint32_t output_channels,
        std::array<uint32_t, 2> kernel_size,
        std::array<uint32_t, 2> stride,
        std::array<uint32_t, 4> padding_n4,
        std::array<uint32_t, 2> dilation,
        uint32_t groups,
        tt::tt_metal::Layout input_layout,
        tt::tt_metal::DataType input_dtype,
        tt::tt_metal::DataType output_dtype,
        Tensor& weight_tensor,
        OptionalRefTensor bias_tensor,
        const Conv2dConfig& conv_config,
        const DeviceComputeKernelConfig& compute_config,
        MeshDevice* device) :
        batch_size(batch_size),
        input_shape(input_shape),
        input_channels(input_channels),
        output_channels(output_channels),
        kernel_size(kernel_size),
        stride(stride),
        padding_n4(padding_n4),
        dilation(dilation),
        groups(groups),
        input_layout(input_layout),
        input_dtype(input_dtype),
        output_dtype(output_dtype),
        weight_tensor(weight_tensor),
        bias_tensor(bias_tensor),
        conv_config(conv_config),
        compute_config(compute_config),
        device(device) {}

    std::tuple<std::tuple<IOShape, IOShape>, std::array<uint32_t, 4>> get_input_slice_and_padding(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const {
        auto [output_slice_height_start, output_slice_width_start] = output_slice_start;
        auto [output_slice_height_end, output_slice_width_end] = output_slice_end;
        auto [input_height, input_width] = input_shape;

        // Calculate required input slice range based on output slice
        // Formula: input_start = (output_start * stride) - padding
        // Formula: input_end = ((output_end - 1) * stride) - padding + dilated_kernel_size
        int input_slice_height_start = (output_slice_height_start * stride[0]) - padding_n4[0];
        int input_slice_height_end = ((output_slice_height_end - 1) * stride[0]) - padding_n4[0] +
                                     ((kernel_size[0] - 1) * (dilation[0] - 1)) + kernel_size[0];
        int input_slice_width_start = (output_slice_width_start * stride[1]) - padding_n4[2];
        int input_slice_width_end = ((output_slice_width_end - 1) * stride[1]) - padding_n4[2] +
                                    ((kernel_size[1] - 1) * (dilation[1] - 1)) + kernel_size[1];

        // Calculate padding needed if input slice extends beyond input tensor
        uint32_t pad_top = std::max<int>(0, -input_slice_height_start);
        uint32_t pad_bottom = std::max<int>(0, input_slice_height_end - input_height);
        uint32_t pad_left = std::max<int>(0, -input_slice_width_start);
        uint32_t pad_right = std::max<int>(0, input_slice_width_end - input_width);

        // Clamp input slice to valid input tensor bounds
        input_slice_height_start = std::max<int>(0, input_slice_height_start);
        input_slice_height_end = std::min<int>(input_height, input_slice_height_end);
        input_slice_width_start = std::max<int>(0, input_slice_width_start);
        input_slice_width_end = std::min<int>(input_width, input_slice_width_end);

        // Calculate full output dimensions
        auto [output_height, output_width] = calculate_output_image_size(
            std::array<uint32_t, 2>{input_height, input_width}, kernel_size, stride, padding_n4, dilation);

        // Special handling for edges: if output slice starts/ends at tensor boundary,
        // use the full original padding and reset input slice to tensor boundary
        if (output_slice_height_start == 0) {
            pad_top = padding_n4[0];
            input_slice_height_start = 0;
        }
        if (output_slice_height_end == output_height) {
            pad_bottom = padding_n4[1];
            input_slice_height_end = input_height;
        }
        if (output_slice_width_start == 0) {
            pad_left = padding_n4[2];
            input_slice_width_start = 0;
        }
        if (output_slice_width_end == output_width) {
            pad_right = padding_n4[3];
            input_slice_width_end = input_width;
        }
        uint32_t output_slice_width = output_slice_width_end - output_slice_width_start;
        // Apply width rounding and adjust right padding if necessary
        uint32_t width_rounding_value =
            (conv_config.output_layout == tt::tt_metal::Layout::TILE) ? tt::constants::TILE_HEIGHT : 1;

        // One slice covering the whole output. Checking the input slice instead is wrong: with a large dilation
        // on a small input, every output slice can need the whole input.
        const bool single_slice = output_slice_height_start == 0 && output_slice_height_end == output_height &&
                                  output_slice_width_start == 0 && output_slice_width_end == output_width;

        if (output_slice_width % width_rounding_value != 0 && !single_slice) {
            uint32_t additional_padded_width = width_rounding_value - (output_slice_width % width_rounding_value);
            log_trace(
                tt::LogOp,
                "Conv2d DRAM Slicing: Additional padding of {} added to the right side.",
                additional_padded_width);
            pad_right += additional_padded_width * stride[1];  // Adjust right padding
        }

        return {
            {{input_slice_height_start, input_slice_width_start}, {input_slice_height_end, input_slice_width_end}},
            {pad_top, pad_bottom, pad_left, pad_right}};
    }

    std::tuple<IOShape, IOShape> get_input_slice(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const override {
        return std::get<0>(get_input_slice_and_padding(output_slice_start, output_slice_end));
    }

    uint32_t get_L1_usage(
        const IOShape& output_slice_start,
        const IOShape& output_slice_end,
        const op_slicing::Op2DSliceConfig& slice_config) const override {
        // Remove this->conv_config from scope so that for each slice, conv_config can be calculated independently.
        auto conv_config = this->conv_config;
        bool mm_conv = use_matmul_for_1x1_conv(kernel_size, stride, padding_n4, dilation, groups, conv_config);
        TT_FATAL(!mm_conv, "Conv2D DRAM with matmul should never use the slicing code path.");

        auto [input_slicing, slice_padding] = get_input_slice_and_padding(output_slice_start, output_slice_end);
        auto [input_slice_start, input_slice_end] = input_slicing;
        auto [input_slice_height_start, input_slice_width_start] = input_slice_start;
        auto [input_slice_height_end, input_slice_width_end] = input_slice_end;
        auto input_slice_height = input_slice_height_end - input_slice_height_start;
        auto input_slice_width = input_slice_width_end - input_slice_width_start;

        auto [output_slice_height, output_slice_width] = calculate_output_image_size(
            {input_slice_height, input_slice_width}, kernel_size, stride, slice_padding, dilation);
        auto compute_grid = device->compute_with_storage_grid_size();
        log_trace(
            tt::LogOp,
            "Conv2D DRAM Auto Slice Max Input Size : {}x{}, Max Output Size : {}x{}",
            input_slice_height,
            input_slice_width,
            output_slice_height,
            output_slice_width);

        auto sliced_input_tensor_memory_config = get_input_memory_config(output_slice_start, output_slice_end);
        if (!conv_config.shard_layout.has_value()) {
            conv_config.shard_layout = sliced_input_tensor_memory_config.memory_layout();
        }
        auto conv_L1_usage = calculate_L1_usage_for_conv_op(
            *device,
            batch_size,
            input_channels,
            output_channels,
            input_slice_height,
            input_slice_width,
            output_slice_height,
            output_slice_width,
            kernel_size,
            stride,
            slice_padding,
            dilation,
            groups,
            bias_tensor.has_value(),
            input_dtype,
            output_dtype,
            input_layout,
            compute_grid,
            false,
            conv_config.shard_layout.value(),
            compute_config,
            conv_config,
            sliced_input_tensor_memory_config);
        // This port materialises the block-sharded ACT_ROW_MAJOR DFB the shared estimate treats as overlapped
        // (see block_sharded_act_rm_extra_bytes_qsr); without it the slicer stops one slice too early.
        const uint32_t block_act_rm_extra = block_sharded_act_rm_extra_bytes_qsr(
            *device,
            batch_size,
            input_channels,
            output_channels,
            input_slice_height,
            input_slice_width,
            output_slice_height,
            output_slice_width,
            kernel_size,
            dilation,
            groups,
            bias_tensor.has_value(),
            input_dtype,
            output_dtype,
            input_layout,
            compute_grid,
            false,
            compute_config,
            conv_config,
            sliced_input_tensor_memory_config);
        conv_L1_usage.conv_op_size += block_act_rm_extra;
        conv_L1_usage.total_size += block_act_rm_extra;

        log_trace(
            tt::LogOp,
            "Conv DRAM Auto slicing: num_slices = {}, input_memory_config = {}, L1 usage = {}",
            slice_config.num_slices,
            sliced_input_tensor_memory_config,
            conv_L1_usage);
        return std::max(conv_L1_usage.halo_input_size + conv_L1_usage.halo_output_size, conv_L1_usage.total_size);
    }

    tt::tt_metal::MemoryConfig get_input_memory_config(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const override {
        auto compute_grid_size = device->compute_with_storage_grid_size();
        auto conv_config = this->conv_config;

        auto [input_slicing, slice_padding] = get_input_slice_and_padding(output_slice_start, output_slice_end);
        auto [input_start, input_end] = input_slicing;
        uint32_t input_slice_height = std::get<0>(input_end) - std::get<0>(input_start);
        uint32_t input_slice_width = std::get<1>(input_end) - std::get<1>(input_start);
        // Use padded output dimensions to match what the halo op actually produces.
        // The halo output is tile-aligned, so edge slices get additional padding
        // (e.g., output width 4 pads to 32). Without this, the shard spec is computed
        // for the unpadded dimensions, leading to L1 underestimation.
        auto [output_slice_height, output_slice_width] = calculate_output_image_size(
            {input_slice_height, input_slice_width}, kernel_size, stride, slice_padding, dilation);

        // One slice covering the whole output (see get_input_slice_and_padding).
        const auto [full_output_height, full_output_width] = calculate_output_image_size(
            std::array<uint32_t, 2>{std::get<0>(input_shape), std::get<1>(input_shape)},
            kernel_size,
            stride,
            padding_n4,
            dilation);
        const bool single_slice =
            std::get<0>(output_slice_start) == 0 && std::get<0>(output_slice_end) == full_output_height &&
            std::get<1>(output_slice_start) == 0 && std::get<1>(output_slice_end) == full_output_width;

        if (!conv_config.shard_layout.has_value()) {
            if (!conv_config.weights_dtype.has_value()) {
                conv_config.weights_dtype = weight_tensor.dtype();
            }
            conv_config = determine_conv_config_for_auto_shard_qsr(
                *device,
                conv_config,
                false,
                batch_size,
                input_channels,
                output_channels,
                output_slice_height,
                output_slice_width,
                weight_tensor.logical_shape()[3],
                input_slice_height,
                input_slice_width,
                device->compute_with_storage_grid_size(),
                input_layout,
                input_dtype,
                output_dtype,
                std::nullopt,
                kernel_size,
                stride,
                dilation,
                padding_n4,
                groups,
                bias_tensor.has_value(),
                compute_config,
                device->allocator()->get_statistics(tt::tt_metal::BufferType::L1).total_free_bytes);
        }
        TT_FATAL(conv_config.shard_layout.has_value(), " Conv2D DRAM Slicing must have a shard layout set.");

        ShardOrientation shard_orientation =
            conv_config.transpose_shards ? ShardOrientation::COL_MAJOR : ShardOrientation::ROW_MAJOR;
        auto sliced_input_tensor_memory_config = std::get<1>(determine_input_memory_config(
            conv_config.shard_layout.value(),
            shard_orientation,
            batch_size,
            ttnn::Shape({batch_size, input_slice_height, input_slice_width, input_channels}),
            ttnn::Shape({batch_size, output_slice_height, output_slice_width, output_channels}),
            false,
            compute_grid_size,
            input_layout,
            single_slice ? BufferType::L1 : BufferType::DRAM,
            tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment()));
        return sliced_input_tensor_memory_config;
    }

    std::string name() const override { return "Conv2D"; }

    std::vector<ttnn::Tensor> run_L1_op(
        const ttnn::Tensor& sliced_input_tensor,
        const IOShape& output_slice_start,
        const IOShape& output_slice_end) override {
        // Use helper function to calculate slice bounds and padding
        auto [input_slicing, this_op_padding] = get_input_slice_and_padding(output_slice_start, output_slice_end);
        auto [input_slice_start, input_slice_end] = input_slicing;
        auto [input_slice_height_start, input_slice_width_start] = input_slice_start;
        auto [input_slice_height_end, input_slice_width_end] = input_slice_end;
        // Calculate dimensions directly from result
        uint32_t input_slice_height = input_slice_height_end - input_slice_height_start;
        uint32_t input_slice_width = input_slice_width_end - input_slice_width_start;

        if (!conv_config.shard_layout.has_value() && sliced_input_tensor.is_sharded()) {
            conv_config.shard_layout = sliced_input_tensor.memory_config().memory_layout();
        }
        auto conv_config_l1 = conv_config;

        conv_config_l1.deallocate_activation = true;
        conv_config_l1.reallocate_halo_output = true;

        // Force Conv2d_L1 to always output tiled layout to reduce CB Memory usage.
        conv_config_l1.output_layout = Layout::TILE;

        auto conv2d_result = conv2d_L1(
            sliced_input_tensor,
            weight_tensor,
            device,
            input_channels,
            output_channels,
            batch_size,
            input_slice_height,
            input_slice_width,
            kernel_size,
            stride,
            this_op_padding,
            dilation,
            groups,
            output_dtype,
            bias_tensor,
            conv_config_l1,
            compute_config,
            std::nullopt);
        weight_tensor = std::get<3>(conv2d_result);
        if (bias_tensor.has_value()) {
            bias_tensor->get() = std::get<4>(conv2d_result).value();
        }
        return {std::get<0>(conv2d_result)};
    }
};

// This function is used for DRAM Slicing
// It divides the output tensor into slices, and calculates the corresponding input slices.
// Uses ttnn::slice to slice the input tensor and bring it to L1.
// Calls conv2d_L1 to perform the convolution on the sliced input tensor.
// Finally, it uses ttnn::experimental::slice_write to write the output tensor back to DRAM.
// The function is called in a loop for each slice of the output tensor.
// The Conv2dSliceConfig is used to determine the slicing configuration. The dimension along which it is sliced, and the
// number of such slices.
// Conv2dConfig does not control the final output, but rather the conv2d_L1 function that is called internally.
Result conv2d_DRAM(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config_,
    const std::optional<const Conv2dSliceConfig>& dram_slice_config_) {
    Conv2dConfig conv_config = with_split_reader_resolved(conv_config_.value_or(Conv2dConfig()));
    const DataType output_dtype = dtype.value_or(input_tensor.dtype());
    std::array<uint32_t, 4> padding_n4 = sliding_window::get_pair_n4_padding(padding);
    bool mm_conv = use_matmul_for_1x1_conv(kernel_size, stride, padding_n4, dilation, groups, conv_config);
    // Use weights_dtype from config if set, otherwise use weight tensor's dtype
    DataType weight_dtype = conv_config.weights_dtype.value_or(weight_tensor.dtype());
    DeviceComputeKernelConfig compute_config =
        compute_config_.value_or(get_conv_default_compute_kernel_config(device, input_tensor.dtype(), weight_dtype));
    TT_FATAL(
        !conv_config.override_output_sharding_config,
        "Conv2D DRAM slicing doesn't support override_output_sharding_config.");

    // Fold the input tensor if required - this may update mm_conv after folding
    ttnn::Tensor input_tensor_on_device = fold_input_tensor_if_required(
        input_tensor,
        device,
        batch_size,
        input_height,
        input_width,
        in_channels,
        kernel_size,
        stride,
        dilation,
        padding_n4,
        mm_conv,
        conv_config);
    if (!is_device_tensor(input_tensor_on_device)) {
        input_tensor_on_device =
            ttnn::operations::core::to_device(input_tensor_on_device, device, ttnn::DRAM_MEMORY_CONFIG);
    }

    // After folding, check if this can be implemented as matmul and delegate to conv2d_L1
    // Note: mm_conv may have been updated by fold_input_tensor_if_required
    if (mm_conv) {
        return conv2d_L1(
            input_tensor_on_device,
            weight_tensor,
            device,
            in_channels,
            out_channels,
            batch_size,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding_n4,
            dilation,
            groups,
            output_dtype,
            bias_tensor,
            conv_config,
            compute_config_,
            memory_config_);
    }

    // DRAM slicing path - only executed when mm_conv is false
    const bool should_deallocate_act = conv_config.deallocate_activation && !input_tensor.memory_config().is_dram();
    ttnn::Tensor weight_tensor_on_device;
    std::optional<ttnn::Tensor> bias_tensor_on_device;
    if (memory_config_.has_value()) {
        log_warning(
            tt::LogOp,
            "Conv2D DRAM doesn't support specifying memory config, as the output will always be DRAM Interleaved");
    }

    TT_FATAL(
        !(conv_config.output_layout == Layout::ROW_MAJOR && output_dtype == DataType::BFLOAT8_B),
        "Conv output can't be in Row Major if output dtype is BFloat8_B.");

    auto [output_height, output_width] =
        calculate_output_image_size({input_height, input_width}, kernel_size, stride, padding_n4, dilation);

    if (!conv_config.weights_dtype.has_value()) {
        conv_config.weights_dtype = weight_tensor.dtype();
    }

    // [#48552] padded_slice (run_sliced_op's per-slice input gather) selects its factory by INPUT LAYOUT:
    // ROW_MAJOR -> PaddedSliceRMProgramFactory (data-movement only, Quasar-safe); TILE ->
    // PaddedSliceTileProgramFactory, whose untilize ComputeKernel is UNPORTED on Quasar and throws
    // "ComputeKernel is not supported on Quasar. Use QuasarComputeKernel instead." The conv im2col reader
    // consumes ROW_MAJOR sticks and tilizes internally (Program A), so force the sliced source to ROW_MAJOR
    // here. This is inside conv2d_DRAM so it covers BOTH callers -- the conv2d_L1 DFB-ring guard and the
    // top-level determine_conv2d_execution_path DRAM route. No-op for the already-RM stem.
    if (input_tensor_on_device.layout() != Layout::ROW_MAJOR) {
        input_tensor_on_device =
            ttnn::operations::experimental::quasar::to_layout(input_tensor_on_device, Layout::ROW_MAJOR);
    }
    const auto unflattened_input_shape = ttnn::Shape{batch_size, input_height, input_width, in_channels};
    input_tensor_on_device = ttnn::operations::experimental::quasar::reshape(
        input_tensor_on_device, unflattened_input_shape, unflattened_input_shape);
    TT_FATAL(input_tensor_on_device.memory_config().is_dram(), "Conv DRAM expects the input tensor to be in DRAM.");
    TT_FATAL(
        input_tensor_on_device.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Input Tensor to Conv DRAM should be in Interleaved Memory Layout");

    ttnn::Tensor dram_output_tensor = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({batch_size, output_height, output_width, out_channels}),
            tt::tt_metal::TensorLayout(
                output_dtype,
                tt::tt_metal::PageConfig(conv_config.output_layout),
                MemoryConfig{
                    TensorMemoryLayout::INTERLEAVED,
                    BufferType::DRAM,
                })),
        device);

    weight_tensor_on_device = weight_tensor;
    bias_tensor_on_device = bias_tensor;
    auto slice_attr = Conv2dSliceAttr(
        batch_size,
        {input_height, input_width},
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding_n4,
        dilation,
        groups,
        input_tensor_on_device.layout(),  // ROW_MAJOR (forced above) so the per-slice conv matches the RM padded_slice
        input_tensor.dtype(),
        output_dtype,
        std::ref(weight_tensor_on_device),
        bias_tensor_on_device.has_value() ? std::make_optional(std::ref(bias_tensor_on_device.value())) : std::nullopt,
        conv_config,
        compute_config,
        device);

    std::vector<std::reference_wrapper<Tensor>> output_tensors = {std::ref(dram_output_tensor)};
    ttnn::operations::experimental::quasar::op_slicing::run_sliced_op(
        input_tensor_on_device, output_tensors, &slice_attr, dram_slice_config_);

    if (should_deallocate_act) {
        input_tensor_on_device.deallocate(true);
    }
    const auto flattened_output_shape = flatten_4d_shape(dram_output_tensor.logical_shape());
    const auto flattened_padded_output_shape = flatten_4d_shape(dram_output_tensor.padded_shape());

    dram_output_tensor = ttnn::operations::experimental::quasar::reshape(
        dram_output_tensor, flattened_output_shape, flattened_padded_output_shape);

    return {dram_output_tensor, output_height, output_width, weight_tensor_on_device, bias_tensor_on_device};
}

Conv2dResultWithOptions conv2d_native(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config_,
    bool return_output_dim,
    bool return_weights_and_bias) {
    using operations::conv::Conv2dExecutionPath;
    using operations::conv::determine_conv2d_execution_path;
    // Determine execution path based on configuration and input properties
    Conv2dExecutionPath path = determine_conv2d_execution_path(input_tensor, slice_config_);

    // Execute L1 path
    if (path == Conv2dExecutionPath::L1) {
        log_trace(tt::LogOp, "Conv2d L1 {}", slice_config_.has_value() ? "with slice config" : "without slice config");
        return result_to_result_with_options(
            conv2d_L1(
                input_tensor,
                weight_tensor,
                device,
                in_channels,
                out_channels,
                batch_size,
                input_height,
                input_width,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                dtype,
                bias_tensor,
                conv_config_,
                compute_config_,
                memory_config),
            return_output_dim,
            return_weights_and_bias);
    }

    // Execute DRAM path
    log_trace(tt::LogOp, "Conv2d DRAM {}", slice_config_.has_value() ? "with slice config" : "without slice config");
    return result_to_result_with_options(
        conv2d_DRAM(
            input_tensor,
            weight_tensor,
            device,
            in_channels,
            out_channels,
            batch_size,
            input_height,
            input_width,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            dtype,
            bias_tensor,
            conv_config_,
            compute_config_,
            memory_config,
            slice_config_),
        return_output_dim,
        return_weights_and_bias);
}

Conv2dResultWithOptions conv2d_force_native(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config_,
    bool return_output_dim,
    bool return_weights_and_bias) {
    return conv2d_native(
        input_tensor,
        weight_tensor,
        device,
        in_channels,
        out_channels,
        batch_size,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        dtype,
        bias_tensor,
        conv_config_,
        compute_config_,
        memory_config,
        slice_config_,
        return_output_dim,
        return_weights_and_bias);
}

Conv2dResultWithOptions conv2d_force_codegen(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config_,
    bool return_output_dim,
    bool return_weights_and_bias) {
    const auto call = conv2d_codegen::make_call(
        input_tensor,
        weight_tensor,
        device,
        in_channels,
        out_channels,
        batch_size,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        dtype,
        bias_tensor,
        conv_config_,
        compute_config_,
        memory_config,
        slice_config_);
    TT_FATAL(conv2d_codegen::supported_arch(call), "conv2d: the codegen path does not run on this architecture");
    TT_FATAL(
        conv2d_codegen::supported_execution_controls(call),
        "conv2d: the codegen path does not take a slice_config or a conv_config that pins the sharding");
    const std::string refusal = conv2d_codegen::scope_refusal(call);
    TT_FATAL(refusal.empty(), "conv2d: the codegen path does not take this call: {}", refusal);
    const auto choice = conv2d_codegen::plan_of_call(call);
    TT_FATAL(choice.plan.has_value(), "conv2d: the codegen path has no plan for this call: {}", choice.refusal);
    std::string no_room;
    const auto result = conv2d_codegen::run(call, &no_room);
    TT_FATAL(result.has_value(), "conv2d: no plan of the codegen path fits L1 as it is at this call ({})", no_room);
    return result_to_result_with_options(*result, return_output_dim, return_weights_and_bias);
}

}  // namespace ttnn::operations::experimental::quasar::detail

namespace ttnn::operations::experimental::quasar {

Conv2dResultWithOptions conv2d(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    MeshDevice* device,
    uint32_t in_channels,
    uint32_t out_channels,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    const std::optional<const DataType>& dtype,
    const std::optional<const ttnn::Tensor>& bias_tensor,
    const std::optional<const Conv2dConfig>& conv_config_,
    const std::optional<const DeviceComputeKernelConfig>& compute_config_,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const Conv2dSliceConfig>& slice_config_,
    bool return_output_dim,
    bool return_weights_and_bias) {
    const auto call = conv2d_codegen::make_call(
        input_tensor,
        weight_tensor,
        device,
        in_channels,
        out_channels,
        batch_size,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        dtype,
        bias_tensor,
        conv_config_,
        compute_config_,
        memory_config,
        slice_config_);
    // Where the route took the call and none of its plans ran: what they take of L1 and what L1 had for them.
    std::string no_room;
    if (conv2d_codegen::routes_to_codegen(call)) {
        // The codegen path runs the call unless L1 holds tensors that leave none of its plans room (run): the native
        // op then takes it, as it takes a call the route refuses.
        if (const auto result = conv2d_codegen::run(call, &no_room)) {
            return detail::result_to_result_with_options(*result, return_output_dim, return_weights_and_bias);
        }
    }
    // The native op cannot take a weight that only the codegen path reads: the one call that does not fall back.
    TT_FATAL(
        !conv2d_codegen::weight_in_codegen_layout_only(call),
        "conv2d: the weight was prepared by the codegen path, in a layout the native op does not read, and this call "
        "runs on the native op{}; pass the host weight instead{}",
        no_room.empty() ? std::string() : fmt::format(": no plan of the codegen path fits L1 as it is ({})", no_room),
        no_room.empty() ? "" : ", or free L1 below its tensors");
    return detail::conv2d_native(
        input_tensor,
        weight_tensor,
        device,
        in_channels,
        out_channels,
        batch_size,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        dtype,
        bias_tensor,
        conv_config_,
        compute_config_,
        memory_config,
        slice_config_,
        return_output_dim,
        return_weights_and_bias);
}

}  // namespace ttnn::operations::experimental::quasar

namespace ttnn::operations::experimental::quasar::detail {

std::unique_ptr<op_slicing::OpSliceAttr> get_conv2d_slice_attr(
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    uint32_t in_channels,
    uint32_t out_channels,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::array<uint32_t, 4> padding_n4,
    std::array<uint32_t, 2> dilation,
    uint32_t groups,
    Layout input_layout,
    DataType input_dtype,
    DataType conv_output_dtype,
    Tensor& weight_tensor,
    std::optional<std::reference_wrapper<Tensor>> bias_tensor,
    const Conv2dConfig& conv_config_,
    const DeviceComputeKernelConfig& compute_config,
    MeshDevice* device) {
    return std::unique_ptr<op_slicing::OpSliceAttr>(new Conv2dSliceAttr(
        batch_size,
        {input_height, input_width},
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding_n4,
        dilation,
        groups,
        input_layout,
        input_dtype,
        conv_output_dtype,
        weight_tensor,
        bias_tensor,
        conv_config_,
        compute_config,
        device));
}
}  // namespace ttnn::operations::experimental::quasar::detail
