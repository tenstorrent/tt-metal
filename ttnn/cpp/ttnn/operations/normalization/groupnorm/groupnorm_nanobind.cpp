// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <tuple>
#include <cstdint>

#include "ttnn/device.hpp"
#include "groupnorm_grid_utils.hpp"
#include "groupnorm_input_mask.hpp"

namespace ttnn::operations::normalization::detail {

namespace {
void bind_normalization_group_norm_helpers(nb::module_& mod) {
    // TODO(group_norm generated op): bind `ttnn.group_norm` here (the generated GroupNorm op that
    // replaces the deleted native one). New API: group_norm(input, num_groups, epsilon, weight, bias,
    // inplace, memory_config, compute_kernel_config). Until then `ttnn.group_norm` is not registered.
    //
    // Kept bindings below are used by surviving code:
    //   create_group_norm_input_mask -> ttnn.experimental.dit_fused_distributed_groupnorm callers (tt_dit)
    //   determine_expected_group_norm_sharded_config_and_grid_size -> sharded input layout helper
    //     (SD1.4 WH, unet_3d, docs example)
    mod.def(
        "create_group_norm_input_mask",
        [](std::int64_t num_channel,
           std::int64_t num_groups,
           std::int64_t num_cores_across_channel,
           DataType data_type,
           std::int64_t tile_height,
           std::int64_t tile_width,
           std::int64_t rows_in_last_tile) {
            return create_group_norm_input_mask(
                num_channel,
                num_groups,
                num_cores_across_channel,
                data_type,
                tile_height,
                tile_width,
                rows_in_last_tile);
        },
        nb::arg("num_channel"),
        nb::arg("num_groups"),
        nb::arg("num_cores_across_channel"),
        nb::arg("data_type") = DataType::BFLOAT16,
        nb::arg("tile_height") = 32,
        nb::arg("tile_width") = 32,
        nb::arg("rows_in_last_tile") = 0,
        R"doc(
            C++ implementation of create_group_norm_input_mask.
            Returns a ttnn.Tensor of shape [1, num_groups, 32, 32*block_wt], dtype=ttnn.DataType.BFLOAT16.

            rows_in_last_tile (= ``logical_hw % 32``) is for non-tile-aligned H*W. It appends a
            second set of groups -- shape becomes [1, 2*num_groups, 32, 32*block_wt] -- identical
            to the first but with rows >= rows_in_last_tile zeroed, which group_norm selects on
            each batch's final row-tile. Leave at 0 for tile-aligned H*W; without it, group_norm
            derives the second set with a device-side multiply+concat on every call.
        )doc");
    mod.def(
        "determine_expected_group_norm_sharded_config_and_grid_size",
        [](ttnn::MeshDevice* device,
           std::uint32_t num_channels,
           int num_groups,
           std::uint32_t input_nhw,
           bool is_height_sharded,
           bool is_row_major) {
            TT_FATAL(
                device != nullptr,
                "determine_expected_group_norm_sharded_config_and_grid_size: device must not be null.");
            const auto grid = device->compute_with_storage_grid_size();
            auto result = ttnn::operations::normalization::determine_expected_group_norm_sharded_config_and_grid_size(
                grid, num_channels, num_groups, input_nhw, is_height_sharded, is_row_major);
            return std::make_tuple(result.memory_config, result.core_grid);
        },
        nb::kw_only(),
        nb::arg("device"),
        nb::arg("num_channels"),
        nb::arg("num_groups"),
        nb::arg("input_nhw"),
        nb::arg("is_height_sharded"),
        nb::arg("is_row_major") = false,
        R"doc(
    Derive sharded memory config and grid for group norm.

    - num_channels must be divisible by num_groups and 32 (tile width).
    - input_nhw is N*H*W in logical units; padded to core multiples.
    - If is_height_sharded: shard along NHW only; channels per core is all C.
      Otherwise: shard across channels and NHW (BLOCK_SHARDED).
    - is_row_major toggles shard shape orientation.

    Keyword-only arguments. Uses ``device.compute_with_storage_grid_size()``.

    Returns: ``(MemoryConfig, CoreGrid)`` for L1 height- or block-sharded group norm.
        )doc");
}
}  // namespace

void bind_normalization_group_norm(nb::module_& mod) { bind_normalization_group_norm_helpers(mod); }

}  // namespace ttnn::operations::normalization::detail
