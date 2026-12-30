// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "grouped_dynamic_conv.hpp"

#include <algorithm>
#include <array>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>

#include "device/grouped_dynamic_conv_device_operation.hpp"
#include "device/grouped_dynamic_conv_layout.hpp"
#include "metal/common/program_utils.hpp"

namespace ttml::metal {

namespace {

using Mode = ops::grouped_dynamic_conv::device::GroupedDynamicConvMode;
using tt::constants::TILE_HEIGHT;
using tt::constants::TILE_WIDTH;

// Row splits for d base_kernel: the split count with the least work on the busiest cores, in tiles. The conv's walks up
// to ceil(units / cores) units of rows_per_split row tiles; the sum's then reads row_splits partials for each of its up
// to ceil(channel_tiles / cores) output tiles, counted twice as each partial is also written. The smallest such count
// on a tie.
uint32_t grad_base_row_splits(const ttnn::Tensor& input) {
    const auto& x = input.padded_shape();
    const uint32_t row_tiles = x[0] * x[1] * x[2] / TILE_HEIGHT;
    const uint32_t channel_tiles = x[3] / TILE_WIDTH;
    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint64_t cores = static_cast<uint64_t>(grid.x) * grid.y;
    uint32_t best = 1U;
    uint64_t best_load = ~uint64_t{0};
    for (uint32_t s = 1U; s <= row_tiles; ++s) {
        const uint32_t per_split = ops::grouped_dynamic_conv::rows_per_split(row_tiles, s);
        if ((s - 1U) * per_split >= row_tiles) {
            continue;  // the last split would be empty: a smaller count gives the same runs
        }
        const uint64_t units = static_cast<uint64_t>(channel_tiles) * s;
        const uint64_t sum_load = s > 1U ? (channel_tiles + cores - 1U) / cores * s * 2U : 0U;
        const uint64_t load = (units + cores - 1U) / cores * per_split + sum_load;
        if (load < best_load) {
            best = s;
            best_load = load;
        }
    }
    return best;
}

ttnn::Tensor grad(
    Mode mode,
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    uint32_t block_size,
    uint32_t group_size) {
    return ttnn::prim::ttml_grouped_dynamic_conv(
        input, dynamic_kernel, base_kernel, mode, block_size, group_size, grad_output);
}

}  // namespace

ttnn::Tensor grouped_dynamic_conv_fw(
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    uint32_t block_size,
    uint32_t group_size) {
    return ttnn::prim::ttml_grouped_dynamic_conv(
        input, dynamic_kernel, base_kernel, Mode::Forward, block_size, group_size);
}

ttnn::Tensor grouped_dynamic_conv_grad_input(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    uint32_t block_size,
    uint32_t group_size) {
    return grad(Mode::GradInput, grad_output, input, dynamic_kernel, base_kernel, block_size, group_size);
}

ttnn::Tensor grouped_dynamic_conv_grad_dynamic(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    uint32_t block_size,
    uint32_t group_size) {
    return grad(Mode::GradDynamic, grad_output, input, dynamic_kernel, base_kernel, block_size, group_size);
}

ttnn::Tensor grouped_dynamic_conv_grad_base(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    uint32_t block_size,
    uint32_t group_size) {
    const uint32_t row_splits = grad_base_row_splits(input);
    auto partials = ttnn::prim::ttml_grouped_dynamic_conv(
        input, dynamic_kernel, base_kernel, Mode::GradBase, block_size, group_size, grad_output, row_splits);
    if (row_splits > 1U) {
        partials = ttnn::sum(partials, ttsl::SmallVector<int>{0}, /*keepdim=*/true);
    }
    return ttnn::typecast(partials, ttnn::DataType::BFLOAT16);
}

bool grouped_dynamic_conv_fits_l1(const ttnn::Tensor& input, uint32_t kernel_size, uint32_t group_size) {
    const uint64_t available = available_l1_bytes(*input.device());
    constexpr std::array kModes{Mode::Forward, Mode::GradInput, Mode::GradDynamic, Mode::GradBase};
    return std::all_of(kModes.begin(), kModes.end(), [&](Mode mode) {
        return ops::grouped_dynamic_conv::device::cb_bytes(mode, kernel_size, group_size) <= available;
    });
}

}  // namespace ttml::metal
