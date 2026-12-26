// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "grouped_dynamic_conv.hpp"

#include <fmt/format.h>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "device/grouped_dynamic_conv_device_operation.hpp"
#include "device/grouped_dynamic_conv_layout.hpp"

namespace ttml::metal {

namespace {

using ops::grouped_dynamic_conv::ConstantsLayout;
using Mode = ops::grouped_dynamic_conv::device::GroupedDynamicConvMode;
constexpr uint32_t kTile = 32U;

ttnn::Tensor grad(
    Mode mode,
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size) {
    return ttnn::prim::ttml_grouped_dynamic_conv(
        input, dynamic_kernel, base_kernel, constants, mode, block_size, group_size, grad_output);
}

}  // namespace

ttnn::Tensor grouped_dynamic_conv_constants(uint32_t kernel_size, uint32_t block_size, uint32_t group_size) {
    const auto key = fmt::format("grouped_dynamic_conv/constants/{}/{}/{}", kernel_size, block_size, group_size);
    return autograd::ctx().get_device_constant(key, [&] {
        const ConstantsLayout layout{kernel_size, group_size};
        xt::xarray<float> c = xt::zeros<float>({size_t{1}, size_t{1}, size_t{kTile * layout.count()}, size_t{kTile}});
        auto at = [&](uint32_t tile, uint32_t i, uint32_t j) -> float& { return c(0, 0, tile * kTile + i, j); };
        for (uint32_t o = 1; o < kernel_size; ++o) {
            for (uint32_t i = 0; i < kTile; ++i) {
                if (i % block_size >= o) {
                    at(layout.shift_down(o), i, i - o) = 1.0F;  // row i takes row i - o of its block
                }
                if (i % block_size + o < block_size) {
                    at(layout.shift_up(o), i, i + o) = 1.0F;  // the transpose: row i takes row i + o
                }
            }
        }
        for (uint32_t j = 0; j < group_size; ++j) {
            for (uint32_t ch = 0; ch < kTile; ++ch) {
                at(layout.expand(j), (kTile * j + ch) / group_size, ch) = 1.0F;  // channel 32 j + ch is in this group
            }
        }
        for (uint32_t o = 0; o < kernel_size; ++o) {
            for (uint32_t i = 0; i < kTile; ++i) {
                at(layout.select_row(o), i, o) = 1.0F;
                at(layout.sum_into_row(o), o, i) = 1.0F;
            }
        }
        return core::from_xtensor(c, &autograd::ctx().get_device());
    });
}

ttnn::Tensor grouped_dynamic_conv_fw(
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size) {
    return ttnn::prim::ttml_grouped_dynamic_conv(
        input, dynamic_kernel, base_kernel, constants, Mode::Forward, block_size, group_size);
}

ttnn::Tensor grouped_dynamic_conv_grad_input(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size) {
    return grad(Mode::GradInput, grad_output, input, dynamic_kernel, base_kernel, constants, block_size, group_size);
}

ttnn::Tensor grouped_dynamic_conv_grad_dynamic(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size) {
    return grad(Mode::GradDynamic, grad_output, input, dynamic_kernel, base_kernel, constants, block_size, group_size);
}

ttnn::Tensor grouped_dynamic_conv_grad_base(
    const ttnn::Tensor& grad_output,
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    uint32_t block_size,
    uint32_t group_size) {
    return grad(Mode::GradBase, grad_output, input, dynamic_kernel, base_kernel, constants, block_size, group_size);
}

}  // namespace ttml::metal
