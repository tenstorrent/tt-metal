// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_op.hpp"

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "ttnn_fixed/matmuls.hpp"

namespace ttml::ops {
autograd::TensorPtr matmul_op(
    const autograd::TensorPtr& a, const autograd::TensorPtr& b, bool transpose_a, bool transpose_b) {
    auto out = autograd::create_tensor();
    auto res = ttnn_fixed::matmul(a->get_value(), b->get_value(), transpose_a, transpose_b);
    out->set_value(res);

    autograd::GradFunction grad = [a, b, out, transpose_a, transpose_b]() {
        const bool a_needs_grad = a->get_requires_grad();
        const bool b_needs_grad = b->get_requires_grad();
        if (!a_needs_grad && !b_needs_grad) {
            return;
        }
        auto [a_grad, b_grad] = ttnn_fixed::matmul_backward(
            a->get_value(), b->get_value(), out->get_grad(), transpose_a, transpose_b, a_needs_grad, b_needs_grad);
        if (a_needs_grad) {
            a->add_grad(a_grad);
        }
        if (b_needs_grad) {
            b->add_grad(b_grad);
        }
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, a, b));
    return out;
}

}  // namespace ttml::ops
