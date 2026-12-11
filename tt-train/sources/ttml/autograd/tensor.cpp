// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor.hpp"

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

namespace {

// TODO: implement stack based topological sort
void topological_sort(
    size_t node_id,
    const std::vector<std::vector<size_t>>& edges,
    std::unordered_set<size_t>& visited,
    std::vector<size_t>& sorted_nodes) {
    if (visited.contains(node_id)) {
        return;
    }
    visited.insert(node_id);
    for (const auto& next_node : edges[node_id]) {
        topological_sort(next_node, edges, visited, sorted_nodes);
    }
    sorted_nodes.push_back(node_id);
}

}  // namespace

namespace ttml::autograd {

Tensor::Tensor(const ttnn::Tensor& value, bool requires_grad) : m_value(value), m_requires_grad(requires_grad) {
}

void Tensor::add_grad(const ttnn::Tensor& incoming) {
    // Skip gradient addition if not required. Part of branch pruning autograd optimization.
    if (!m_requires_grad) {
        return;
    }
    // fp32 gradient accumulation (AutoContext): a leaf tensor (a parameter: no node of its own in the graph) stored in
    // fp32 keeps, and sums, its gradient in fp32. Intermediates keep the dtype their backward produced.
    const bool to_fp32 = ctx().fp32_gradient_accumulation() && !m_node_id.has_value() &&
                         incoming.dtype() != ttnn::DataType::FLOAT32 &&
                         m_value.get_tensor(PreferredPrecision::NATIVE).dtype() == ttnn::DataType::FLOAT32;
    const ttnn::Tensor grad = to_fp32 ? ttnn::typecast(incoming, ttnn::DataType::FLOAT32) : incoming;

    if (!is_grad_initialized()) {
        auto value_shape = m_value.get_tensor(PreferredPrecision::NATIVE).logical_shape();
        if (grad.logical_shape() != value_shape) {
            throw std::logic_error(fmt::format(
                "Shapes of gradients are not equal. Expected: {}, got: {}", value_shape, grad.logical_shape()));
        }

        m_grad = grad;
        return;
    }

    const auto& grad_shape = grad.logical_shape();
    const auto& m_grad_shape = m_grad.logical_shape();
    if (grad_shape != m_grad_shape) {
        throw std::logic_error(
            fmt::format("Shapes of gradients are not equal. Expected: {}, got: {}", m_grad_shape, grad_shape));
    }

    // It is important to not use inline addition here
    // m_grad might share memory with other tensors
    constexpr ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> none{};
    const bool sum_in_fp32 = m_grad.dtype() == ttnn::DataType::FLOAT32 ||
                             (m_is_parameter && autograd::ctx().get_gradient_reduce_dtype() == ttnn::DataType::FLOAT32);
    if (sum_in_fp32) {
        // Both operands in fp32 (see core::as_fp32); casting m_grad first frees a bf16 one before the add.
        m_grad = core::as_fp32(m_grad);
        m_grad = ttnn::add(m_grad, core::as_fp32(grad), std::nullopt, std::nullopt, std::nullopt, none, none, none);
        return;
    }
    m_grad = ttnn::add(m_grad, grad, std::nullopt, std::nullopt, std::nullopt, none, none, none);
}

void Tensor::mark_as_parameter() {
    m_is_parameter = true;
}

bool Tensor::is_parameter() const {
    return m_is_parameter;
}

void Tensor::backward(bool retain_graph) {
    if (!m_node_id.has_value()) {
        throw std::runtime_error("[Tensor::backward] This tensor has no associated gradient function.");
    }
    std::vector<size_t> sorted_nodes;
    std::unordered_set<std::size_t> visited_nodes;
    auto& graph = m_node_id->get_graph();
    topological_sort(m_node_id->get_id(), graph.get_edges(), visited_nodes, sorted_nodes);

    auto& graph_nodes = graph.get_graph_nodes();
    std::ranges::reverse(sorted_nodes);
    try_init_grad(/* init_ones */ true);
    for (const auto& node_id : sorted_nodes) {
        graph_nodes[node_id].grad_function();
        if (!retain_graph) {
            graph_nodes[node_id].grad_function = [] {
                throw std::runtime_error(
                    "[Tensor::backward] This backward function should not be called! Memory from the node is released! "
                    "Please consider tweaking the retain_graph parameter if you need to call backward twice on the "
                    "same graph nodes.");
            };
        }
    }
}

bool Tensor::is_grad_initialized() const {
    return core::is_tensor_initialized(get_grad());
}

void Tensor::try_init_grad(bool init_ones) {
    if (is_grad_initialized()) {
        return;
    }

    const auto& value = get_value();
    this->set_grad(init_ones ? ttml::core::ones_like(value) : ttml::core::zeros_like(value));
}
void Tensor::set_node(const std::optional<NodeId>& node) {
    if (m_node_id.has_value()) {
        throw std::runtime_error("Graph node is already set for this tensor!");
    }
    m_node_id = node;
}

void print_tensor_stats(const autograd::TensorPtr& tensor, const std::string& name) {
    core::print_tensor_stats(tensor->get_value(), name);
}

void Tensor::set_value(const ttnn::Tensor& value) {
    m_value.set_tensor(value);
}

void Tensor::assign(const ttnn::Tensor& value) {
    m_value.assign(value);
}

void Tensor::set_grad(const ttnn::Tensor& grad) {
    if (core::is_tensor_initialized(grad)) {
        auto grad_shape = grad.logical_shape();
        auto value_shape = m_value.get_tensor(PreferredPrecision::NATIVE).logical_shape();
        if (grad_shape != value_shape) {
            throw std::logic_error(fmt::format(
                "Shapes of gradients are not equal. Expected: {}, got: {}",
                m_value.get_tensor(PreferredPrecision::NATIVE).logical_shape(),
                grad.logical_shape()));
        }
    }
    m_grad = grad;
}

void Tensor::clean_node() {
    m_node_id = std::nullopt;
}

void Tensor::set_requires_grad(bool requires_grad) {
    m_requires_grad = requires_grad;
    if (!requires_grad) {
        // Drop any gradient accumulated before freezing. add_grad() is a no-op while
        // m_requires_grad is false, so without this the old gradient (and, via zero_grad's
        // get_requires_grad() filter, the optimizer state built from it) would keep being
        // reapplied by step() every subsequent call, since step() only checks
        // is_grad_initialized() rather than get_requires_grad().
        m_grad = ttnn::Tensor();
    }
}

const ttnn::Tensor& Tensor::get_value(PreferredPrecision preferred_precision) const {
    return m_value.get_tensor(preferred_precision);
}

MutableTensorView Tensor::get_value_for_update(PreferredPrecision precision) {
    return m_value.get_value_for_update(precision);
}

const ttnn::Tensor& Tensor::get_grad() const {
    return m_grad;
}

ttnn::Tensor& Tensor::get_grad() {
    return m_grad;
}

bool Tensor::get_requires_grad() const {
    return m_requires_grad;
}

const std::optional<NodeId>& Tensor::get_node() const {
    return m_node_id;
}

const ttnn::Shape& Tensor::get_shape() const {
    // The shape is the same in every precision; NATIVE never casts.
    return get_value(PreferredPrecision::NATIVE).logical_shape();
}

uint32_t Tensor::get_rank() const {
    return get_shape().rank();
}

}  // namespace ttml::autograd
