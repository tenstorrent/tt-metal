// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "embedding_op.hpp"

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "core/distributed/distributed.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/embedding/embedding.hpp"
#include "ttnn/operations/embedding_backward/embedding_backward.hpp"

namespace ttml::ops {

namespace {

// ttnn labels the output with the ids' shard dims as they are, but the ids' last dim, the sequence, is the output's
// dim -2.
void fix_ttnn_embedding_output_topology(const ttnn::Tensor& ids, ttnn::Tensor& output) {
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    if (ids.device() == nullptr || ids.device()->shape().mesh_size() == 1U) {
        return;
    }
    const auto ids_placements = core::distributed::placements_per_axis(ids);
    const int ids_rank = static_cast<int>(ids.logical_shape().rank());
    auto placements = core::distributed::placements_per_axis(output);
    bool relabel = false;
    for (size_t axis = 0; axis < ids_placements.size(); ++axis) {
        if (core::distributed::shard_dim(ids_placements[axis], ids_rank) == ids_rank - 1) {
            placements[axis] = Shard{static_cast<int>(output.logical_shape().rank()) - 2};
            relabel = true;
        }
    }
    if (relabel) {
        core::distributed::set_placements_per_axis(output, placements);
    }
}

}  // namespace

autograd::TensorPtr embedding_op(const autograd::TensorPtr& tensor, const autograd::TensorPtr& weight) {
    // prepare for embedding
    auto weight_tensor = weight->get_value();
    weight_tensor = ttnn::untilize(weight_tensor);

    auto embeddings =
        ttnn::embedding(tensor->get_value(), weight_tensor, /* pad_token */ std::nullopt, ttnn::Layout::TILE);
    auto embeddings_shape = embeddings.logical_shape();
    auto batch_size = embeddings_shape[0];
    auto sentence_size = embeddings_shape[1];
    auto embedding_dim = embeddings_shape[2];
    embeddings = ttnn::reshape(embeddings, ttnn::Shape({batch_size, 1, sentence_size, embedding_dim}));
    fix_ttnn_embedding_output_topology(tensor->get_value(), embeddings);
    auto out = autograd::create_tensor(embeddings);

    autograd::GradFunction grad = [tensor, weight, out]() {
        auto out_grad = out->get_grad();
        auto tensor_shape = tensor->get_value().logical_shape();
        out_grad = ttnn::reshape(
            out_grad, ttnn::Shape({1, 1, tensor_shape[0] * tensor_shape[-1], out_grad.logical_shape()[-1]}));
        auto weight_grad = ttnn::embedding_bw(tensor->get_value(), weight->get_value(), out_grad);
        weight->add_grad(weight_grad);
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor));
    return out;
}

}  // namespace ttml::ops
