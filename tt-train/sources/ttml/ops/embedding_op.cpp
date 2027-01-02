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

autograd::TensorPtr embedding_op(const autograd::TensorPtr& tensor, const autograd::TensorPtr& weight) {
    // ttnn::embedding also takes INT32 ids, but ttnn::embedding_bw doesn't, so reject them before the forward pass.
    const auto ids_dtype = tensor->get_value().dtype();
    TT_FATAL(
        ids_dtype == ttnn::DataType::UINT32 || ids_dtype == ttnn::DataType::BFLOAT16,
        "Embedding token ids must be UINT32 or BFLOAT16, got {}",
        ids_dtype);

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
    // ttnn labels the output with the ids' shard dims as they are, but the ids' last dim, the sequence, is the
    // output's dim -2.
    core::distributed::relabel_output_shard_dim(tensor->get_value(), -1, embeddings, -2);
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
