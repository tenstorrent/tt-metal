# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.sentence_bert.ttnn.ttnn_sentencebert_embeddings import TtnnSentenceBertEmbeddings
from models.demos.sentence_bert.ttnn.ttnn_sentencebert_encoder import TtnnSentenceBertEncoder
from models.demos.sentence_bert.ttnn.ttnn_sentencebert_pooler import TtnnSentenceBertPooler

if is_blackhole():
    from models.demos.blackhole.sentence_bert.ttnn.common import ttnn_mean_pooling
else:
    from models.demos.wormhole.sentence_bert.ttnn.common import ttnn_mean_pooling


class TtnnSentenceBertModel:
    def __init__(self, parameters, config):
        self.embeddings = TtnnSentenceBertEmbeddings(parameters.embeddings, config)
        self.encoder = TtnnSentenceBertEncoder(parameters.encoder, config)
        self.pooler = TtnnSentenceBertPooler(parameters.pooler)

    def __call__(
        self,
        input_ids: ttnn.Tensor,
        extended_attention_mask: ttnn.Tensor,
        attention_mask: ttnn.Tensor,
        token_type_ids: ttnn.Tensor,
        position_ids: ttnn.Tensor,
        apply_post_process=True,
        device=None,
        *,
        preserve_inputs=False,
    ):
        embedding_output = self.embeddings(
            input_ids, token_type_ids, position_ids, device=device, preserve_inputs=preserve_inputs
        )
        sequence_output = self.encoder(
            embedding_output, extended_attention_mask, device=device, preserve_inputs=preserve_inputs
        )
        ttnn.deallocate(embedding_output)
        if apply_post_process:
            sequence_output = ttnn_mean_pooling(sequence_output, attention_mask, preserve_inputs=preserve_inputs)
        return (sequence_output,)
