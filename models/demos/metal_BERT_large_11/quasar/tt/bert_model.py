# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


import torch
from tt_lib.utils import pad_weight

import ttnn
from models.demos.metal_BERT_large_11.quasar.tt.bert_encoder import TtBertEncoder
from models.demos.metal_BERT_large_11.quasar.tt.embeddings import TtEmbeddings
from models.demos.metal_BERT_large_11.quasar.tt.tensor_utils import load_or_compute_and_cache
from models.demos.metal_BERT_large_11.quasar.tt.tt_host_fallback import qttnn


class TtBertBatchDram:
    def __init__(self, config, hugging_face_reference_model, device, model_config, tt_cache_path):
        self.device = device
        self.model_config = model_config

        # NOTE: Once we make embeddings run on device, pass in state dict
        # instead of model itself
        state_dict = hugging_face_reference_model.state_dict()

        self.hidden_states_list = []
        self.tt_attention_mask_list = []

        self.embeddings = TtEmbeddings(
            hugging_face_reference_model,
            device,
            model_config=model_config,
            tt_cache_path=tt_cache_path,
        )

        self.encoders = [
            TtBertEncoder(config, encoder_idx, state_dict, device, model_config, tt_cache_path)
            for encoder_idx in range(config.num_hidden_layers)
        ]

        num_classes, hidden_size = state_dict["qa_outputs.weight"].shape

        qa_weight_path = None
        qa_bias_path = None
        if tt_cache_path is not None:
            qa_weight_path = str(
                f"{tt_cache_path}/qa_outputs.weight_{self.model_config['QA_LINEAR_WEIGHTS_DTYPE'].name}.tensorbin"
            )
            qa_bias_path = str(
                f"{tt_cache_path}/qa_outputs.bias_{self.model_config['QA_LINEAR_BIAS_DTYPE'].name}.tensorbin"
            )

        def compute_qa_weight():
            weight_torch = pad_weight(torch.transpose(state_dict["qa_outputs.weight"], -2, -1))
            return ttnn.from_torch(
                weight_torch,
                dtype=model_config["QA_LINEAR_WEIGHTS_DTYPE"],
                layout=ttnn.TILE_LAYOUT,
            )

        def compute_qa_bias():
            bias_torch = pad_weight(state_dict["qa_outputs.bias"])
            return ttnn.from_torch(
                bias_torch,
                dtype=model_config["QA_LINEAR_BIAS_DTYPE"],
                layout=ttnn.TILE_LAYOUT,
            )

        weight = load_or_compute_and_cache(
            qa_weight_path,
            compute_qa_weight,
            device=device,
            mem_config=self.model_config["QA_LINEAR_WEIGHTS_MEMCFG"],
        )
        bias = load_or_compute_and_cache(
            qa_bias_path,
            compute_qa_bias,
            device=device,
            mem_config=self.model_config["QA_LINEAR_BIAS_MEMCFG"],
        )

        # QA linear
        # TODO: Replace with custom op with fused bias?
        def qa_linear_(activation):
            output = qttnn.matmul(activation, weight, memory_config=model_config["QA_LINEAR_OUTPUT_MEMCFG"])
            output_plus_bias = qttnn.bcast(
                output,
                bias,
                ttnn.BcastOpMath.ADD,
                ttnn.BcastOpDim.H,
                memory_config=model_config["QA_LINEAR_OUTPUT_MEMCFG"],
            )
            return output_plus_bias

        self.qa_linear = qa_linear_

    def model_embedding(self, input_ids, token_type_ids):
        tt_embeddings = self.embeddings(input_ids, token_type_ids)
        if "OP1_FUSED_QKV_MM_INPUT_SHARDED_MEMCFG" in self.model_config:
            tt_embeddings = qttnn.interleaved_to_sharded(
                tt_embeddings,
                self.model_config["GRID_SIZE"],
                self.model_config["SHARD_SIZE"],
                self.model_config["OP1_FUSED_QKV_MM_INPUT_SHARDED_MEMCFG"].memory_layout,
                self.model_config["SHARD_ORIENTATION"],
                self.model_config["OP1_FUSED_QKV_MM_INPUT_DTYPE"],
            )
        return tt_embeddings

    def model_attention_mask(self, input_ids, attention_mask=None, token_type_ids=None):
        """The tokenizer's attention mask (1 = attend, 0 = padding) laid out for the softmax; __call__ turns it
        into the additive mask on device."""
        if attention_mask is None:
            return None
        batch_size, seq_length = input_ids.shape
        mask = attention_mask.reshape(batch_size, 1, 1, seq_length).to(torch.float32)
        if self.model_config["OP5_POST_SOFTMAX_BMM_OUTPUT_MEMCFG"].is_sharded():
            mask = mask.reshape(batch_size, 1, -1, 32)
            return ttnn.Tensor(mask, self.model_config["OP4_SOFTMAX_ATTENTION_MASK_DTYPE"])
        # The tile's padding rows are 1 so that they come out unmasked, as zeros.
        mask = torch.nn.functional.pad(mask, (0, 0, 0, 31), value=1.0)
        return ttnn.Tensor(mask, self.model_config["OP4_SOFTMAX_ATTENTION_MASK_DTYPE"]).to(ttnn.TILE_LAYOUT)

    def additive_attention_mask(self, attention_mask):
        """0 where a token is attended and a large negative where it is padding, as the softmax adds it. The
        Hugging Face model uses the dtype's minimum; it is limited to -100000 so that exp stays finite."""
        memory_config = attention_mask.memory_config()
        masked = qttnn.subtract(attention_mask, 1.0, memory_config=memory_config)
        additive = qttnn.multiply(masked, 100000.0, memory_config=memory_config)
        masked.deallocate()
        return additive

    def __call__(self, tt_embeddings, tt_attention_mask=None):
        # profiler.start("_run_encoders")
        hidden_states = tt_embeddings
        attention_mask = None if tt_attention_mask is None else self.additive_attention_mask(tt_attention_mask)

        for encoder in self.encoders:
            # profiler.start("__one_encoder")
            hidden_states = encoder(hidden_states, attention_mask)
            if self.model_config["MOVE_ENCODER_OUTPUT_BOOL"]:
                hidden_states = qttnn.move(hidden_states)
            # profiler.end("__one_encoder")
        if hidden_states.memory_config().is_sharded():
            hidden_states = qttnn.sharded_to_interleaved(
                hidden_states,
                self.model_config["QA_LINEAR_OUTPUT_MEMCFG"],
                self.model_config["QA_LINEAR_WEIGHTS_DTYPE"],
            )
        # profiler.end("_run_encoders")

        # profiler.start("_qa_linear")
        res = self.qa_linear(hidden_states)
        # profiler.end("_qa_linear")
        if attention_mask is not None:
            attention_mask.deallocate()

        # Untilized on device so that the host only reads the logits back.
        logits = qttnn.to_layout(
            res,
            ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=self.model_config["QA_LINEAR_OUTPUT_MEMCFG"],
        )
        res.deallocate()
        return logits
