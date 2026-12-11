# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


import os
from pathlib import Path
import torch
import transformers
import ttnn
from ttnn.tracer import trace, visualize


def main():
    os.environ["TTNN_CONFIG_OVERRIDES"] = '{"enable_fast_runtime_mode": false}'

    transformers.logging.set_verbosity_error()

    with trace():
        # Create a random integer tensor of shape (1, 64) with values between 0-99
        tensor = torch.randint(0, 100, (1, 64), dtype=torch.int32)
        # Apply exponential function element-wise
        # This demonstrates how mathematical operations are captured
        tensor = torch.exp(tensor)

    # Visualize the computational graph of the traced operations
    # This will show the flow from random tensor creation to exp operation
    visualize(tensor)

    with trace():
        # Create a PyTorch tensor with shape (4, 64)
        tensor = torch.randint(0, 100, (4, 64), dtype=torch.int32)

        # Convert PyTorch tensor to TT-NN format
        # This operation moves data to the TT-NN representation
        tensor = ttnn.from_torch(tensor)

        # Reshape the tensor from (4, 64) to (2, 4, 32)
        # This demonstrates how reshape operations are handled in TT-NN
        tensor = ttnn.reshape(tensor, (2, 4, 32))

        # Convert back to PyTorch for visualization
        tensor = ttnn.to_torch(tensor)

    # Visualize the graph showing PyTorch → TT-NN → reshape → PyTorch conversion
    visualize(tensor)

    def download_google_bert_model_and_config(
        model_name: str,
    ) -> tuple[transformers.models.bert.modeling_bert.BertSelfOutput, transformers.BertConfig]:
        model_location = model_name  # By default, download from Hugging Face

        # If TTNN_TUTORIALS_MODELS_TRACER_PATH is set, use it as the cache directory to avoid requests to Hugging Face
        cache_dir = os.getenv("TTNN_TUTORIALS_MODELS_TRACER_PATH")
        if cache_dir is not None:
            model_location = Path(cache_dir) / Path("config_google_bert.json")

        # Load the BERT config (download it if the cache directory was not set)
        config = transformers.BertConfig.from_pretrained(model_location)
        model = transformers.models.bert.modeling_bert.BertSelfOutput(config).eval()

        return model, config

    model_name = "google/bert_uncased_L-4_H-256_A-4"
    model, config = download_google_bert_model_and_config(model_name)

    # Trace the BERT self-output layer operations
    with trace():
        # Create dummy inputs matching the expected dimensions
        # hidden_states: output from self-attention (batch=1, seq_len=64, hidden_size=256)
        hidden_states = torch.rand((1, 64, config.hidden_size))
        # input_tensor: residual connection input
        input_tensor = torch.rand((1, 64, config.hidden_size))

        # Run the layer forward pass
        output = model(hidden_states, input_tensor)

    # Visualize the BERT layer computation graph
    visualize(output)


if __name__ == "__main__":
    main()
