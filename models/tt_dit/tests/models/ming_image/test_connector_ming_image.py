# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image connector (proj_in, bidirectional Qwen2 layers, norm, proj_out) against transformers' Qwen2 on the CPU.

Each layer's own update (output minus input) is checked from the layer's input on device, since the residual would hide
a wrong one; then the whole output.

- random: a small connector with random weights and inputs. Its attention logits are small, so it does not cover the
  real model's logits of ~7000, where the attention precision matters most.
- checkpoint: the real weights with random query states. These are not the MLLM's own states, so it need not reach the
  same logits either; the pipeline's CLIP floors are the check on those.
"""

import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2Model

import ttnn

from ....encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict
from ....pipelines.ming_image.pipeline_ming_image import resolve_weights_dir
from ....utils import tensor
from ....utils.check import assert_quality
from .common import MESH_PARAMS


def _random_connector() -> tuple[MingConnectorConfig, Qwen2Model, dict[str, torch.Tensor]]:
    """(config, reference, state dict); the weights are scaled so that no layer's update is small next to its input."""
    config = MingConnectorConfig(
        llm_hidden_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        out_size=192,
    )
    reference = Qwen2Model(
        Qwen2Config(
            vocab_size=32,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_layers,
            num_attention_heads=config.num_heads,
            num_key_value_heads=config.num_kv_heads,
            rms_norm_eps=config.norm_eps,
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
        )
    )
    for p in reference.parameters():
        nn.init.normal_(p, std=p.shape[1] ** -0.5) if p.ndim == 2 else nn.init.uniform_(p, 0.5, 1.5)
    state = {k: v for k, v in reference.state_dict().items() if not k.startswith("embed_tokens.")}
    for name, size_in, size_out in (
        ("proj_in", config.llm_hidden_size, config.hidden_size),
        ("proj_out", config.hidden_size, config.out_size),
    ):
        state |= {f"{name}.{k}": v for k, v in nn.Linear(size_in, size_out).state_dict().items()}
    return config, reference, state


@MESH_PARAMS
@pytest.mark.parametrize("weights", ["random", "checkpoint"])
@torch.no_grad()
def test_connector(*, mesh_device: ttnn.MeshDevice, weights: str, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    if weights == "random":
        config, reference, state = _random_connector()
    else:
        folder = resolve_weights_dir()
        config, state = MingConnectorConfig.from_checkpoint(folder), load_connector_state_dict(folder)
        reference = Qwen2Model.from_pretrained(folder / "connector", dtype=torch.float32)
    query = torch.randn(1, 256, config.llm_hidden_size)
    rope = reference.rotary_emb(query, torch.arange(256)[None])

    def reference_layer(index: int, x: torch.Tensor) -> torch.Tensor:
        layer = reference.layers[index]
        layer.self_attn.is_causal = False  # with no mask: every token attends to every token
        return layer(x, attention_mask=None, position_embeddings=rope)

    x = nn.functional.linear(query, state["proj_in.weight"].float(), state["proj_in.bias"].float())
    for i in range(config.num_layers):
        x = reference_layer(i, x)
    expected = nn.functional.linear(reference.norm(x), state["proj_out.weight"].float(), state["proj_out.bias"].float())

    connector = MingConnector(config, mesh_device=mesh_device)
    connector.load_torch_state_dict(state)

    layer_io = []
    layer_class = type(connector.layers[0])
    layer_forward = layer_class.forward

    def recording_forward(self, x, *args, **kwargs):
        before = tensor.to_torch(x).float()
        out = layer_forward(self, x, *args, **kwargs)
        layer_io.append((before, tensor.to_torch(out).float()))
        return out

    monkeypatch.setattr(layer_class, "forward", recording_forward)
    actual = tensor.to_torch(connector.forward(tensor.from_torch(query, device=mesh_device))).float()

    assert len(layer_io) == config.num_layers
    for i, (before, after) in enumerate(layer_io):
        # No RMSE bar: the bf16 residual rounds away part of an update that is small next to it.
        assert_quality(reference_layer(i, before) - before, after - before, pcc=0.99)
    assert_quality(expected, actual, pcc=0.99, relative_rmse=0.05)
