# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import torch

import ttnn
from models.experimental.xtts.tt import xtts_gpt_block
from models.experimental.xtts_v2.tt import ttnn_xtts_gpt, ttnn_xtts_gpt_decode


def test_xtts_uses_accurate_tanh_gelu_in_fused_mlp(monkeypatch):
    tensor = torch.empty(32, 32)
    config = Mock()
    monkeypatch.setattr(xtts_gpt_block, "_mm_1d_config", config)
    monkeypatch.setattr(xtts_gpt_block, "matmul_compute_config", lambda device: None)
    monkeypatch.setattr(ttnn, "linear", Mock(return_value=tensor))
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)
    block = SimpleNamespace(
        device=None,
        mlp_c_fc_weight=tensor,
        mlp_c_fc_bias=None,
        mlp_c_proj_weight=tensor,
        mlp_c_proj_bias=None,
    )
    xtts_gpt_block.TtXttsGptBlock._mlp(block, tensor, decode=True)
    assert config.call_args_list[0].kwargs["fused_activation"] == (ttnn.UnaryOpType.GELU_TANH, False)


def test_xtts_v2_prefill_passes_tanh_gelu_to_linear(monkeypatch):
    linear = Mock()
    monkeypatch.setattr(ttnn, "linear", linear)
    core = SimpleNamespace(compute_kernel_config=None, _linear=Mock())
    ttnn_xtts_gpt.TTNNGPTCore._mlp(core, None, {"c_fc": {"weight": None, "bias": None}, "mlp_proj": {}})
    assert linear.call_args.kwargs["activation"] == "gelu_tanh"


def test_xtts_v2_decode_uses_accurate_tanh_gelu_in_fused_mlp(monkeypatch):
    def init_core(self, device, parameters, config, math_fidelity):
        self.mesh_mapper = None
        self.params = parameters
        self.config = config

    monkeypatch.setattr(ttnn_xtts_gpt.TTNNGPTCore, "__init__", init_core)
    monkeypatch.setattr(ttnn, "from_torch", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(ttnn, "UnaryWithParam", lambda op, fast: (op, fast))
    monkeypatch.setattr(ttnn_xtts_gpt_decode, "_decode_matmul_cfg", lambda device, k, n, activation: activation)
    weight = torch.empty(32, 32)
    block = {name: {"weight": weight} for name in ("c_attn", "attn_proj", "c_fc", "mlp_proj")}
    config = SimpleNamespace(n_head=1, head_dim=32, n_layer=1, n_embd=32)
    decoder = ttnn_xtts_gpt_decode.TTNNGPTTracedDecoder(None, {"blocks": [block]}, config)
    assert decoder._prg["c_fc"] == (ttnn.UnaryOpType.GELU_TANH, False)
