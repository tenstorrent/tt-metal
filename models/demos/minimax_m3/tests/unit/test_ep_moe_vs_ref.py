# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3 MoE MLP (TtMoEBlockFfn: router + shared expert + 128-expert EP routed) vs torch reference
at real M3 dims on the (8, 4) Galaxy mesh.

Each mesh row holds an independent [1, 1, S, H] token batch, TP-sharded across the 4 columns to
[1, 1, S, H/TP] per device — matching the post-norm tensor DecoderLayer feeds to MLP.
"""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.demos.minimax_m3.config import MeshConfig
from models.demos.minimax_m3.tt.ccl import CCLManager
from models.demos.minimax_m3.tt.mlp import MLP
from models.demos.minimax_m3.utils.general_utils import get_default_num_links
from models.demos.minimax_m3.utils.model_variant import load_config

from ..test_factory import compose_tp_hidden, parametrize_mesh_with_fabric

_CFG = load_config()
HIDDEN, E, TOPK = _CFG["hidden_size"], _CFG["num_local_experts"], _CFG["num_experts_per_tok"]
INTER, SHARED_INTER = _CFG["intermediate_size"], _CFG["shared_intermediate_size"]
SCALE, ALPHA, LIMIT = _CFG["routed_scaling_factor"], _CFG["swiglu_alpha"], _CFG["swiglu_limit"]


def _rand(*s):
    return torch.randn(*s) * 0.02


def _ffn(x, w1, w3, w2):
    g = (x @ w1.t()).clamp(max=LIMIT)
    u = (x @ w3.t()).clamp(min=-LIMIT, max=LIMIT)
    return ((u + 1.0) * (g * torch.sigmoid(ALPHA * g))) @ w2.t()


def _moe(x, w):
    scores = torch.sigmoid(x @ w["gate"].t())
    _, idx = torch.topk(scores + w["bias"], TOPK, dim=-1)
    tw = torch.gather(scores, 1, idx)
    tw = (tw / tw.sum(-1, keepdim=True)) * SCALE
    routed = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(TOPK):
            routed[t] += tw[t, j] * _ffn(x[t : t + 1], *w["experts"][idx[t, j].item()]).squeeze(0)
    return routed + _ffn(x, *w["shared"])


_HOST_CACHE = {}


def _host_weights(rows, seq_len):
    key = (rows, seq_len)
    if key in _HOST_CACHE:
        return _HOST_CACHE[key]
    torch.manual_seed(0)
    w = {
        "gate": torch.randn(E, HIDDEN) * 0.05,
        "bias": torch.randn(E) * 0.1,
        "experts": [(_rand(INTER, HIDDEN), _rand(INTER, HIDDEN), _rand(HIDDEN, INTER)) for _ in range(E)],
        "shared": (_rand(SHARED_INTER, HIDDEN), _rand(SHARED_INTER, HIDDEN), _rand(HIDDEN, SHARED_INTER)),
    }
    x = torch.randn(rows, seq_len, HIDDEN, dtype=torch.bfloat16)
    ref = [_moe(x[r].float(), w) for r in range(rows)]
    state = {
        "gate.weight": w["gate"],
        "e_score_correction_bias": w["bias"],
        "shared_experts.gate_proj.weight": w["shared"][0],
        "shared_experts.up_proj.weight": w["shared"][1],
        "shared_experts.down_proj.weight": w["shared"][2],
    }
    for e, (w1, w3, w2) in enumerate(w["experts"]):
        state[f"experts.{e}.w1.weight"] = w1
        state[f"experts.{e}.w3.weight"] = w3
        state[f"experts.{e}.w2.weight"] = w2
    _HOST_CACHE.clear()
    _HOST_CACHE[key] = (state, x, ref)
    return state, x, ref


def _build(mesh_device, seq_len, expert_weight_dtype=ttnn.bfloat4_b):
    rows, cols = mesh_device.shape
    assert (rows, cols) == (8, 4), "this test targets the (8,4) galaxy layout (EP=32, SP=8 rows)"
    state, x, ref = _host_weights(rows, seq_len)
    hf_config = SimpleNamespace(**_CFG)
    mesh_config = MeshConfig((rows, cols), tp=cols)
    ccl = CCLManager(mesh_device, num_links=get_default_num_links(mesh_device), topology=ttnn.Topology.Linear)
    mlp = MLP(
        mesh_device=mesh_device,
        hf_config=hf_config,
        state_dict=state,
        ccl_manager=ccl,
        layer_idx=3,
        mesh_config=mesh_config,
        expert_weight_dtype=expert_weight_dtype,
        use_ep_moe=True,
        ep_seq_len_per_chip=seq_len,
    )
    return mlp, x, ref


def _run(mlp, mesh_device, x):
    rows, cols = mesh_device.shape
    seq_len = x.shape[1]
    tt_x = ttnn.from_torch(
        x.reshape(rows, 1, seq_len, HIDDEN),
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 3), mesh_shape=mesh_device.shape),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
    )
    out = mlp(tt_x)
    ttnn.synchronize_device(mesh_device)
    dts = ttnn.get_device_tensors(out)
    return [compose_tp_hidden(dts, r, cols).reshape(-1, HIDDEN)[:seq_len] for r in range(rows)]


@parametrize_mesh_with_fabric(mesh_shapes=[(8, 4)], moe_fabric=True)
@pytest.mark.parametrize("seq_len", [128], ids=["s128"])
@pytest.mark.parametrize("expert_weight_dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b], ids=["bf4", "bf8"])
def test_ep_moe_vs_ref(mesh_device, device_params, seq_len, expert_weight_dtype, reset_seeds):
    """tt/mlp.py MLP (MoEBlock: router + shared + 128-expert EP routed) on (8,4) vs torch ref + repeat check."""
    mlp, x, ref = _build(mesh_device, seq_len, expert_weight_dtype=expert_weight_dtype)
    first = _run(mlp, mesh_device, x)
    again = _run(mlp, mesh_device, x)
    for r, row in enumerate(first):
        passing, pcc = comp_pcc(ref[r], row, 0.95)
        same = torch.equal(row, again[r])
        logger.info(f"prompt{r}: pcc={pcc} repeat_equal={same}")
        assert passing, f"prompt {r} EP MoE PCC fail: {pcc}"
        assert same, f"prompt {r} EP MoE repeat differs"
    logger.info(f"MoEBlock MLP (128 experts, shared): all {len(ref)} prompts pass")
