# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only check that the fused decode expert loader (experts/weights.py load_decode_expert_weights) takes the layer
index of the per-layer split settings (GPT_OSS_DECODE_SPLIT_RANKS as in the release settings) from its caller: without
a weight cache (tensor_cache_path None), and with a cache root that holds another "layers.<n>". The split streams'
loader and the device are faked."""

import types

import pytest

from models.demos.gpt_oss.tt.experts import weights
from models.demos.gpt_oss.tt.fused_decode import config as fd_config


@pytest.mark.parametrize(
    "tensor_cache_path",
    [None, "/cache/layers.0-run/gpt-oss-20b/layers.1/mlp/experts"],
    ids=["no-cache", "root-holds-layers"],
)
def test_split_layer_from_caller(monkeypatch, tensor_cache_path):
    monkeypatch.setattr(fd_config, "DECODE_EXPERTS_SPLIT_SPEC", "1")
    monkeypatch.setattr(fd_config, "DECODE_EXPERTS_SPLIT", True)
    monkeypatch.setattr(fd_config, "DECODE_SPLIT_RANKS", [0, 1])  # per layer: needs the layer index
    seen = {}

    def fake_split(*args):
        seen["layer"] = args[-1]
        return {"gate_up": "gate_up_stream", "down": "down_stream"}

    monkeypatch.setattr(weights, "_load_split_decode_expert_weights", fake_split)
    mesh_device = types.SimpleNamespace(dram_grid_size=lambda: types.SimpleNamespace(x=8))
    mesh_config = types.SimpleNamespace(decode=types.SimpleNamespace(tp=4))
    config = types.SimpleNamespace(num_experts=32, hidden_size=2880, intermediate_size=2880)
    w = weights.load_decode_expert_weights(
        mesh_device, config, None, mesh_config, tensor_cache_path=tensor_cache_path, layer_idx=1
    )
    assert int(seen["layer"]) == 1
    assert w.down_dtype == w.gate_up_dtype == "split_r1"
