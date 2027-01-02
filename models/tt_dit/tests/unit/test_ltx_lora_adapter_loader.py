# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.tt_dit.experimental.lora.ltx_adapter_loader import load_ltx_adapter_into
from models.tt_dit.layers.lora import LoRAMixin


class _HostLinear(LoRAMixin):
    def __init__(self, in_features, out_features):
        self.in_features = in_features
        self.out_features = out_features
        self._init_lora_state()


@pytest.mark.parametrize("is_self", [True, False], ids=["self-qkv", "cross-q"])
@pytest.mark.parametrize("fuse_gate", [True, False], ids=["fused-gate", "separate-gate"])
def test_load_ltx_attention_adapter_layout(tmp_path, is_self, fuse_gate):
    tp_factor, num_heads, head_dim = 2, 4, 4
    dim = num_heads * head_dim
    gate_width = 32
    sources = ("q", "k", "v") if is_self else ("q",)
    container = "attn1" if is_self else "attn2"
    projection = "to_qkv" if is_self else "to_q"
    linear = _HostLinear(dim, len(sources) * dim + (tp_factor * gate_width if fuse_gate else 0))
    attn = SimpleNamespace(
        is_self=is_self,
        fuse_gate=fuse_gate,
        dim=dim,
        num_heads=num_heads,
        head_dim=head_dim,
        n_local_heads=num_heads // tp_factor,
        gate_padded_per_device=gate_width,
        parallel_config=SimpleNamespace(tensor_parallel=SimpleNamespace(factor=tp_factor)),
        **{projection: linear},
    )
    block = SimpleNamespace(**{container: attn})
    transformer = SimpleNamespace(transformer_blocks=[block], named_children=lambda: ())

    tensors = {}
    expected_chunks = []
    for i, source in enumerate(sources):
        prefix = f"transformer_blocks.0.{container}.to_{source}"
        A = torch.zeros(1, dim)
        A[0, i] = 1
        B = torch.arange(1, dim + 1, dtype=torch.float32).reshape(dim, 1) + i * dim
        tensors[f"{prefix}.lora_A.weight"] = A
        tensors[f"{prefix}.lora_B.weight"] = B
        delta = (B @ A).reshape(num_heads, head_dim, dim)
        if source in ("q", "k"):
            delta = delta[:, [0, 2, 1, 3]]
        expected_chunks.append(delta.reshape(tp_factor, -1, dim))
    if fuse_gate:
        expected_chunks.append(torch.zeros(tp_factor, gate_width, dim))

    path = tmp_path / "adapter.safetensors"
    save_file(tensors, str(path))
    handle = load_ltx_adapter_into(transformer, str(path))

    assert handle.target_indices == {f"transformer_blocks.0.{container}.{projection}": 0}
    adapter = linear.lora_bank[0]
    expected_delta = torch.cat(expected_chunks, dim=1).reshape(linear.out_features, dim)
    torch.testing.assert_close(adapter.B @ adapter.A, expected_delta)
