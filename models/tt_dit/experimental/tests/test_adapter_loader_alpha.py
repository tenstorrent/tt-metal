# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from models.tt_dit.experimental.lora.adapter_loader import load_adapter_into


@pytest.mark.parametrize(
    "pair_naming, alpha_naming, expected_scales",
    [
        pytest.param("diffusers", "diffusers", (1.0, 1.5, 2.0), id="diffusers"),
        pytest.param("lightx2v", "lightx2v", (1.0, 1.5, 2.0), id="lightx2v"),
        pytest.param("diffusers", "lightx2v", (1.0, 1.5, 2.0), id="lightx2v-alpha"),
        pytest.param("diffusers", None, (0.5, 0.5, 0.5), id="no-alpha"),
    ],
)
def test_adapter_loader_applies_alpha(tmp_path, pair_naming, alpha_naming, expected_scales):
    dim, rank = 4, 2
    state = {}
    for diffusers, lightx2v, alpha in (
        ("attn1.to_out.0", "self_attn.o", 4.0),
        ("attn1.to_q", "self_attn.q", 6.0),
        ("attn1.to_k", "self_attn.k", 6.0),
        ("attn1.to_v", "self_attn.v", 6.0),
        ("attn2.to_k", "cross_attn.k", 8.0),
        ("attn2.to_v", "cross_attn.v", 8.0),
    ):
        names = {"diffusers": diffusers, "lightx2v": lightx2v}
        base = f"transformer.blocks.0.{names[pair_naming]}"
        state[f"{base}.lora_A.weight"] = torch.ones(rank, dim)
        state[f"{base}.lora_B.weight"] = torch.ones(dim, rank)
        if alpha_naming is not None:
            state[f"transformer.blocks.0.{names[alpha_naming]}.alpha"] = torch.tensor(alpha)
            if pair_naming == "diffusers" and alpha_naming == "lightx2v":
                # The lightx2v value wins when both spellings are present.
                state[f"transformer.blocks.0.{diffusers}.alpha"] = torch.tensor(alpha + rank)

    adapter_path = tmp_path / "adapter.safetensors"
    save_file(state, str(adapter_path))

    register_out, register_qkv, register_kv = (Mock(return_value=0) for _ in range(3))
    attention_config = {
        "dim": dim,
        "n_local_heads": 1,
        "head_dim": dim,
        "parallel_config": SimpleNamespace(tensor_parallel=SimpleNamespace(factor=1)),
    }
    block = SimpleNamespace(
        attn1=SimpleNamespace(
            is_self=True,
            to_out=SimpleNamespace(register_lora=register_out),
            to_qkv=SimpleNamespace(register_lora=register_qkv),
            **attention_config,
        ),
        attn2=SimpleNamespace(
            is_self=False,
            to_kv=SimpleNamespace(register_lora=register_kv),
            **attention_config,
        ),
    )

    load_adapter_into(SimpleNamespace(blocks=[block]), str(adapter_path), scale=0.5)

    scales = tuple(register.call_args.kwargs["scale"] for register in (register_out, register_qkv, register_kv))
    assert scales == expected_scales
