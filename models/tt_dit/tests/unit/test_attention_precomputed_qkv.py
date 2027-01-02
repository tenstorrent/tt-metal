# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

import ttnn

from ...blocks.attention_opt import Attention
from ...parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
from ...parallel.manager import CCLManager
from ...utils import tensor

HIDDEN, HEAD_DIM, HEADS, SP, TP, ROWS = 1024, 128, 8, 2, 2, 512


def _bytes(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).view(torch.int16) for d in ttnn.get_device_tensors(t)]


def _attention(
    mesh_device: ttnn.MeshDevice, ccl: CCLManager, parallel: DiTGParallelConfigNoCFG, state: dict
) -> Attention:
    attn = Attention(
        query_dim=HIDDEN,
        head_dim=HEAD_DIM,
        heads=HEADS,
        out_dim=HIDDEN,
        added_kv_proj_dim=0,
        pre_only=False,
        proj_bias=False,
        eps=1e-6,
        mesh_device=mesh_device,
        ccl_manager=ccl,
        parallel_config=parallel,
        padding_config=None,
        per_head_norm=True,
    )
    missing = attn.load_torch_state_dict(state, strict=False).missing_keys
    assert not missing, missing
    return attn


@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 65536}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [(TP, SP)], indirect=True)
def test_precomputed_qkv_flat_replaces_to_qkv(*, mesh_device: ttnn.MeshDevice) -> None:
    tp_axis, sp_axis = 0, 1
    ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    parallel = DiTGParallelConfigNoCFG(
        tensor_parallel=ParallelFactor(factor=TP, mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=SP, mesh_axis=sp_axis),
    )
    gen = torch.Generator().manual_seed(0)
    w = lambda *shape: (torch.randn(shape, generator=gen) * shape[-1] ** -0.5).to(torch.bfloat16)
    shared = {f"{name}.weight": 1 + 0.1 * torch.randn(HEAD_DIM, generator=gen) for name in ("norm_q", "norm_k")}
    shared["to_out.0.weight"] = w(HIDDEN, HIDDEN)
    attn, other = (
        _attention(
            mesh_device, ccl, parallel, shared | {f"{n}.weight": w(HIDDEN, HIDDEN) for n in ("to_q", "to_k", "to_v")}
        )
        for _ in range(2)
    )

    total = ROWS * SP
    x = tensor.from_torch(
        torch.randn(1, total, HIDDEN, generator=gen),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        mesh_axes=[None, sp_axis, None],
    )
    rope = tuple(
        tensor.from_torch(
            torch.randn(1, 1, total, HEAD_DIM, generator=gen),
            device=mesh_device,
            dtype=ttnn.float32,
            mesh_axes=[None, None, sp_axis, None],
        )
        for _ in range(2)
    )
    kwargs = dict(sequence_1=x, sequence_1_length=total, sequence_1_rope=rope)
    own = _bytes(attn.forward(**kwargs)[0])
    expected = _bytes(other.forward(**kwargs)[0])
    assert not all(torch.equal(a, b) for a, b in zip(own, expected, strict=True))
    qkv = other.to_qkv(
        x,
        compute_kernel_config=other.mm_compute_kernel_config,
        parallel_config=parallel,
        core_grid=other.get_core_grid(ROWS, mesh_device.compute_with_storage_grid_size()),
        use_heuristic_mmcfg=True,
    )
    precomputed = _bytes(attn.forward(**kwargs, precomputed_qkv_flat=qkv)[0])
    assert all(torch.equal(a, b) for a, b in zip(expected, precomputed, strict=True))
