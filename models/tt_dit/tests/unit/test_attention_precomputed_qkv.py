# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""attention_opt.Attention given ``precomputed_qkv_flat`` = its own to_qkv output: byte-identical to the forward that
runs to_qkv itself, with and without the out projection, and to_qkv does not run."""

from __future__ import annotations

import pytest
import torch

import ttnn

from ...blocks.attention_opt import Attention
from ...parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
from ...parallel.manager import CCLManager
from ...utils import tensor

HIDDEN, HEAD_DIM, HEADS, SP, TP = 1024, 128, 8, 2, 2
ROWS = (512, 1024)


def _bytes(t: ttnn.Tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(d).view(torch.int16) for d in ttnn.get_device_tensors(t)]


@pytest.mark.parametrize(
    "device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 65536}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [(TP, SP)], indirect=True)
@pytest.mark.parametrize("pre_only", [True, False], ids=["pre_only", "to_out"])
def test_precomputed_qkv_flat_matches_to_qkv(*, mesh_device: ttnn.MeshDevice, pre_only: bool) -> None:
    tp_axis, sp_axis = 0, 1
    ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    parallel = DiTGParallelConfigNoCFG(
        tensor_parallel=ParallelFactor(factor=TP, mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=SP, mesh_axis=sp_axis),
    )
    attn = Attention(
        query_dim=HIDDEN,
        head_dim=HEAD_DIM,
        heads=HEADS,
        out_dim=HIDDEN,
        added_kv_proj_dim=0,
        pre_only=pre_only,
        proj_bias=False,
        eps=1e-6,
        mesh_device=mesh_device,
        ccl_manager=ccl,
        parallel_config=parallel,
        padding_config=None,
        per_head_norm=True,
    )
    gen = torch.Generator().manual_seed(0)
    w = lambda *shape: (torch.randn(shape, generator=gen) * shape[-1] ** -0.5).to(torch.bfloat16)
    state = {f"{name}.weight": w(HIDDEN, HIDDEN) for name in ("to_q", "to_k", "to_v")}
    state |= {f"{name}.weight": 1 + 0.1 * torch.randn(HEAD_DIM, generator=gen) for name in ("norm_q", "norm_k")}
    if not pre_only:
        state["to_out.0.weight"] = w(HIDDEN, HIDDEN)
    missing = attn.load_torch_state_dict(state, strict=False).missing_keys
    assert not missing, missing

    for rows in ROWS:
        total = rows * SP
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
        reference = _bytes(attn.forward(**kwargs)[0])
        qkv = attn.to_qkv(
            x,
            compute_kernel_config=attn.mm_compute_kernel_config,
            parallel_config=parallel,
            core_grid=attn.get_core_grid(rows, mesh_device.compute_with_storage_grid_size()),
            use_heuristic_mmcfg=True,
            persistent_buffer_rows=attn.row_capacity,
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(attn, "to_qkv", lambda *args, **kwargs: pytest.fail("to_qkv ran with precomputed_qkv_flat"))
            precomputed = _bytes(attn.forward(**kwargs, precomputed_qkv_flat=qkv)[0])
        assert all(torch.equal(a, b) for a, b in zip(reference, precomputed, strict=True)), f"differs at {rows} rows"
