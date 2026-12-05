# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The PLE group norm scales each residual branch by its own norm weight (composed chain and fused ``ple`` body).

``ttnn.rms_norm_post_all_gather`` broadcasts row 0 of its ``weight`` over every row, so a ``[1,1,4,local]`` per-branch
weight cannot be passed to it: the PLE takes the unit norm and multiplies by the weight. Random residuals and
weights with distinct rows, against a torch per-branch RMS norm over the full hidden width.
"""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLE

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-die mesh")

TP_AXIS = 1
BRANCHES = 4
HIDDEN = fused_ple.HIDDEN
EPS = 1.0e-6
BF16, FP32 = ttnn.bfloat16, ttnn.float32


def _per_branch_reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (xf * rms * weight.float()).to(torch.bfloat16)


def _composed_and_fused(mesh_device, x_dev, weight_dev):
    """The module's composed group norm (``Qwen38TTNNPLE._distributed_group_norm`` on a stand-in owner: the compute
    config and no-op placement checks) and the fused ``ple`` body on the same gathered statistics."""

    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    owner = SimpleNamespace(
        compute_config=compute,
        mesh_contract=SimpleNamespace(validate_tensor=lambda *args, **kwargs: None),
        _validate_residual=lambda tensor, label: None,
    )
    composed = Qwen38TTNNPLE._distributed_group_norm(owner, x_dev, weight_dev)
    stats = ttnn.rms_norm_pre_all_gather(
        x_dev, dtype=BF16, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=compute
    )
    stats = ttnn.reshape(stats, (1, 1, BRANCHES, 32))
    gathered = ttnn.all_gather(stats, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    fused = fused_ple.normalize(x_dev, gathered, weight_dev)
    return composed, fused


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_ple_group_norm_uses_each_branch_weight(mesh_device):
    torch.manual_seed(0)
    x = torch.randn(1, 1, BRANCHES, HIDDEN).to(torch.bfloat16)
    # distinct per-branch weights (the checkpoint's norm_key / norm_query / norm_conv are [4 * hidden])
    weight = 1.0 + 0.5 * torch.arange(BRANCHES).reshape(1, 1, BRANCHES, 1) + 0.1 * torch.randn(1, 1, BRANCHES, HIDDEN)
    x_dev = upload(mesh_device, x, BF16, shard_dim=3)
    weight_dev = upload(mesh_device, weight.float(), FP32, shard_dim=3)
    composed, fused = _composed_and_fused(mesh_device, x_dev, weight_dev)

    expected = _per_branch_reference(x, weight)
    got_composed = torch.cat(download_shards(composed), dim=-1)
    got_fused = torch.cat(download_shards(fused), dim=-1)
    for name, got in (("composed", got_composed), ("fused", got_fused)):
        for branch in range(BRANCHES):
            rel = float((got[..., branch, :].float() - expected[..., branch, :].float()).norm())
            rel /= float(expected[..., branch, :].float().norm())
            assert rel < 1e-2, f"{name} branch {branch}: relative error {rel:.3e} against its own norm weight"
    # the fused body is the composed chain bitwise (registry tolerance BITWISE)
    assert torch.equal(got_composed.view(torch.int16), got_fused.view(torch.int16))
