# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Shared by the MAGI-2 tests: accuracy bars and check, the Galaxy mesh, device-tensor helpers and the structured
inputs that make attention peaked as in a trained model."""

from __future__ import annotations

import math
import os

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.layers_magi2 import MeshLayout
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

BF16_PCC, BF16_RMSE = 0.9999, 0.01
FP32_PCC, FP32_RMSE = 0.99999, 0.005
# Long bf16 reductions (attention over many keys, full layers): the floor the bf16 reference itself reaches.
FLOOR_PCC, FLOOR_RMSE = 0.9998, 0.02
# The same bars as `assert_quality` arguments.
BF16 = dict(pcc=BF16_PCC, relative_rmse=BF16_RMSE)
FP32 = dict(pcc=FP32_PCC, relative_rmse=FP32_RMSE)
FLOOR = dict(pcc=FLOOR_PCC, relative_rmse=FLOOR_RMSE)

GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
FULL_SIZE = pytest.mark.skipif(os.environ.get("MAGI2_FULL_SIZE") != "1", reason="full size: MAGI2_FULL_SIZE=1")
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2
HEAD_DIM = 128


def check(label: str, out, expected, *, pcc: float, rmse: float, asserted: bool = True, **info) -> None:
    """PCC and RMSE / std of the reference, logged and (unless `asserted` is False) asserted."""
    out = torch.as_tensor(out).double().flatten()
    expected = torch.as_tensor(expected).double().flatten()
    got_pcc = torch.corrcoef(torch.stack([out, expected]))[0, 1].item()
    got_rmse = ((out - expected).pow(2).mean().sqrt() / expected.std()).item()
    extra = " ".join(f"{k}={v}" for k, v in info.items())
    logger.info(f"{label}: PCC {got_pcc:.6f} RMSE/std {got_rmse:.4%} {extra}")
    if asserted:
        assert (
            got_pcc >= pcc and got_rmse <= rmse
        ), f"{label}: PCC {got_pcc:.6f} < {pcc} or RMSE/std {got_rmse:.4%} > {rmse:.2%}"


def checkpoint_dir() -> str:
    ckpt = os.environ.get("MAGI2_CKPT")
    if not ckpt:
        pytest.skip("set MAGI2_CKPT to the sand-ai/MAGI-2-preview checkpoint directory")
    return ckpt


def mesh_layout(mesh_device) -> MeshLayout:
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)


def replicated(mesh_device, a: torch.Tensor, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """Host [..., R, C] -> replicated [1, 1, R, C] (or the 4D shape as given) device tensor."""
    a = a.bfloat16() if dtype == ttnn.bfloat16 else a.float()
    shape = list(a.shape) if a.dim() == 4 else [1] * (4 - a.dim()) + list(a.shape)
    return ttnn.from_torch(a.reshape(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))  # fmt: skip


def device0(t: ttnn.Tensor) -> torch.Tensor:
    """Device 0's shard."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def structured_hidden(n: int, width: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3) -> torch.Tensor:
    """Hidden states whose tokens share low-rank features."""
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    return z @ torch.randn(rank, width, generator=gen) + noise * torch.randn(n, width, generator=gen)


def attention_inputs(kind: str, hq: int, hkv: int, n: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3):
    """q [hq, n, D], k / v [hkv, n, D] bf16 (q head i reads kv head i // (hq / hkv)). "structured": tokens share
    low-rank features in q, k and v (q and k unit-RMS as after the q / k norm); "random": i.i.d."""
    if kind == "random":
        return tuple(torch.randn(h, n, HEAD_DIM, generator=gen).bfloat16() for h in (hq, hkv, hkv))
    rms = lambda t: t / t.pow(2).mean(-1, keepdim=True).sqrt()  # noqa: E731
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    qs, ks, vs = [], [], []
    for _ in range(hkv):
        base = z @ torch.randn(rank, HEAD_DIM, generator=gen)
        ks.append(rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)))
        vs.append(z @ torch.randn(rank, HEAD_DIM, generator=gen) + 0.5 * torch.randn(n, HEAD_DIM, generator=gen))
        qs += [rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)) for _ in range(hq // hkv)]
    return tuple(torch.stack(t).bfloat16() for t in (qs, ks, vs))


def tie_k_to_q(linear_qkv: torch.nn.Module, num_modality: int, hq: int, hkv: int, gen, noise: float = 0.15) -> None:
    """k projection := q projection plus noise (kv head j <- q head j * group), the group's other q heads the same q
    head plus their own noise: every head attends peakedly."""
    d, group = HEAD_DIM, hq // hkv
    with torch.no_grad():
        w = linear_qkv.weight.view(num_modality, (hq + 2 * hkv) * d, -1)
        q = w[:, : hq * d].view(num_modality, hkv, group, d, -1)
        src = q[:, :, 0].reshape(num_modality, hkv * d, -1).float()
        noisy = lambda: (src + noise * src.std() * torch.randn(src.shape, generator=gen)).to(w.dtype)  # noqa: E731
        w[:, hq * d : (hq + hkv) * d] = noisy()
        for i in range(1, group):
            q[:, :, i] = noisy().view(num_modality, hkv, d, -1)


def run_with_routing(core: torch.nn.Module, run, indices: torch.Tensor | None = None):
    """Runs `run()` with the reference CoreMultiHeadMoE `core` routing on its own (indices None) or with the given
    expert choice [heads, tokens, k] and the reference's probabilities for it. -> (output, the indices used)."""
    orig, used = type(core)._route, {}

    def route(x_heads):
        if indices is None:
            probs, idx = orig(core, x_heads)
        else:
            h = x_heads.size(1)
            gate = core.gate.view(h, core.num_experts, core.d_head).float()
            scores = torch.sigmoid(torch.einsum("shd,hed->hse", x_heads.float(), gate))
            idx = indices
            probs = F.normalize(scores.gather(-1, idx), p=1, dim=-1, eps=1e-12) * core.config.route_scale
        used["idx"] = idx
        return probs, idx

    core._route = route
    try:
        with torch.no_grad():
            out = run()
    finally:
        del core._route
    return out, used["idx"]
