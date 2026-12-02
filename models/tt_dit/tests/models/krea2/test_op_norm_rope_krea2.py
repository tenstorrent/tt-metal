# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Krea-2 DiT norms and RoPE on the existing DistributedRMSNorm (fused dit_fused_distributed_rmsnorm op),
# against the reference math (krea-2 mmdit.py: rope, ropeapply, RMSNorm) in fp32 on CPU.
#
# Cases, at the full 2048x2048 sequence (512 text + 16384 image tokens) on a BH Galaxy (4, 8),
# TP=4 on mesh axis 0 and SP=8 on mesh axis 1, as the ideogram4 Galaxy tests:
#   qk_q / qk_k:  per-head QK RMSNorm (weight = scale + 1, eps 1e-5) fused with 3-axis RoPE.
#                 The reference rotates adjacent pairs; so does the op (32x32 transformation matrix),
#                 so no head-dim permutation is needed.
#   adaln:        (1 + scale) * RMSNorm(x) + shift over d=6144, hidden fractured on TP.
#                 (1 + scale) goes in as dynamic_weight, shift as dynamic_bias.
#   lastlayer:    the same form for LastLayer, with its own scale/shift.
# QK cases run with bf16 and fp32 activations, adaLN cases with bf16; norm weights stay bf16.

import pytest
import torch
from loguru import logger

import ttnn

from ....layers.normalization import DistributedRMSNorm
from ....parallel.manager import CCLManager
from ....utils import tensor
from ....utils.mochi import get_rot_transformation_mat
from ....utils.test import ring_params

HIDDEN = 6144
HEADS = 48
KV_HEADS = 12
HEAD_DIM = 128
ROPE_AXES = (32, 48, 48)
ROPE_THETA = 1e3
EPS = 1e-5
TXT_LEN = 512
GRID = 128  # 2048 px / VAE 8 / patch 2
SEQ = TXT_LEN + GRID * GRID

# (min PCC, max RMSE/std) per activation dtype.
BARS = {"bf16": (0.9999, 0.01), "fp32": (0.99999, 0.005)}


# ---- reference math, copied from krea-2 mmdit.py (without torch.compile / einops) ----


def rope(pos: torch.Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> torch.Tensor:
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / ((theta * ntk) ** scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = out.reshape(*out.shape[:-1], 2, 2)
    return out.float()


def ropeapply(xq: torch.Tensor, xk: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    freqs = freqs[:, None, :, :, :]
    xq_ = freqs[..., 0] * xq_[..., 0] + freqs[..., 1] * xq_[..., 1]
    xk_ = freqs[..., 0] * xk_[..., 0] + freqs[..., 1] * xk_[..., 1]
    return xq_.reshape(*xq.shape).to(xq.dtype), xk_.reshape(*xk.shape).to(xk.dtype)


def rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    t = x.float()
    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * (scale.float() + 1.0)


def positional_encoding(pos: torch.Tensor) -> torch.Tensor:
    return torch.cat([rope(pos[..., i], d, ROPE_THETA) for i, d in enumerate(ROPE_AXES)], dim=-3)


def positions() -> torch.Tensor:
    """sampling.prepare: text at (0, 0, 0), image token (h, w) at (0, h, w). [1, SEQ, 3]."""
    img = torch.zeros(GRID, GRID, 3)
    img[..., 1] = torch.arange(GRID)[:, None]
    img[..., 2] = torch.arange(GRID)[None, :]
    pos = torch.cat([torch.zeros(TXT_LEN, 3), img.reshape(-1, 3)], dim=0)
    # The reference einsum pairs pos with float64 omega; positions are small integers, exact in both.
    return pos[None].double()


# ---- helpers ----


def metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    a = ref.flatten().double()
    b = out.flatten().double()
    da, db = a - a.mean(), b - b.mean()
    pcc = (da @ db / (da.norm() * db.norm())).item()
    rmse_std = ((a - b).pow(2).mean().sqrt() / a.std()).item()
    return pcc, rmse_std


def to_dev(x: torch.Tensor, mesh, dtype: str, mesh_axes) -> ttnn.Tensor:
    tt_dtype = ttnn.float32 if dtype == "fp32" else ttnn.bfloat16
    return tensor.from_torch(x, device=mesh, dtype=tt_dtype, mesh_axes=mesh_axes)


def make_norm(mesh, ccl, dim: int, weight: torch.Tensor, tp_axis: int) -> DistributedRMSNorm:
    # DistributedRMSNorm keeps its weight in bf16 (no dtype option); the fp32 cases use it as is.
    norm = DistributedRMSNorm(
        embedding_dim=dim,
        norm_eps=EPS,
        norm_elementwise_affine=True,
        bias=False,
        mesh_axis=tp_axis,
        mesh_device=mesh,
        ccl_manager=ccl,
    )
    norm.load_torch_state_dict({"weight": weight})
    return norm


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [pytest.param((4, 8), 1, 0, 2, ring_params, ttnn.Topology.Ring, id="bh_galaxy_sp8tp4")],
    indirect=["mesh_device", "device_params"],
)
def test_norm_rope_krea2(
    *,
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    topology: ttnn.Topology,
) -> None:
    tp = tuple(mesh_device.shape)[tp_axis]
    sp = tuple(mesh_device.shape)[sp_axis]
    assert SEQ % (32 * sp) == 0
    ccl = CCLManager(mesh_device, num_links=num_links, topology=topology)
    trans_mat = tensor.from_torch(get_rot_transformation_mat(), device=mesh_device)

    freqs = positional_encoding(positions())  # [1, SEQ, 64, 2, 2]
    # Host table for the op: one cos/sin per adjacent pair, repeated for both members of the pair.
    cos = freqs[..., 0, 0].repeat_interleave(2, dim=-1)[:, None]  # [1, 1, SEQ, HEAD_DIM]
    sin = freqs[..., 1, 0].repeat_interleave(2, dim=-1)[:, None]
    assert torch.equal(freqs[..., 0, 1], -freqs[..., 1, 0]) and torch.equal(freqs[..., 1, 1], freqs[..., 0, 0])

    seq_axes = [None, None, sp_axis, None]  # cos/sin: sequence on SP, replicated on TP
    act_axes = [None, None, sp_axis, tp_axis]  # activations: sequence on SP, hidden on TP
    head_axes = [None, tp_axis, sp_axis, None]  # head-split output: heads on TP, sequence on SP
    vec_axes = [None, None, tp_axis]  # modulation vectors [1, 1, d]: hidden on TP

    results = []

    def record(case: str, dtype: str, ref: torch.Tensor, out: torch.Tensor) -> None:
        pcc, rmse_std = metrics(ref, out)
        min_pcc, max_rmse = BARS[dtype]
        ok = pcc >= min_pcc and rmse_std <= max_rmse
        name = f"{case}_{dtype}"
        logger.info(
            f"METRIC case={name} pcc={pcc:.7f} rmse_std={rmse_std:.6f} "
            f"bar_pcc={min_pcc} bar_rmse_std={max_rmse} pass={ok}"
        )
        results.append((name, ok))

    for dtype in ("bf16", "fp32"):
        torch_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16

        # ---- per-head QK RMSNorm + RoPE ----
        for case, heads in (("qk_q", HEADS), ("qk_k", KV_HEADS)):
            torch.manual_seed(1 if case == "qk_q" else 2)
            x = (torch.randn(1, SEQ, heads * HEAD_DIM) * 2 + 0.3).to(torch_dtype)
            scale = 0.1 * torch.randn(HEAD_DIM)

            # reference: B L (H D) -> B H L D, RMSNorm over head_dim, then ropeapply
            xh = x.float().reshape(1, SEQ, heads, HEAD_DIM).permute(0, 2, 1, 3)
            normed = rms_norm(xh, scale)
            ref, _ = ropeapply(normed, normed, freqs)

            norm = make_norm(mesh_device, ccl, heads * HEAD_DIM, (scale + 1.0).repeat(heads), tp_axis)
            tt_out = norm(
                to_dev(x[None], mesh_device, dtype, act_axes),
                num_heads_per_device=heads // tp,
                rope_cos=to_dev(cos, mesh_device, dtype, seq_axes),
                rope_sin=to_dev(sin, mesh_device, dtype, seq_axes),
                trans_mat=trans_mat,
                per_head_norm=True,
            )
            out = tensor.to_torch(tt_out, mesh_axes=head_axes)
            assert out.shape == ref.shape, (out.shape, ref.shape)
            record(case, dtype, ref, out)

        # ---- adaLN-modulated RMSNorm (block pre/post norm and LastLayer) ----
        # bf16 only: the reference DiT keeps activations in bf16. With fp32 input at 1536 channels
        # per chip the fused op's circular buffers exceed L1 (1669632 B > 1572864 B).
        if dtype == "fp32":
            continue
        for case, seed, x_std in (("adaln", 3, 4.0), ("lastlayer", 4, 16.0)):
            torch.manual_seed(seed)
            x = torch.randn(1, SEQ, HIDDEN) * x_std
            x[..., torch.randperm(HIDDEN)[:8]] *= 30  # a few large-magnitude channels, as in DiT residuals
            x = x.to(torch_dtype)
            scale = 0.1 * torch.randn(HIDDEN)
            mod_scale = (0.5 * torch.randn(1, 1, HIDDEN)).to(torch_dtype)
            mod_shift = (0.5 * torch.randn(1, 1, HIDDEN)).to(torch_dtype)

            ref = (1 + mod_scale.float()) * rms_norm(x, scale) + mod_shift.float()

            norm = make_norm(mesh_device, ccl, HIDDEN, scale + 1.0, tp_axis)
            tt_out = norm(
                to_dev(x[None], mesh_device, dtype, act_axes),
                dynamic_weight=to_dev(1 + mod_scale.float(), mesh_device, dtype, vec_axes),
                dynamic_bias=to_dev(mod_shift, mesh_device, dtype, vec_axes),
            )
            out = tensor.to_torch(tt_out, mesh_axes=act_axes)[0]
            assert out.shape == ref.shape, (out.shape, ref.shape)
            record(case, dtype, ref, out)

    failed = [name for name, ok in results if not ok]
    assert not failed, f"below bar: {failed}"
