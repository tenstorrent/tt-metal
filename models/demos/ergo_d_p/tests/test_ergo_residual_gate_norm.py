# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo's residual epilogue inside ``dit_fused_distributed_rmsnorm`` on a 4x8 galaxy, at Ergo's shapes.

Each case runs the one fused launch, the separate launches it replaced (the norm, then ``ttnn.addcmul`` for a residual
gate or ``ttnn.add`` for the MoE's shared plus routed output) and a float32 torch reference on the same bf16 inputs and
parameters, so the check isolates the op's arithmetic from the model's bf16 parameter rounding.

Shapes: hidden 8192 split over TP8 (1,024 per chip) with 1,280 rows per chip (one 5,120-token chunk over SP4) and 5,120
(a four-chunk group). The local case normalizes 4,096 columns per chip without a gather, wide enough that the op picks
its streamed block-major POST, so the scaled epilogue is covered there too.

The elementwise bound comes from where the arithmetic rounds, not from a fit. The output is bf16, so one bf16 ulp of the
reference covers its rounding. Before that only the normed term loses bits: each FPU operand passes through a 19-bit
source register, which keeps 10 mantissa bits of 1/rms and of the fp32 x / rms (and, on the unscaled bias path, of the
fp32 normed * gamma), so 2^-8 of the normed term bounds the rest. The residual products are exact in fp32 DST. The
fused path must also be no less accurate on average than the separate launches, which round normed * gamma to bf16
before the add.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ergo_d_p.tests.common import DEVICE_PARAMS, MESH_SHAPE, TOPOLOGY, pcc
from models.demos.ergo_d_p.tt.layer import residual_gate
from models.demos.ergo_d_p.tt.norm import load_tp_row, tp_rms_norm
from models.demos.gpt_oss_d_p.tt.ccl import CCLManager
from models.demos.gpt_oss_d_p.tt.config import MeshConfig
from models.demos.gpt_oss_d_p.utils.general_utils import get_default_num_links

HIDDEN = 8192
LOCAL_WIDTH = 4096
EPS = 1e-5
RESIDUAL_STD = 8.0
OPERAND_REL = 2.0**-8
PCC_FLOOR = 0.9999
BF16_MANTISSA_BITS = 7

pytestmark = [
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
    pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True),
]


def _norm_config(mesh_device):
    """The compute config Ergo's layers and MoE give their norms."""
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )


def _to_mesh(mesh_device, t):
    """Host [SP * rows, cols] as the residual stream's layout: rows over the SP rows, columns over the TP columns."""
    sp, tp = tuple(mesh_device.shape)
    return ttnn.from_torch(
        t.reshape(sp, 1, -1, t.shape[-1]),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(sp, tp), dims=(0, 3)),
    )


def _from_mesh(mesh_device, t):
    sp, tp = tuple(mesh_device.shape)
    out = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(sp, tp), dims=(0, 3)))
    return out.reshape(-1, out.shape[-1]).float()


def _row(mesh_device, mesh_config, values):
    """A [cols] parameter row as Ergo loads gammas and gates, plus the bf16 values the device holds."""
    return load_tp_row(values.reshape(1, 1, 1, -1), mesh_device, mesh_config, None), values.bfloat16().float()


def _rms_normed(x, width):
    """x / rms(x) over each ``width``-column group, in float32."""
    groups = x.reshape(x.shape[0], -1, width)
    return (groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + EPS)).reshape(x.shape)


def _check(name, ref, normed_magnitude, fused, unfused):
    """Asserts the bound described in the module docstring and logs both paths' errors."""
    _, exponent = torch.frexp(ref)
    ulp = torch.ldexp(torch.ones_like(ref), exponent - 1 - BF16_MANTISSA_BITS)
    bound = ulp + OPERAND_REL * normed_magnitude
    fused_err, unfused_err = (fused - ref).abs(), (unfused - ref).abs()
    logger.info(
        f"[ergo-pf] {name}: fused mean/max err {fused_err.mean():.4g}/{fused_err.max():.4g}, unfused "
        f"{unfused_err.mean():.4g}/{unfused_err.max():.4g}, worst err/bound {(fused_err / bound).max():.3f}, "
        f"fused vs unfused max {(fused - unfused).abs().max():.4g}"
    )
    assert pcc(f"{name} fused", ref, fused) >= PCC_FLOOR
    assert bool((fused_err <= bound).all()), f"{name}: {(fused_err > bound).sum()} elements over the bound"
    assert fused_err.mean() <= unfused_err.mean()


@pytest.mark.parametrize("rows_per_chip", [1280, 5120], ids=["rows-1280", "rows-5120"])
@pytest.mark.parametrize("site", ["gate", "moe"])
def test_residual_epilogue(mesh_device, device_params, rows_per_chip, site):
    """A residual gate (``gate``: norm(branch) * s*gamma + c * residual, into DRAM) or the MoE output (``moe``:
    norm(shared) * gamma + routed, into L1) as one TP-gathered norm launch, vs the separate launches and torch."""
    torch.manual_seed(0)
    mesh_config = MeshConfig(mesh_device.shape, tp=mesh_device.shape[1])
    ccl = CCLManager(mesh_device, num_links=get_default_num_links(mesh_device), topology=TOPOLOGY)
    rows = rows_per_chip * mesh_config.sp
    branch = torch.randn(rows, HIDDEN).bfloat16()
    residual = (RESIDUAL_STD * torch.randn(rows, HIDDEN)).bfloat16()
    norm_weight = 1.0 + 0.1 * torch.randn(HIDDEN)
    if site == "gate":
        branch_gate, residual_scale = residual_gate(torch.randn(HIDDEN))
        gamma, gamma_host = _row(mesh_device, mesh_config, (norm_weight.double() * branch_gate).float())
        scale, scale_host = _row(mesh_device, mesh_config, residual_scale.float())
    else:
        gamma, gamma_host = _row(mesh_device, mesh_config, norm_weight)
        scale, scale_host = None, torch.ones(HIDDEN)
    x, r = _to_mesh(mesh_device, branch), _to_mesh(mesh_device, residual)
    out_memory = ttnn.DRAM_MEMORY_CONFIG if site == "gate" else ttnn.L1_MEMORY_CONFIG

    def norm(**residual_args):
        return tp_rms_norm(
            x, gamma, mesh_config, ccl, EPS, _norm_config(mesh_device), gate=site == "gate", **residual_args
        )

    fused = _from_mesh(mesh_device, norm(residual=r, residual_scale=scale, memory_config=out_memory))
    ttnn.synchronize_device(mesh_device)
    normed = norm()
    if site == "gate":
        unfused = ttnn.addcmul(normed, r, scale, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    else:
        unfused = ttnn.add(r, normed, dtype=ttnn.bfloat16)
    unfused = _from_mesh(mesh_device, unfused)

    normed_ref = _rms_normed(branch.float(), HIDDEN) * gamma_host
    residual_ref = residual.float() * scale_host
    _check(f"{site} rows/chip {rows_per_chip}", normed_ref + residual_ref, normed_ref.abs(), fused, unfused)


def test_scaled_epilogue_block_major(mesh_device, device_params):
    """The scaled epilogue on the local (no gather) path at a width that streams the input and runs the block-major
    POST, vs the norm followed by ``ttnn.addcmul`` and torch."""
    torch.manual_seed(0)
    mesh_config = MeshConfig(mesh_device.shape, tp=mesh_device.shape[1])
    cols = LOCAL_WIDTH * mesh_config.tp
    rows = 1280 * mesh_config.sp
    branch = torch.randn(rows, cols).bfloat16()
    residual = (RESIDUAL_STD * torch.randn(rows, cols)).bfloat16()
    gamma, gamma_host = _row(mesh_device, mesh_config, 1.0 + 0.1 * torch.randn(cols))
    scale, scale_host = _row(mesh_device, mesh_config, torch.rand(cols))
    x, r = _to_mesh(mesh_device, branch), _to_mesh(mesh_device, residual)

    def norm(**residual_args):
        return ttnn.experimental.dit_fused_distributed_rmsnorm(
            x,
            None,
            mesh_device,
            [],
            epsilon=EPS,
            weight=gamma,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=_norm_config(mesh_device),
            **residual_args,
        )

    fused = _from_mesh(mesh_device, norm(bias=r, bias_scale=scale))
    unfused = _from_mesh(mesh_device, ttnn.addcmul(norm(), r, scale, memory_config=ttnn.DRAM_MEMORY_CONFIG))

    normed_ref = _rms_normed(branch.float(), LOCAL_WIDTH) * gamma_host
    residual_ref = residual.float() * scale_host
    _check("local block-major", normed_ref + residual_ref, normed_ref.abs(), fused, unfused)
