# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: the MoE FFN alone (L4, EP8 on an 8-chip ring) vs m4ref, fed the reference's own pre-FFN rows.

Separates the three error sources the full layer test lumps together:
  quant  - reference with host block-float-round-tripped experts (ref_q) vs the bf16 reference: weight quantization only
  dut    - device FFN vs the bf16 reference: everything
  kernel - device FFN vs ref_q: router/dispatch/expert kernel/combine error at equal weights (gated, PCC >= 0.99)
Router picks come from the same input on both sides, so routing flips from attention noise are excluded here.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from m4ref import M4Config, M4Reference
from m4ref.model import rms
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights
from models.demos.minimax_m4.tt.layer import M4PrefillLayer

SEED, LAYER = 51, 4
DTYPES = {"bf4": ttnn.bfloat4_b, "bf8": ttnn.bfloat8_b}


def _cmp(name, ref, got):
    ref, got = ref.float(), got.float()
    _, pcc = comp_pcc(ref, got, 0.0)
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    logger.info(f"{name}: PCC {pcc:.6f} rel_L2 {rel:.5f}")
    return pcc, rel


def ref_ffn(refm: M4Reference, layer: int, h: torch.Tensor):
    """M4Reference.ffn without the residual add or the bf16 rounding (FFN output only, float32)."""
    c, w = refm.cfg, refm.w
    n = rms(h, c.eps) * w.ffn_gamma(layer)
    router, bias = w.router(layer)
    probs = torch.sigmoid(n @ router.float())
    ids = (probs + bias.float()).topk(c.topk_experts, dim=-1).indices
    picked = probs.gather(1, ids)
    wts = c.routed_scale * picked / picked.sum(-1, keepdim=True)
    out = refm._swiglu(n, *w.ffn_expert(layer, "shared_"))
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        out[rows] += refm._swiglu(n[rows], *w.ffn_expert(layer, "routed_", e)) * wts[rows, slot][:, None]
    return out, ids


@pytest.mark.parametrize("expert_dtype", ["bf4", "bf8"])
@pytest.mark.parametrize("total_tokens", [2048, 4096], ids=["T2048", "T4096"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(5400)
def test_m4_moe_ffn_vs_ref(mesh_device, device_params, total_tokens, expert_dtype):
    cfg = M4Config.load()
    w = BankedSyntheticM4Weights(cfg, seed=SEED, layers=[LAYER])
    wq = BankedSyntheticM4Weights(cfg, seed=SEED, layers=[LAYER], quant=expert_dtype)
    sp = mesh_device.shape[0]
    t = total_tokens // sp
    g = torch.Generator().manual_seed(87)
    x = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    look = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    h = M4Reference(cfg, w).layer(LAYER, x, look).pre_ffn  # the reference's own pre-FFN rows (bf16)

    ref, ids = ref_ffn(M4Reference(cfg, w), LAYER, h)
    ref_q, ids_q = ref_ffn(M4Reference(cfg, wq), LAYER, h)
    assert torch.equal(ids, ids_q)
    load = torch.bincount(ids.flatten(), minlength=cfg.n_experts)
    logger.info(f"router: {int((load > 0).sum())}/{cfg.n_experts} experts hit, tokens/expert max {int(load.max())} "
                f"mean {load.float().mean():.1f}")

    dut = M4PrefillLayer(
        mesh_device, cfg, w, LAYER, seq_len_per_chip=t, num_links=int(os.getenv("M4_NUM_LINKS", "1")),
        expert_weight_dtype=DTYPES[expert_dtype],
        cache_path=os.getenv("M4_WEIGHT_CACHE") and f"{os.getenv('M4_WEIGHT_CACHE')}/{expert_dtype}",
    )
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    th = ttnn.from_torch(h.reshape(sp, 1, t, -1), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         mesh_mapper=mapper)
    n = ttnn.multiply(ttnn.rms_norm(th, epsilon=cfg.eps), dut.ffn_gain)
    y = dut.ffn(n)
    ttnn.synchronize_device(mesh_device)
    got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1)))
    got = got.reshape(-1, cfg.hidden)

    _cmp(f"quant  ({expert_dtype} ref_q vs bf16 ref)", ref, ref_q)
    _cmp(f"dut    ({expert_dtype} device vs bf16 ref)", ref, got)
    pcc, _ = _cmp(f"kernel ({expert_dtype} device vs ref_q)", ref_q, got)
    # Layer-output view: what the FFN error does to out = h + ffn(h).
    _cmp("layer out (device FFN + h vs bf16 ref)", ref + h.float(), got + h.float())
    assert pcc >= 0.99, f"MoE FFN kernel PCC {pcc} vs quantized reference"
