# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: the dense FFN alone (L0-L3: M3's DenseMLP with the clamped SwiGLU) vs the golden FFN branch,
fed the golden's own pre-FFN rows. M3 test_dense_mlp_vs_ref analogue. NEVER RUN ON SILICON (written 2026-12-14);
bound: the L0 layer output 0.99942 in test_m4_layer_vs_ref.
"""

import os

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tests.m4_device_params import RING_8X1, pcc_report
from models.demos.minimax_m4.tt.layer import M4PrefillLayer


@pytest.mark.parametrize("layer", [0, 3], ids=["L0", "L3"])
@pytest.mark.parametrize("total_tokens", [2048, 4096], ids=["T2048", "T4096"])
@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_m4_dense_ffn_vs_ref(mesh_device, device_params, layer, total_tokens, m4_cfg, m4_threshold, m4_golden):
    cfg = m4_cfg
    assert not cfg.is_moe(layer)
    w = load_weights(cfg, layers=[layer])
    sp = mesh_device.shape[0]
    t = total_tokens // sp
    g = torch.Generator().manual_seed(87)
    h = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    ref, _ = golden.ffn_branch(cfg, w, layer, h)

    dut = M4PrefillLayer(
        mesh_device,
        cfg,
        w,
        layer,
        seq_len_per_chip=t,
        num_links=int(os.getenv("M4_NUM_LINKS", "1")),
        cache_path=os.getenv("M4_WEIGHT_CACHE"),
    )
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    th = ttnn.from_torch(
        h.reshape(sp, 1, t, -1), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
    )
    y = dut.ffn(ttnn.multiply(ttnn.rms_norm(th, epsilon=cfg.eps), dut.ffn_gain))
    ttnn.synchronize_device(mesh_device)
    got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1)))
    got = got.reshape(-1, cfg.hidden)
    ok, pcc = pcc_report(f"dense FFN L{layer}", ref, got, m4_threshold("dense_ffn.out"))
    pcc_report("layer-out view (h + FFN; reported)", ref + h.float(), got.float() + h.float(), 0.0)
    assert ok, f"dense FFN L{layer} PCC {pcc}"
