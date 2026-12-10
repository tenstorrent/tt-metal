# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""MEM history video encoder on one Blackhole chip (tt/mem_vision.py + tt/mem_merge.py) vs encode_frames.

  TT_VISIBLE_DEVICES=0000:01:00.0 pytest -s models/experimental/pi0_7/full_variant/test_tt_mem_vision.py

Frames: dog.jpg, shifted a few pixels per frame. The stock tower is at ~0.94-0.96 end-to-end PCC on this checkpoint
(post_mortem.md, vision entry), so the end-to-end bar is the K = 1 level; the temporal layers themselves are checked
right after the first two (>= 0.999 per frame), and the merge kernel alone against the exact joint softmax.
"""
import math
import os
import time

import pytest
import torch

os.environ.setdefault("PI0_SIGLIP_GELU_APPROX", "0")
os.environ.setdefault("PI0_SIGLIP_GELU", "tanh")
os.environ.setdefault("PI0_SIGLIP_ACT_DTYPE", "bf16")
os.environ.setdefault("PI0_SIGLIP_LN_FP32", "1")
os.environ.setdefault("PI0_SDPA_HIFI", "4")
os.environ.setdefault("PI0_SIGLIP_QKV_IL", "1")

import ttnn  # noqa: E402

from models.experimental.pi0_7.full_variant.test_torch_pi07_full import _vision_weights  # noqa: E402
from models.experimental.pi0_7.full_variant.torch_pi07_full import Pi07FullConfig, Pi07FullReference  # noqa: E402

K = int(os.environ.get("PI07_MEM_K", "6"))
DOG = os.path.join(os.path.dirname(__file__), "../../../demos/multimodal/gemma3/dog.jpg")


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


@pytest.fixture(scope="module")
def device():
    d = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=200_000_000)
    yield d
    ttnn.close_device(d)


def test_mem_merge_kernel(device):
    """The merge kernel == the exact joint softmax over own-frame keys + same-patch earlier frames."""
    from models.experimental.pi0_7.tt.mem_merge import mem_merge

    torch.manual_seed(0)
    B, H, P, d, dp = 2, 16, 1024, 72, 96
    scale, KXV = 1 / math.sqrt(d), -85.0
    mu = float(torch.tensor(scale, dtype=torch.float32) * KXV)
    z = lambda: torch.cat([torch.randn(K, H, P, d), torch.zeros(K, H, P, dp - d)], -1).bfloat16().float()  # noqa
    q, k, v = z(), z(), z()
    valid = torch.ones(K)
    valid[0] = 0
    o, want = torch.empty(K, H, P, dp), torch.empty(K, H, P, d)
    for t in range(K):
        ss = q[t] @ k[t].transpose(-1, -2) * scale
        a = torch.cat([ss, torch.full((H, P, 1), mu)], -1).softmax(-1)
        o[t] = a[..., :P] @ v[t]
        o[t][..., 82] = a[..., P]
        inf = torch.full((H, P), -float("inf"))
        st = torch.stack([(q[t] * k[j]).sum(-1) * scale if j < t and valid[j] > 0 else inf for j in range(K)], -1)
        aa = torch.cat([ss, st], -1).softmax(-1)
        want[t] = (aa[..., :P] @ v[t] + (aa[..., P:, None] * v.permute(1, 2, 0, 3)).sum(-2))[..., :d]
    T = lambda x: ttnn.from_torch(x.bfloat16(), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)  # noqa
    ch = lambda x: [T(x[c * B : (c + 1) * B]) for c in range(K // B)]  # noqa
    qs, ks, vs, os_ = ch(q), ch(k), ch(v), ch(o)
    vt = valid[:, None, None].expand(-1, 32, 32).permute(1, 0, 2).reshape(1, 1, 32, 32 * K)
    kv = [(ks[t // B], vs[t // B], t % B) for t in range(K)]
    qo = [(qs[t // B], os_[t // B], t % B) for t in range(K)]
    mem_merge(kv, qo, T(vt), scale=scale, mu=mu, marker_dim=82)
    got = torch.cat([ttnn.to_torch(x).float() for x in os_])[..., :d]
    p = [pcc(got[t], want[t]) for t in range(K)]
    print(f"\nmerge kernel PCC per frame {[round(x, 6) for x in p]}")
    assert min(p) > 0.9999


def test_mem_vision(device):
    from PIL import Image

    from models.experimental.pi0_5.common.configs import SigLIPConfig
    from models.experimental.pi0_5.tt.ttnn_siglip import SigLIPVisionTowerTTNN
    from models.experimental.pi0_7.common.vision import interp_pos
    from models.experimental.pi0_7.tt.mem_vision import TtMemVision

    cfg = Pi07FullConfig()
    w = _vision_weights()
    ref = Pi07FullReference(cfg, w)
    im = Image.open(DOG).convert("RGB").resize((480, 480))
    im = torch.tensor(list(im.getdata()), dtype=torch.float32).view(480, 480, 3).permute(2, 0, 1) / 127.5 - 1
    fr = torch.stack([im[:, 4 * t : 4 * t + 448, 3 * t : 3 * t + 448] for t in range(K)])[None]
    fv = torch.ones(1, K, dtype=torch.bool)
    want = ref.encode_frames(fr, fv)[0]

    vw = {"vision_model." + k[len("vision.") :]: v for k, v in w.items() if k.startswith("vision.")}
    key = "vision_model.embeddings.position_embedding.weight"
    vw[key] = interp_pos(vw[key], cfg.image_size)
    scfg = SigLIPConfig(
        hidden_size=cfg.vision_width,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
    )
    tower = SigLIPVisionTowerTTNN(scfg, vw, device)
    mem = TtMemVision(tower, cfg, K, device, batch=min(2, K))
    pe = tower.patch_embed
    px = ttnn.from_torch(
        pe.host_patches(fr[0], cfg.patch_size, pe.in_features_padded),
        ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    # right after the first two temporal layers: every frame, including the merged ones
    for L in cfg.temporal_layers[:2]:
        r = ref.encode_frames(fr, fv, return_layer=L)[0]
        zs = mem.forward(px, upto=L)
        z = torch.cat([ttnn.to_torch(ttnn.sharded_to_interleaved(x)).float().reshape(-1, 1024, 1152) for x in zs])
        for x in zs:  # L1-sharded residuals: free them before the next run
            ttnn.deallocate(x)
        p = [pcc(z[t], r[t]) for t in range(K)]
        print(f"after layer {L}: PCC per frame {[round(x, 5) for x in p]}")
        assert min(p) > 0.999

    out = ttnn.to_torch(mem.forward(px)).float()[0]
    p_mem = pcc(out, want)
    p_k1 = pcc(out, ref.encode_frames(fr[:, -1:])[0])
    print(f"end to end: PCC vs MEM reference {p_mem:.5f} (vs the K = 1 reference {p_k1:.5f})")
    assert p_mem > 0.93 and p_mem > p_k1

    tid = ttnn.begin_trace_capture(device, cq_id=0)
    mem.forward(px)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    t0 = time.time()
    for _ in range(5):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    print(f"traced: {(time.time() - t0) / 5 * 1e3:.1f} ms for one camera x {K} frames")
    ttnn.release_trace(device, tid)
