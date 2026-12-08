# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""π0.7 vision step 1: our π0.5 TT SigLIP, fed Gemma3-4B's vision weights at 448 px.

π0.5 (PaliGemma) and Gemma3 ship the same encoder: SigLIP So400m/14, 27 layers, width 1152. Only the image size
differs (224 vs 896). π0.7 uses 448 px, so we reuse `pi0_5/tt/ttnn_siglip.py` (on-device patch embedding,
block-sharded encoder, traceable) and let it interpolate the 64x64 position table to 32x32.

Checks PCC against HF SiglipVisionModel(interpolate_pos_encoding=True) in fp32, then times eager and traced runs.

    HF_MODEL=/path/to/gemma-3-4b-it TT_VISIBLE_DEVICES=0 pytest -s \
        models/experimental/pi0_7/tests/pcc/test_pcc_siglip448_pi05tt.py
"""
import glob
import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
import ttnn
from PIL import Image
from safetensors import safe_open

from models.experimental.pi0_5.common.configs import SigLIPConfig
from models.experimental.pi0_5.tt.ttnn_siglip import SigLIPVisionTowerTTNN
from models.experimental.pi0_7.common.vision import interp_pos

CKPT = os.environ.get("HF_MODEL", "/home/user/hf_models/gemma-3-4b-it")
DOG = Path(__file__).resolve().parents[4] / "demos/multimodal/gemma3/dog.jpg"
SIZE = int(os.environ.get("PI07_IMAGE_SIZE", "448"))


def load_vision_weights():
    """Gemma3 `model.vision_tower.vision_model.*` -> the `vision_model.*` names ttnn_siglip expects."""
    w = {}
    for f in glob.glob(f"{CKPT}/*.safetensors"):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if "vision_tower.vision_model." in k:
                    w["vision_model." + k.split("vision_tower.vision_model.", 1)[1]] = h.get_tensor(k).float()
    return w


def images(batch):
    """Real image first (dog.jpg), random [-1, 1] for the rest; SigLIP normalisation is (x - 0.5) / 0.5."""
    dog = Image.open(DOG).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    x = torch.tensor(list(dog.getdata()), dtype=torch.float32).view(SIZE, SIZE, 3).permute(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    rest = torch.rand(batch - 1, 3, SIZE, SIZE) * 2 - 1
    return torch.cat([x[None], rest], 0)


def hf_reference(w, pix):
    from transformers import SiglipVisionConfig, SiglipVisionModel

    cfg = json.load(open(f"{CKPT}/config.json"))["vision_config"]
    m = SiglipVisionModel(SiglipVisionConfig(**cfg)).eval()
    missing, unexpected = m.load_state_dict({k.replace("vision_model.", "", 1): v for k, v in w.items()}, strict=False)
    assert not missing, missing
    with torch.no_grad():
        return m(pix, interpolate_pos_encoding=(SIZE != cfg["image_size"])).last_hidden_state


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576, "trace_region_size": 50_000_000}], indirect=True)
@pytest.mark.parametrize("batch", [1, 3, 4])
def test_siglip448_pi05tt(device, batch):
    w = load_vision_weights()
    pix = images(batch)
    ref = hf_reference(w, pix)

    cfg = SigLIPConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=SIZE,
        patch_size=14,
    )
    # ttnn_siglip's own resize path (fallback_ops.interpolate) is broken, so hand it the 32x32 table directly.
    # Same bicubic resize HF uses; verified identical to HF interpolate_pos_encoding (PCC 1.0, max diff 0).
    w_tt = dict(w)
    w_tt["vision_model.embeddings.position_embedding.weight"] = interp_pos(
        w["vision_model.embeddings.position_embedding.weight"], SIZE
    )
    tower = SigLIPVisionTowerTTNN(cfg, w_tt, device)
    pix_tt = ttnn.from_torch(
        pix, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    out = ttnn.to_torch(tower.forward(pix_tt)).float()
    assert out.shape == ref.shape, (out.shape, ref.shape)
    per_img = [pcc(ref[i], out[i]) for i in range(batch)]
    print(f"\n{SIZE}px batch={batch}: PCC per image {[round(p, 5) for p in per_img]} (image 0 = dog.jpg)")

    def timed(fn, n=10):
        ts = []
        for _ in range(n):
            ttnn.synchronize_device(device)
            t = time.perf_counter()
            fn()
            ttnn.synchronize_device(device)
            ts.append((time.perf_counter() - t) * 1000)
        return statistics.median(ts)

    eager = timed(lambda: ttnn.deallocate(tower.forward(pix_tt)))
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    traced_out = tower.forward(pix_tt)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    traced = timed(lambda: ttnn.execute_trace(device, tid, cq_id=0, blocking=False))
    trace_pcc = pcc(ref[0], ttnn.to_torch(traced_out).float()[0])
    ttnn.release_trace(device, tid)
    print(
        f"{SIZE}px batch={batch}: eager {eager:.2f} ms, traced {traced:.2f} ms ({traced / batch:.2f} ms/image), traced PCC img0 {trace_pcc:.5f}"
    )
    assert min(per_img) > 0.99, per_img
