# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-layer PCC of pi0_5 ttnn_siglip vs HF SigLIP on Gemma3 vision weights (diagnostic, PI0_SIGLIP_BS=0 path).

For each encoder layer i reports:
  chained  : TT running its own output through layers 0..i vs HF
  isolated : TT layer i fed HF's exact input, vs HF layer i output
"""
import json
import os

import torch
import ttnn

os.environ.setdefault("PI0_SIGLIP_BS", "0")
from transformers import SiglipVisionConfig, SiglipVisionModel

from models.experimental.pi0_5.common.configs import SigLIPConfig

# Optional precision overrides (diagnostic only):
#   DIAG_HIFI4=1    every compute config -> HiFi4, math_approx_mode=False
#   DIAG_EXACT_EXP=1  SDPA exp_approx_mode=False
#   DIAG_EXACT_GELU=1 fused linear activation "gelu" -> unfused exact ttnn.gelu
if os.environ.get("DIAG_HIFI4") == "1":
    _cfg = ttnn.WormholeComputeKernelConfig

    def _hifi4(*a, **k):
        k["math_fidelity"] = ttnn.MathFidelity.HiFi4
        k["math_approx_mode"] = False
        return _cfg(*a, **k)

    ttnn.WormholeComputeKernelConfig = _hifi4
if os.environ.get("DIAG_EXACT_EXP") == "1":
    import models.experimental.pi0_5.tt.ttnn_siglip as _s

    _s.get_sdpa_exp_approx_mode = lambda *_a, **_k: False
if os.environ.get("DIAG_EXACT_GELU") == "1":
    _lin = ttnn.linear

    def _linear(*a, **k):
        if k.get("activation") == "gelu":
            k.pop("activation")
            return ttnn.gelu(_lin(*a, **k), fast_and_approximate_mode=False)
        return _lin(*a, **k)

    ttnn.linear = _linear
from models.experimental.pi0_5.tt.ttnn_siglip import SigLIPVisionTowerTTNN
from models.experimental.pi0_7.common.vision import interp_pos
from models.experimental.pi0_7.tests.pcc import test_pcc_siglip448_pi05tt as T


def main():
    size = int(os.environ.get("PI07_IMAGE_SIZE", "448"))
    T.SIZE = size
    w = T.load_vision_weights()
    w["vision_model.embeddings.position_embedding.weight"] = interp_pos(
        w["vision_model.embeddings.position_embedding.weight"], size
    )
    pix = T.images(1)
    cfg = json.load(open(f"{T.CKPT}/config.json"))["vision_config"]
    cfg["image_size"] = size
    hf = SiglipVisionModel(SiglipVisionConfig(**cfg)).eval()
    hf.load_state_dict({k.replace("vision_model.", "", 1): v for k, v in w.items()})
    with torch.no_grad():
        hs = hf(pix, output_hidden_states=True).hidden_states  # [emb, l0..l26]

    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        tcfg = SigLIPConfig(
            hidden_size=1152,
            intermediate_size=4304,
            num_hidden_layers=27,
            num_attention_heads=16,
            image_size=size,
            patch_size=14,
        )
        tower = SigLIPVisionTowerTTNN(tcfg, w, dev)
        pix_tt = ttnn.from_torch(pix, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        h = tower.patch_embed.forward(pix_tt)
        pos = ttnn.embedding(tower.position_ids, tower.pos_emb_weights, layout=ttnn.TILE_LAYOUT)
        h = ttnn.add(h, pos)
        t2 = lambda x: ttnn.to_torch(x).float().reshape(hs[0].shape)
        print(f"embeddings: PCC {T.pcc(hs[0], t2(h)):.5f}  hf std {hs[0].std():.3f} max {hs[0].abs().max():.1f}")
        fp32_resid = os.environ.get("DIAG_FP32_RESID") == "1"

        def fwd(blk, x):
            if not fp32_resid:
                return blk.forward(x)
            # residual stream kept in fp32; sublayers still see bf16
            x32 = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
            n = blk._sharded_layer_norm(ttnn.typecast(x32, ttnn.bfloat16), blk.ln1_weight, blk.ln1_bias)
            x32 = ttnn.add(x32, ttnn.typecast(blk.attention.forward(n), ttnn.float32), dtype=ttnn.float32)
            n = blk._sharded_layer_norm(ttnn.typecast(x32, ttnn.bfloat16), blk.ln2_weight, blk.ln2_bias)
            return ttnn.add(x32, ttnn.typecast(blk.mlp.forward(n), ttnn.float32), dtype=ttnn.float32)

        for i, blk in enumerate(tower.blocks):
            h = fwd(blk, h)
            x_in = ttnn.from_torch(hs[i], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            iso = t2(fwd(blk, x_in))
            ref = hs[i + 1]
            print(
                f"layer {i:2d}: chained {T.pcc(ref, t2(h)):.5f}  isolated {T.pcc(ref, iso):.5f}  "
                f"delta-isolated {T.pcc(ref - hs[i], iso - hs[i]):.5f}  hf max {ref.abs().max():.1f}"
            )
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
