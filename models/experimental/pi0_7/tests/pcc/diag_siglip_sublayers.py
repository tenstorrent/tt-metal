# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sublayer error of pi0_5 ttnn_siglip on Gemma3 vision weights vs HF fp32, next to CPU-bf16's error (diagnostic)."""
import copy
import json
import os

import torch
import ttnn

os.environ.setdefault("PI0_SIGLIP_BS", "0")
from transformers import SiglipVisionConfig, SiglipVisionModel

from models.experimental.pi0_5.common.configs import SigLIPConfig
from models.experimental.pi0_5.tt.ttnn_siglip import SigLIPVisionTowerTTNN
from models.experimental.pi0_7.common.vision import interp_pos
from models.experimental.pi0_7.tests.pcc import test_pcc_siglip448_pi05tt as T


def rel(ref, x):
    return float((x - ref).norm() / ref.norm())


def main():
    size = 448
    w = T.load_vision_weights()
    w["vision_model.embeddings.position_embedding.weight"] = interp_pos(
        w["vision_model.embeddings.position_embedding.weight"], size
    )
    pix = T.images(1)
    cfg = json.load(open(f"{T.CKPT}/config.json"))["vision_config"]
    cfg["image_size"] = size
    hf = SiglipVisionModel(SiglipVisionConfig(**cfg)).eval()
    hf.load_state_dict({k.replace("vision_model.", "", 1): v for k, v in w.items()})
    hf16 = copy.deepcopy(hf).to(torch.bfloat16)
    with torch.no_grad():
        hs = hf(pix, output_hidden_states=True).hidden_states
    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        tower = SigLIPVisionTowerTTNN(
            SigLIPConfig(
                hidden_size=1152,
                intermediate_size=4304,
                num_hidden_layers=27,
                num_attention_heads=16,
                image_size=size,
                patch_size=14,
            ),
            w,
            dev,
        )
        up = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        down = lambda x, like: ttnn.to_torch(x).float().reshape(like.shape)
        print("layer | sub  | TT rel err | CPU-bf16 rel err | ratio")
        for i in (0, 4, 8, 12, 14, 16, 20, 25):
            L, L16, blk = hf.encoder.layers[i], hf16.encoder.layers[i], tower.blocks[i]
            x = hs[i]
            with torch.no_grad():
                n1 = L.layer_norm1(x)
                a = L.self_attn(n1)[0]
                x2 = x + a
                n2 = L.layer_norm2(x2)
                m = L.mlp(n2)
                c16 = {
                    "ln1": L16.layer_norm1(x.bfloat16()).float(),
                    "attn": L16.self_attn(n1.bfloat16())[0].float(),
                    "ln2": L16.layer_norm2(x2.bfloat16()).float(),
                    "mlp": L16.mlp(n2.bfloat16()).float(),
                }
            tt = {
                "ln1": down(blk._sharded_layer_norm(up(x), blk.ln1_weight, blk.ln1_bias), n1),
                "attn": down(blk.attention.forward(up(n1)), a),
                "ln2": down(blk._sharded_layer_norm(up(x2), blk.ln2_weight, blk.ln2_bias), n2),
                "mlp": down(blk.mlp.forward(up(n2)), m),
            }
            for k, ref in (("ln1", n1), ("attn", a), ("ln2", n2), ("mlp", m)):
                e, e16 = rel(ref, tt[k]), rel(ref, c16[k])
                print(f"{i:5d} | {k:4s} | {e:10.2e} | {e16:16.2e} | {e / e16:5.1f}x")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
