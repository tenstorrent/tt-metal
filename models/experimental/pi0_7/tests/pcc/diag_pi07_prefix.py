# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where does the TT Gemma3 prefix drift? Feeds the reference prefix embeddings (no vision error) and reports, per layer,
the chained hidden-state PCC and the isolated one-layer PCC (reference input -> TT layer).

    PI07_WDTYPE=bf8|bf16 python models/experimental/pi0_7/tests/pcc/diag_pi07_prefix.py
"""
import os

import torch
import ttnn

from models.experimental.pi0_7.reference.inputs import example_inputs
from models.experimental.pi0_7.reference.torch_pi07 import (
    Pi07Config,
    Pi07Reference,
    init_pi07_heads,
    load_gemma3_weights,
)
from models.experimental.pi0_7.tt.ttnn_pi07 import TtPi07

CKPT = os.environ.get("HF_MODEL", "/home/user/hf_models/gemma-3-4b-it")


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


def main():
    cfg = Pi07Config()
    w = {**load_gemma3_weights(CKPT), **init_pi07_heads(cfg)}
    ref = Pi07Reference(cfg, w)
    images, tokens, mask, state, noise = example_inputs(cfg, CKPT)
    with torch.no_grad():
        emb, pad, ar = ref.embed_prefix(images, tokens, mask, state)
        pos = torch.cumsum(pad.long(), 1) - 1
        from models.experimental.pi0_7.reference.torch_pi07 import make_att_2d, window_mask

        att = make_att_2d(pad, ar)
        masks = (att & window_mask(pos, pos, cfg.sliding_window), att)
        ropes = ref._ropes(pos)
        hs, rkv = [emb], []
        for i in range(cfg.depth):
            h, kv = ref.backbone_layer(hs[-1], i, ropes, masks)
            hs.append(h)
            rkv.append(kv)
    valid = pad[0]

    wd = ttnn.bfloat16 if os.environ.get("PI07_WDTYPE", "bf8") == "bf16" else ttnn.bfloat8_b
    dev = ttnn.open_device(device_id=0, l1_small_size=24576)
    tt = TtPi07(dev, cfg, w, w_dtype=wd)
    inp = tt.prepare_inputs(images, tokens, mask, state, noise)

    def up(x):
        return ttnn.from_torch(x[:, None].to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    def tt_layer(x, i):
        L = tt.lm[i]
        rope = inp["prefix_rope"][cfg.is_global(i)]
        a, kv = tt._attention(tt._norm(x, L["in_norm"]), L, rope, inp["prefix_mask"])
        x = ttnn.add(x, tt._norm(a, L["post_attn"]))
        m = tt._mlp(tt._norm(x, L["pre_ffw"]), L)
        return ttnn.add(x, tt._norm(m, L["post_ffw"])), kv

    x = up(emb) if os.environ.get("PI07_DIAG_TT_EMB") != "1" else tt.embed_prefix(inp)
    print(f"weights {os.environ.get('PI07_WDTYPE', 'bf8')}")
    print("layer  chained  isolated  K_chain  V_chain  ref|max|  ref rms")
    for i in range(cfg.depth):
        x, kv = tt_layer(x, i)
        iso, _ = tt_layer(up(hs[i]), i)
        kc = pcc(ttnn.to_torch(kv[0]).float()[..., valid, :], rkv[i][0][..., valid, :])
        vc = pcc(ttnn.to_torch(kv[1]).float()[..., valid, :], rkv[i][1][..., valid, :])
        r = hs[i + 1][0][valid]
        c = pcc(ttnn.to_torch(x).float()[0, 0][valid], r)
        s = pcc(ttnn.to_torch(iso).float()[0, 0][valid], r)
        print(f"{i:5d}  {c:.5f}  {s:.5f}  {kc:.5f}  {vc:.5f}  {r.abs().max():9.1f}  {r.pow(2).mean().sqrt():8.1f}")
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
