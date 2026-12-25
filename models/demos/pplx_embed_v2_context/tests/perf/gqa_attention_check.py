# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gqa_attention against torch on the q, k, v of the text layers of image calls: score range and error per layer.

    python gqa_attention_check.py [images]"""

import sys

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tests.perf import image_set
from models.demos.pplx_embed_v2_context.tt import gqa_attention as gqa
from models.demos.pplx_embed_v2_context.tt import placement


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    try:
        m = em.TtPplxContextualEmbedder(dev)
        m.model.use_trace = False
        placement.OWN_ATTN = True
        orig, state = gqa.gqa_attention, {"i": 0}

        def host(t):
            return ttnn.to_torch(t).float()

        def hook(q, k, v, lens, **kw):
            qh, kh, vh = host(q), host(k), host(v)
            b, h, s, d = qh.shape
            g = h // kh.shape[1]
            sc = qh @ kh.repeat_interleave(g, 1).transpose(-1, -2)
            for j, ln in enumerate(lens):
                sc[j, :, :, ln:] = -torch.inf
            ref = (torch.softmax(sc, -1) @ vh.repeat_interleave(g, 1)).permute(0, 2, 1, 3).reshape(b, s, h * d)
            good = sc[0, :, : lens[0], : lens[0]]
            msg = f"range {good.min():.1f} .. {good.max():.1f}, row max >= {good.amax(-1).min():.1f}"
            for sf, vf, gain in [("lofi", "lofi", x) for x in (1.0, 1.005, 1.01, 1.015, 1.02)] + [
                ("hifi2", "hifi2", x) for x in (1.0, 1.005)
            ]:
                gqa.SCORE_GAIN[sf] = gain
                o = orig(q, k, v, lens, **{**kw, "score_fid": sf, "value_fid": vf})
                x, r = host(o).reshape(b, s, h * d)[0, : lens[0]].double(), ref[0, : lens[0]].double()
                fit = (x * r).sum() / (x * x).sum()  # the output gain with the smallest error
                msg += f" | {sf}/{vf} x{gain} rel {(x - r).norm() / r.norm():.4f}, {(fit * x - r).norm() / r.norm():.4f} at {fit:.4f}"
                ttnn.deallocate(o)
            gqa.SCORE_GAIN["hifi2"] = 1.0
            print(f"GQA image {state['im']} layer {state['i']}: {msg}", flush=True)
            state["i"] += 1
            return orig(q, k, v, lens, **{**kw, "score_fid": "hifi2", "value_fid": "hifi2"})

        gqa.gqa_attention = hook
        for i, im in enumerate(list(image_set.image_set("dev").values())[:n]):
            state.update(i=0, im=i)
            m.run_features(m.inputs.prepare_images([im], chunks=8, min_pixels=16384, max_pixels=1800000), "image")
    finally:
        ttnn.close_device(dev)


main()
