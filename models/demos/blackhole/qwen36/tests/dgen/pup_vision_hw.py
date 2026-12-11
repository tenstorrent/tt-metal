# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The Qwen3.5 PUP media module (vision/media.py) on a chip vs HF, over the harness's golden image requests.

Per request (gold ``<name>.pt``: the request's image bytes, HF AutoProcessor's pixel_values and grid):
  gold     the golden's own pixels (the HF reference dumps' input) through the module's encode on the chip (the stored
           value the prefill runner reads) vs the HF fp32 vision tower on them, PCC per image. These rows go to
           ``<out>/<name>_vision.pt`` ({grid, rows}, the harness's ``--vision`` input): the prefill harness splices
           them and compares the published KV / GDN state against the HF reference.
  served   the request's image bytes through prepare (FLUX 3 reference policy, JPEG q92 included, + HF's processor):
           the grid vs the golden's, and encode vs the HF tower on those pixels.

Usage: python pup_vision_hw.py --gold DIR --names i2i1_0,i2i_1mp,i2i10 --out DIR   (HF_MODEL = the PUP checkpoint)
"""

import argparse
import io
import json
import os

import numpy as np
import torch
from loguru import logger
from PIL import Image


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--names", default="i2i1_0,i2i_1mp,i2i10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default=None, help="the weights' dtype; default by --precision")
    ap.add_argument("--precision", default="high", choices=["high", "stock"])
    ap.add_argument("--mesh-cols", type=int, default=1, help="a (1, N) mesh; N > 1 opens it with a 1-D ring fabric")
    a = ap.parse_args()

    import ttnn
    from models.demos.blackhole.qwen36.vision import format as media_format
    from models.demos.blackhole.qwen36.vision import media as qm

    ckpt = os.environ["HF_MODEL"]
    m = qm.Qwen35Media(json.load(open(os.path.join(ckpt, "config.json"))))
    os.makedirs(a.out, exist_ok=True)
    visual = qm.load_visual(ckpt)
    if a.mesh_cols > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, a.mesh_cols), **m.device_params)
    results = {}

    def encode_vs_hf(items):
        """The module's encode (stored value -> rows) and the HF fp32 tower on the same pixels, per image."""
        rows, pccs = [], []
        for it in items:
            slot = bytearray(m.stored_nbytes(it))
            m.encode([it], [memoryview(slot)])
            header, r = media_format.parse(memoryview(slot))
            assert header.grid_thw == it.grid_thw and header.n_refs == it.n_refs, (header, it.grid_thw)
            tt = torch.from_numpy(r.copy().view(np.int16)).view(torch.bfloat16)
            with torch.no_grad():
                o = visual(qm.pixel_values(it.patches), grid_thw=torch.tensor([it.grid_thw]))
            hf = o.pooler_output if hasattr(o, "pooler_output") else o[0]
            pccs.append(_pcc(tt.float(), hf.float()))
            rows.append(tt)
        return torch.cat(rows), pccs

    try:
        m.load(mesh, ckpt, "image", {"precision": a.precision, **({"dtype": a.dtype} if a.dtype else {})})
        for name in a.names.split(","):
            gold = torch.load(os.path.join(a.gold, f"{name}.pt"), weights_only=False)
            n = len(gold["images"])
            # (1) the gold request's own pixels (HF AutoProcessor's, the reference dumps' input) through the module's
            # encode: the rows the prefill harness splices (--vision) to compare against the HF reference state
            sizes = [int(t * h * w) for t, h, w in gold["grid"].tolist()]
            patches = np.split(qm.unpatchify_pixel_values(gold["pix"]), np.cumsum(sizes)[:-1])
            assert torch.equal(torch.cat([qm.pixel_values(p) for p in patches]), gold["pix"].float())
            gitems = [
                qm.Qwen35Image(p, int(h), int(w), qm.cap_bucket(n))
                for p, (_, h, w) in zip(patches, gold["grid"].tolist())
            ]
            rows, pcc_gold = encode_vs_hf(gitems)
            torch.save({"grid": gold["grid"], "rows": rows}, os.path.join(a.out, f"{name}_vision.pt"))
            # (2) the serving path: the request's image bytes through prepare (reference policy + HF processor)
            rgb = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in gold["images"]]
            pitems = [m.prepare("image", x, n_images=n) for x in rgb]
            _, pcc_served = encode_vs_hf(pitems)
            results[name] = dict(
                images=n,
                grid=gold["grid"].tolist()[:3],
                served_grid_eq_gold=[m.grid(it) for it in pitems] == [tuple(g) for g in gold["grid"].tolist()],
                gold_pixels_pcc_min=min(pcc_gold),
                gold_pixels_pcc=pcc_gold,
                served_pcc_min=min(pcc_served),
                served_pcc=pcc_served,
            )
            logger.info(f"VISION {name}: {results[name]}")
    finally:
        m.close()
        ttnn.close_mesh_device(mesh)
        if a.mesh_cols > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    json.dump(results, open(os.path.join(a.out, "vision_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
