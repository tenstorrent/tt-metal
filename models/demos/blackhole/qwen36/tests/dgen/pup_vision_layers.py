# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Debug: main's vision tower (tt/vision/model.py) block by block vs the HF fp32 tower on one gold image, one chip.
Prints the PCC of each block output (valid rows) and of the merger output.

Usage: python pup_vision_layers.py --gold DIR --name i2i10 --image 7   (HF_MODEL = the PUP checkpoint)
"""

import argparse
import os

import numpy as np
import torch


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--name", default="i2i10")
    ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--precision", default="high", choices=["high", "stock"])
    a = ap.parse_args()

    import ttnn
    from models.demos.blackhole.qwen36.tt.vision.model import DropInVisionTransformer
    from models.demos.blackhole.qwen36.tt.vision.vision_model_config import VisionModelArgs
    from models.demos.blackhole.qwen36.vision import media as qm

    ckpt = os.environ["HF_MODEL"]
    gold = torch.load(os.path.join(a.gold, f"{a.name}.pt"), weights_only=False)
    sizes = [int(t * h * w) for t, h, w in gold["grid"].tolist()]
    patches = np.split(qm.unpatchify_pixel_values(gold["pix"]), np.cumsum(sizes)[:-1])[a.image]
    grid = gold["grid"][a.image : a.image + 1].long()
    pix = qm.pixel_values(patches)
    n = pix.shape[0]

    visual = qm.load_visual(ckpt)
    hf_blocks = []
    hooks = [
        b.register_forward_hook(lambda m, i, o: hf_blocks.append(o[0] if isinstance(o, tuple) else o))
        for b in visual.blocks
    ]
    with torch.no_grad():
        o = visual(pix, grid_thw=grid)
    hf_out = o.pooler_output if hasattr(o, "pooler_output") else o[0]
    for h in hooks:
        h.remove()

    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
    try:
        high = a.precision == "high"
        args = VisionModelArgs(mesh, max_batch_size=1, max_seq_len=4096, high_precision=high)
        tower = DropInVisionTransformer(visual, args, dtype=ttnn.bfloat16 if high else ttnn.bfloat8_b)
        tt_blocks = []
        for blk in tower.tt_model.blocks:
            fwd = blk.forward

            def wrapped(x, *aa, _fwd=fwd, **kk):
                y = _fwd(x, *aa, **kk)
                tt_blocks.append(ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=3)).float())
                return y

            blk.forward = wrapped
            blk.__call__ = wrapped
        rows = tower.forward(pix, grid, host_trim=True, to_host=True)
    finally:
        ttnn.close_mesh_device(mesh)

    print(f"BLOCKS tt={len(tt_blocks)} hf={len(hf_blocks)} patches={n} grid={grid.tolist()}")
    for i, (t, h) in enumerate(zip(tt_blocks, hf_blocks)):
        t = t.reshape(-1, t.shape[-1])[:n, : h.shape[-1]]
        print(
            f"LAYER {i:2d} pcc={_pcc(t, h.reshape(n, -1)):.5f} hf_absmax={h.abs().max():.1f} tt_absmax={t.abs().max():.1f}"
        )
    print(f"MERGER pcc={_pcc(rows.float(), hf_out.float()):.5f}")


if __name__ == "__main__":
    main()
