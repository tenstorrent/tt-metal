# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""PCC of the ttnn conformer encoder (+proj) vs torch.  python -m models.demos.audio.chatterbox_vc.tests.test_encoder_pcc /work/ref_out.pt"""

import os
import sys
import time

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.encoder import TtUpsampleEncoder


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main(path, t_in=512):
    from chatterbox.vc import ChatterboxVC

    fl = ChatterboxVC.from_pretrained("cpu").s3gen.flow.eval()
    d = torch.load(path)
    tok, rd = d["tok"], d["rd"]
    token = torch.cat([rd["prompt_token"], tok], dim=1)
    n = token.shape[1]
    with torch.inference_mode():
        emb = fl.input_embedding(token.long())  # mask is all ones for batch 1
        h, _ = fl.encoder(emb, torch.tensor([n]))
        ref = fl.encoder_proj(h)  # [1, 2n, 80]
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), trace_region_size=400 << 20)
    try:
        enc = TtUpsampleEncoder(dev, fl.encoder, fl.encoder_proj, t_in)
        enc.set_length(n)
        x = torch.zeros(1, 1, t_in, 512)
        x[0, 0, :n] = emb[0]
        xd = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        for rep in range(3):
            t0 = time.perf_counter()
            y = ttnn.to_torch(enc.forward(xd))
            dt = time.perf_counter() - t0
            got = y[0, 0, : 2 * n].float()
            print(f"rep {rep}: pcc {pcc(got, ref[0]):.5f} max|d| {(got - ref[0]).abs().max():.3f}  {dt*1000:.0f} ms")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 512)
