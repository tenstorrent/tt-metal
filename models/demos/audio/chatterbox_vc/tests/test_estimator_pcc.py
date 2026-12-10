# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""PCC of the ttnn flow estimator against the torch ConditionalDecoder, on inputs captured from a real VC run.

Run on a device host:  python -m models.demos.audio.chatterbox_vc.tests.test_estimator_pcc /work/est_io.pt
"""

import os
import sys
import time

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.estimator import TtCfmEstimator


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def build_input(inp, t_pad):
    x, mu, spks, cond = inp["x"], inp["mu"], inp["spks"], inp["cond"]
    b, _, t = x.shape
    spk = spks[:, :, None].expand(b, spks.shape[1], t)
    cat = torch.cat([x, mu, spk, cond], dim=1).transpose(1, 2)  # [B, T, 320]
    out = torch.zeros(b, 1, t_pad, cat.shape[-1])
    out[:, 0, :t] = cat
    return out


def main(path, t_pad=1024):
    from chatterbox.vc import ChatterboxVC

    est = ChatterboxVC.from_pretrained("cpu").s3gen.flow.decoder.estimator.eval()
    rec = torch.load(path)["rec"]
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), trace_region_size=400 << 20)
    try:
        tt = TtCfmEstimator(dev, est, t_pad)
        t_real = rec[0]["inp"]["x"].shape[-1]
        tt.set_length(t_real)
        ts = [r["inp"]["t"][0].item() for r in rec]
        temb = tt.time_embeddings(ts)
        for i, r in enumerate(rec):
            xin = ttnn.from_torch(build_input(r["inp"], t_pad), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            for rep in range(2 if i == 0 else 1):
                t0 = time.perf_counter()
                y = tt.forward(xin, temb[i])
                yt = ttnn.to_torch(y)
                dt = time.perf_counter() - t0
            got = yt[:, 0, :t_real, :].transpose(1, 2).float()
            print(f"step {i}: pcc {pcc(got, r['out']):.5f}  max|d| {(got - r['out']).abs().max():.4f}  {dt*1000:.0f} ms")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1024)
