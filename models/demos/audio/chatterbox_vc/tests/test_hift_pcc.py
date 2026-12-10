# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device HiFT decode vs torch on the same mel and source.  python -m ...tests.test_hift_pcc /work/ref_out.pt"""

import os
import sys
import time

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.hift import TtHiFT


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main(path):
    from chatterbox.vc import ChatterboxVC

    m = ChatterboxVC.from_pretrained("cpu")
    h = m.s3gen.mel2wav.eval()
    mel = torch.load(path)["mel"].float()
    with torch.inference_mode():
        f0 = h.f0_predictor(mel)
        s = h.m_source(h.f0_upsamp(f0[:, None]).transpose(1, 2))[0].transpose(1, 2)
        re, im = h._stft(s.squeeze(1))
        s_stft = torch.cat([re, im], dim=1)  # [1,18,Ts]
        cap = {}
        h.conv_post.register_forward_hook(lambda mod, i, o: cap.__setitem__("o", o.clone()))
        ref_wav = h.decode(x=mel, s=s)
    ref = cap["o"]  # [1,18,Ts]
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 29)
    try:
        tt = TtHiFT(dev, h)
        up = lambda a: ttnn.from_torch(a.transpose(1, 2)[:, None].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
        md, sd = up(mel), up(s_stft)
        for rep in range(3):
            t0 = time.perf_counter()
            y = tt.decode(md, sd)
            out = ttnn.to_torch(y)[0, 0].t().float()[None]
            dt = time.perf_counter() - t0
            print(f"rep {rep}: {dt*1000:.0f} ms  conv_post pcc {pcc(out, ref):.5f}")
        with torch.inference_mode():
            mag = torch.exp(out[:, :9]); ph = torch.sin(out[:, 9:])
            wav = torch.clamp(h._istft(mag, ph), -0.99, 0.99)
        err = wav - ref_wav
        print("audio SNR dB", (10 * torch.log10((ref_wav**2).mean() / (err**2).mean())).item(), "pcc", pcc(wav, ref_wav))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1])
