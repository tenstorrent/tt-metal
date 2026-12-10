# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Token -> mel on device vs the torch reference, on the same tokens, reference voice and noise.

python -m models.demos.audio.chatterbox_vc.tests.test_flow_e2e /work/ref_out.pt
"""

import os
import sys
import time

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.flow import TtFlow


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main(path):
    from chatterbox.vc import ChatterboxVC

    m = ChatterboxVC.from_pretrained("cpu")
    d = torch.load(path)
    tok, rd, ref_mel = d["tok"], d["rd"], None
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), trace_region_size=400 << 20)
    try:
        f = TtFlow(dev, m.s3gen)
        torch.manual_seed(0)
        t_total = 2 * (tok.shape[1] + rd["prompt_token"].shape[1])
        noise = torch.randn(1, 80, t_total)
        with torch.inference_mode():
            torch.manual_seed(0)
            ref = m.s3gen.flow_inference(tok, ref_dict=rd, finalize=True)
        for rep in range(3):
            t0 = time.perf_counter()
            mel = f.inference(tok, rd, noise=noise)
            dt = time.perf_counter() - t0
            print(f"rep {rep}: {dt*1000:.0f} ms  mel {tuple(mel.shape)}  pcc vs cpu {pcc(mel, ref):.5f}  max|d| {(mel-ref).abs().max():.3f}  {({k: round(v*1000) for k, v in f.prof.items()})}")
        torch.save(dict(mel=mel), "/work/tt_mel.pt")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1])
