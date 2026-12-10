# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Full device vocoder (bucketed, traced) vs torch HiFT on the same mel, at two lengths.
python -m models.demos.audio.chatterbox_vc.tests.test_hift_e2e /work/ref_out.pt"""

import os
import sys

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.hift import TtHiFTVocoder


def main(path):
    from chatterbox.vc import ChatterboxVC

    m = ChatterboxVC.from_pretrained("cpu")
    h = m.s3gen.mel2wav.eval()
    mel0 = torch.load(path)["mel"].float()
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30)
    try:
        voc = TtHiFTVocoder(dev, h)
        for frames in (500, 333, 120):
            mel = mel0[:, :, :frames]
            for rep in range(3):
                wav = voc(mel)
                p = voc.prof
            torch.manual_seed(1)
            with torch.inference_mode():
                ref, _ = h.inference(mel, torch.zeros(1, 1, 0))
            # waveforms differ by the random source noise; compare spectral envelope via log-mel distance
            def lm(x):
                return torch.log10(torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs() ** 2 + 1e-8)
            d = (lm(wav) - lm(ref)).abs().mean().item()
            print(f"frames {frames}: out {tuple(wav.shape)} ref {tuple(ref.shape)}  log-spec dist {d:.3f}  "
                  + " ".join(f"{k} {v*1000:.0f}" for k, v in p.items()))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1])
