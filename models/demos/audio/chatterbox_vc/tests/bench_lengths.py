# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Timing across speech and reference lengths.

python -m models.demos.audio.chatterbox_vc.tests.bench_lengths REF.wav [REF2.wav ...] -- SPEECH.wav [...]
"""

import os
import sys
import time

import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC


def main(refs, clips):
    from chatterbox.vc import ChatterboxVC

    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30)
    try:
        tt = TtChatterboxVC(dev, ChatterboxVC.from_pretrained("cpu"))
        tt.warmup([384, 512, 640, 768, 896, 1024], list(range(128, 1537, 128)))
        for ref in refs:
            rd = tt.voice(ref)
            np_tok = rd["prompt_token"].shape[1]
            for clip in clips:
                for rep in range(2):
                    t0 = time.perf_counter()
                    wav = tt.convert(clip, rd)
                    dt = time.perf_counter() - t0
                    if rep == 0:
                        first = dt
                print(f"ref {ref} ({np_tok} tok) clip {clip}: out {wav.shape[1]/24000:.1f}s  first {first:.2f}s  steady {dt:.3f}s  "
                      + " ".join(f"{k} {v*1000:.0f}" for k, v in tt.timings.items()), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    i = sys.argv.index("--")
    main(sys.argv[1:i], sys.argv[i + 1 :])
