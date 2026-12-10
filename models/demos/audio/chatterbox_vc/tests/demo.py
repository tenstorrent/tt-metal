# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""python -m models.demos.audio.chatterbox_vc.tests.demo speech.wav reference.wav out.wav [reps]"""

import os
import sys

import soundfile as sf
import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC


def main(speech, ref, out, reps=3):
    from chatterbox.vc import ChatterboxVC

    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30)
    try:
        vc = TtChatterboxVC(dev, ChatterboxVC.from_pretrained("cpu"))
        rd = vc.voice(ref)
        for i in range(reps):
            wav = vc.convert(speech, rd)
            print(f"rep {i}: " + "  ".join(f"{k} {v*1000:.0f}" for k, v in vc.timings.items()), "ms")
        sf.write(out, wav.squeeze(0).numpy(), vc.vc.sr)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 3)
