# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Convert clips with the torch CPU model and the device pipeline, same reference voice, for A/B listening / ASR.

python -m models.demos.audio.chatterbox_vc.tests.compare OUT_DIR REF.wav CLIP.wav [CLIP.wav ...]
"""

import os
import sys
import time

import soundfile as sf
import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC


def main(out, ref, clips):
    from chatterbox.vc import ChatterboxVC

    os.makedirs(out, exist_ok=True)
    dev = ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30)
    try:
        vc = ChatterboxVC.from_pretrained("cpu")
        tt = TtChatterboxVC(dev, vc)
        rd = tt.voice(ref)
        tt.warmup([384, 512, 640, 768], list(range(128, 1537, 128)))
        for clip in clips:
            name = os.path.splitext(os.path.basename(clip))[0]
            for seed in (0, 1):
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    vc.ref_dict = rd
                    cpu = vc.generate(clip)
                t_cpu = time.perf_counter() - t0
                sf.write(f"{out}/cpu_{name}_s{seed}.wav", cpu.squeeze(0).numpy(), vc.sr)
                torch.manual_seed(seed)
                for rep in range(2):  # first call of a new bucket compiles
                    t0 = time.perf_counter()
                    wav = tt.convert(clip, rd)
                    t_tt = time.perf_counter() - t0
                sf.write(f"{out}/tt_{name}_s{seed}.wav", wav.squeeze(0).numpy(), vc.sr)
                print(f"{name} seed {seed}: cpu {t_cpu:.2f}s  tt {t_tt:.3f}s  " +
                      " ".join(f"{k} {v*1000:.0f}" for k, v in tt.timings.items()), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
