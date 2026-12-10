# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Render clips for one speed/quality variant and record steady-state render time.

CB_STEPS / CB_PROMPT_S select the variant (see README); VARIANT=cpu runs the original torch CPU model instead.
python -m models.demos.audio.chatterbox_vc.tests.variants OUT_DIR NAME REF.wav CLIP.wav [CLIP.wav ...]
Writes OUT_DIR/NAME/<clip>.wav and OUT_DIR/NAME/timings.json
"""

import json
import os
import statistics
import sys
import time

import soundfile as sf
import torch

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC


def main(out, name, ref, clips):
    from chatterbox.vc import ChatterboxVC

    os.makedirs(f"{out}/{name}", exist_ok=True)
    vc = ChatterboxVC.from_pretrained("cpu")
    cpu = os.environ.get("VARIANT") == "cpu"
    dev = None if cpu else ttnn.open_device(device_id=int(os.environ.get("CB_DEVICE", "0")), l1_small_size=262144, trace_region_size=1 << 30)
    res = {}
    try:
        if cpu:
            tt = None
            from chatterbox.models.s3gen import S3GEN_SR
            import librosa

            wav, _ = librosa.load(ref, sr=S3GEN_SR)
            rd = vc.s3gen.embed_ref(wav[: vc.DEC_COND_LEN], S3GEN_SR, device="cpu")
        else:
            tt = TtChatterboxVC(dev, vc)
            rd = tt.voice(ref)
            tt.warmup([256, 384, 512, 640, 768], list(range(128, 1025, 128)))
        for clip in clips:
            cname = os.path.splitext(os.path.basename(clip))[0]
            times = []
            reps = 2 if cpu else 6
            for i in range(reps):
                torch.manual_seed(0)
                t0 = time.perf_counter()
                if cpu:
                    vc.ref_dict = rd
                    with torch.inference_mode():
                        w = vc.generate(clip).squeeze(0).numpy()
                else:
                    w = tt.convert(clip, rd).squeeze(0).numpy()
                times.append(time.perf_counter() - t0)
            steady = times[1:]
            res[cname] = dict(median_s=statistics.median(steady), min_s=min(steady), seconds_out=len(w) / vc.sr,
                              stages={k: round(v * 1000) for k, v in (tt.timings.items() if tt else [])})
            sf.write(f"{out}/{name}/{cname}.wav", w, vc.sr)
            print(f"{name} {cname}: median {res[cname]['median_s']*1000:.0f} ms  out {res[cname]['seconds_out']:.1f}s", flush=True)
        json.dump(res, open(f"{out}/{name}/timings.json", "w"), indent=1)
    finally:
        if dev is not None:
            ttnn.close_device(dev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
