# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Runs the pipeline on a 1x1 submesh of a mesh (as inside a worker that already holds one).
TT_VISIBLE_DEVICES=1,2 python -m models.demos.audio.chatterbox_vc.tests.mesh_demo speech.wav reference.wav out.wav"""

import sys
import os
import time

import soundfile as sf

import ttnn
from models.demos.audio.chatterbox_vc.tt.vc import TtChatterboxVC


def main(speech, ref, out, reps=4):
    from chatterbox.vc import ChatterboxVC

    parent = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=int(os.environ.get("L1_SMALL", 262144)), trace_region_size=int(os.environ.get("TRACE_MB", 1024)) << 20)
    try:
        sub = parent.create_submesh(ttnn.MeshShape(1, 1))
        print("submesh", sub, flush=True)
        vc = TtChatterboxVC(sub, ChatterboxVC.from_pretrained("cpu"))
        rd = vc.voice(ref)
        t0 = time.perf_counter()
        vc.warmup([384, 512], list(range(128, 769, 128)))
        print(f"warmup {time.perf_counter() - t0:.0f}s", flush=True)
        for i in range(reps):
            wav = vc.convert(speech, rd)
            print(f"rep {i}: " + " ".join(f"{k} {v*1000:.0f}" for k, v in vc.timings.items()), "ms", flush=True)
        sf.write(out, wav.squeeze(0).numpy(), vc.vc.sr)
    finally:
        ttnn.close_mesh_device(parent)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
