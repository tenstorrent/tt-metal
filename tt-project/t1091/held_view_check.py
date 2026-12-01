#!/usr/bin/env python3
"""t1091: a run a consumer keeps (no copy) is not overwritten by the next decodes, pool on or off."""
import hashlib

import numpy as np

from models.tt_dit.models.vae.minimax_h3.temporal_minimax_h3 import StreamingClipAssembly
from models.tt_dit.utils import host_buffers

shape = (28, 1152, 1344)
rng = np.random.default_rng(7)
kept = []


def decode(seed):
    stream = StreamingClipAssembly(
        6, chunk_num_frames=20, frame_pre_padding=3, token_drop=3, frame_overlap=5, trim=0,
        on_frames=lambda frames: kept.append((frames, hashlib.sha256(frames).hexdigest())),
    )
    for k in range(6):
        canvas = host_buffers.empty_uint8(shape)
        canvas[:] = rng.integers(0, 256, size=(1, 1152, 1344), dtype=np.uint8) + np.uint8(seed + k)
        stream.add(canvas)
    out = stream.result()
    stream.close()
    return id(out.base if out.base is not None else out)


bases = [decode(s) for s in range(4)]
ok = all(hashlib.sha256(frames).hexdigest() == digest for frames, digest in kept)
print("runs held", len(kept), "output buffers used", len(set(bases)), "all held runs unchanged", ok)
raise SystemExit(0 if ok and len(set(bases)) == 4 else 1)
