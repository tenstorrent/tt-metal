#!/usr/bin/env python3
"""task 1446: three numbers of a sound track (the definitions of tt-project/t1429/steps1429.py): RMS level, samples at
or over 0.999 (clipped), share of samples under 1e-4 (silent). No pass line: shown beside, not judged.
  audio1446.py NAME=PATH ...
PATH: a .npy waveform as the tree saved it (before any codec), or a clip (its sound decoded by ffmpeg to float32, so
after the clip's audio codec; the line says which). Run with python -I.
"""
import subprocess
import sys

import numpy as np

for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    try:
        if path.endswith(".npy"):
            w, kind = np.load(path, allow_pickle=False).astype(np.float32), f"npy waveform, shape {list(np.load(path, allow_pickle=False).shape)}"
        else:
            raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-i", path, "-vn", "-map", "0:a:0", "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout
            w, kind = np.frombuffer(raw, np.float32), "decoded from the clip's sound track (after its audio codec)"
        if w.size == 0:
            print(f"AUDIO {name}: no samples ({kind})")
            continue
        print(f"AUDIO {name}: RMS {float(np.sqrt(np.mean(w.astype(np.float64) ** 2))):.4f}, clipped {int((np.abs(w) >= 0.999).sum())}, "
              f"silent share {float((np.abs(w) < 1e-4).mean()):.4f}, peak {float(np.abs(w).max()):.3f}, samples {w.size} ({kind})")
    except Exception as e:  # a missing track is a row, not a stop
        print(f"AUDIO {name}: not read ({type(e).__name__}: {str(e)[:120]})")
