#!/usr/bin/env python3
"""same_speaker1894.py (task 1894): are vr7's two speakers the two of FastH3's own voice set (task 1735)?
  prep <rows dir of prep1894.py> <FastH3 recordings dir> <out rows dir>   pair files for rows1886.py's `ecapa` step
Run with the ECAPA venv's python -I. CPU only."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rows1886", HERE.parent / "t1886" / "rows1886.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
rows, rec, out = (Path(a) for a in sys.argv[2:5])
(out / "snd").mkdir(parents=True, exist_ok=True)
for ours in ("voiceA-ref", "voiceB-ref"):
    x, rate = m.load_sound(rec / (ours + ".wav"), None)
    st = m.sound_stats(x, rate)
    np.save(out / "snd" / (ours + ".npy"), m.to16k(x, rate))
    for theirs in ("male0", "female0", "female6"):
        np.save(out / "snd" / ("ref-%s.npy" % theirs), np.load(rows / "snd" / ("ref-%s.npy" % theirs)))
        key = "%s~%s" % (ours, theirs)
        (out / ("pair-%s.json" % key)).write_text(json.dumps({"key": key, "after": {
            "snd16k": "snd/%s.npy" % ours, "ref16k": "snd/ref-%s.npy" % theirs, "sound": st, "voice_ref": theirs}}))
print("pairs", len(list(out.glob("pair-*.json"))))
