"""First read of speaker similarity on the project host: whole clip and loud span, no speech recognition.

python -I first1952.py <t1735 dir with measure1735.py> <set dir> <ecapa dir> <work dir> <out.jsonl> <dir with audio-*.npy>...

Same loader, resampling and ECAPA call as measure1735.py (imported, not copied). The loud span is the stretch from
the first to the last 50 ms frame within 30 dB of the clip's loudest frame: a stand-in for measure1735's spoken
span, which needs whisper. Sound rows as extra1946.py (peak, clipping share, loudness, noise floor).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
import measure1735 as m  # noqa: E402

setdir, ecapa, work, dst = sys.argv[2:6]
spk = m.Speaker(ecapa, work)
spk.torch.set_num_threads(4)
man = json.loads((Path(setdir) / "manifest.json").read_text())
# the reference sample of each voice only (the set on this host holds no "more" samples)
R = {v: {"ref": {"emb": spk.emb(m._wav(Path(setdir) / d["ref"]["wav16k"]))}} for v, d in man["voices"].items()}
db = lambda v: round(float(20 * np.log10(v + 1e-9)), 1)  # noqa: E731
with open(dst, "w") as f:
    for d in sys.argv[6:]:
        for p in sorted(Path(d).glob("audio-*.npy")):
            x = m._npy(p)
            n = m.RATE // 20
            r = np.sqrt((x[: x.size // n * n].reshape(-1, n) ** 2).mean(axis=1)) + 1e-9
            loud = np.flatnonzero(r >= r.max() * 10 ** (-30 / 20))
            t0, t1 = int(loud[0]) * n, (int(loud[-1]) + 1) * n
            whole, span = spk.emb(x), spk.emb(x[t0:t1])
            row = {
                "name": p.stem[len("audio-") :],
                "label": Path(d).parent.name,
                "dur_s": round(x.size / m.RATE, 3),
                "sB_whole": m.cos(R["B"]["ref"]["emb"], whole),
                "sA_whole": m.cos(R["A"]["ref"]["emb"], whole),
                "span": [round(t0 / m.RATE, 2), round(t1 / m.RATE, 2)],
                "sB_span": None if span is None else m.cos(R["B"]["ref"]["emb"], span),
                "sA_span": None if span is None else m.cos(R["A"]["ref"]["emb"], span),
                "peak": round(float(np.abs(x).max()), 4),
                "clip_share": float((np.abs(x) >= 0.999).mean()),
                "rms_dbfs": db(np.sqrt((x**2).mean())),
                "floor_dbfs": db(np.percentile(r, 5)),
            }
            f.write(json.dumps(row) + "\n")
            print("FIRST", json.dumps(row), flush=True)
print("FIRST_DONE")
