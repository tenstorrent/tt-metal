# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t960: served-export loudness of the 10 s Sol default against dense, on the clips of task 933's job 018
(/home/smarton/fasth3/data/t933/out/default10/clips: same job, kind and seed), measured as task 863 did
(tt-project/t863/export863.py: sulphur's lift and limiter, AAC, then LUFS of the mp4). CPU only.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t960/loud960.py
Writes /home/smarton/fasth3/data/t960/audio/loud960.json and prints one line per pair.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t863")]
import export863  # noqa: E402

CLIPS = Path("/home/smarton/fasth3/data/t933/out/default10/clips")
OUT = Path("/home/smarton/fasth3/data/t960/audio")
PAIRS = [("10t", 0, "07_dense.10t.s0", "02_def.10t.s0"), ("10t", 1, "08_dense.10t.s1", "03_def.10t.s1"),
         ("10i", 0, "09_dense.10i.s0", "04_def.10i.s0"), ("10i", 1, "10_dense.10i.s1", "05_def.10i.s1")]
KEEP = ("lufs", "lra", "crest_db", "peak", "clipped", "lift_db", "lift_at_bound", "raw_level", "events")

export863.OUT, export863.SHEET = OUT, OUT / "sheet"
(OUT / "export").mkdir(parents=True, exist_ok=True)
(OUT / "sheet" / "mp4").mkdir(parents=True, exist_ok=True)
mod, source = export863.served_module()
rows = []
for kind, seed, dense, default in PAIRS:
    m = {arm: export863.export(f"{arm}_{kind}_s{seed}", str(CLIPS / stem), mod) for arm, stem in (("dense", dense), ("def", default))}
    row = dict(kind=kind, seed=seed, d_lufs=m["def"]["lufs"] - m["dense"]["lufs"], **{arm: {k: m[arm].get(k) for k in KEEP} for arm in m})
    rows.append(row)
    print(f"{kind} s{seed}: dense {m['dense']['lufs']:.2f} LUFS, default {m['def']['lufs']:.2f} LUFS, default minus dense {row['d_lufs']:+.2f} LU; "
          f"range {m['dense']['lra']:.1f} / {m['def']['lra']:.1f} LU; crest {m['dense']['crest_db']:.1f} / {m['def']['crest_db']:.1f} dB; "
          f"lift {m['dense']['lift_db']:.1f} / {m['def']['lift_db']:.1f} dB", flush=True)
d = [r["d_lufs"] for r in rows]
print(f"mean default minus dense {sum(d) / len(d):+.2f} LU over {len(d)} pairs (worst {min(d):+.2f})")
(OUT / "loud960.json").write_text(json.dumps(dict(source=source, rows=rows), indent=1))
