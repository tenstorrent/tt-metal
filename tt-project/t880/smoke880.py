"""t880: read the smoke of the default (chain880d.sh): the times of each gen, and the served audio of each
default/off pair measured as task 863 did (tt-project/t863/export863.py, its verdict rule).

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t880/smoke880.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t863")]
import export863  # noqa: E402

DATA = Path("/home/smarton/fasth3/data/t880")
PAIRS = {"default": [158], "short": [124, 107]}  # plan -> lengths with both arms written

lines = []
for plan, lengths in PAIRS.items():
    f = DATA / "out" / plan / "results.jsonl"
    if not f.exists():
        lines.append(f"{plan}: no results")
        continue
    for r in map(json.loads, f.read_text().splitlines()):
        st = r["step_s"]
        lines.append(f"{plan} {r['tag']:15s} wall {r['wall_s']:6.2f} s, forwards {sum(st):6.2f} s, forwards 2-3 "
                     f"{np.mean(st[1:3]) * 1e3:5.0f} ms, 4-8 {np.mean(st[3:]) * 1e3:5.0f} ms, job {r.get('job')}")
    if not (DATA / "out" / plan / "done").exists():
        lines.append(f"{plan}: not done, no audio")
        continue
    for n in lengths:
        export863.OUT = DATA / "audio" / f"{plan}-f{n}"
        export863.SHEET, export863.CLIPS, export863.ARMS = export863.OUT / "sheet", DATA / "out" / plan / f"f{n}", ["dense", "preset"]
        export863.main()
        a = json.loads((export863.OUT / "audio863.json").read_text())
        rows = {r["id"]: r for r in a["rows"]}
        lines.append(f"{plan} f{n} dense seed spread: {a['spread']['lufs']:.2f} LU, range {a['spread']['lra']:.1f}, crest {a['spread']['crest_db']:.1f}")
        for key, x in a["exp"].items():
            r = rows.get(key)
            lines.append(f"{plan} f{n} {key}: raw {a['raw'][key]['lufs']:.1f} LUFS, served {x['lufs']:.1f}, range {x['lra']:.1f}, crest "
                         f"{x['crest_db']:.1f}, clipped {x['clipped'] * 100:.3f}%"
                         + (f", against dense {r['exp_d']:+.1f} / {r['lra_d']:+.1f} / {r['crest_d']:+.1f}: {r['verdict']}" if r else ""))
(DATA / "smoke.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
