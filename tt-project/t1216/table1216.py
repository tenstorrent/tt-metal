"""table1216.py <result folder>: TABLE.txt of task #1216 from d-rows.json (dstat1216.py) and flicker.json (look1216.py)."""
import json
import sys
from pathlib import Path

res = Path(sys.argv[1])
d = json.loads((res / "d-rows.json").read_text())
fl = {r["clip"]: r for r in json.loads((res / "flicker.json").read_text())} if (res / "flicker.json").exists() else {}
lx = d["lightx2v_chat"]
t = ["HyperFlow 8 on base H3, 8-clip start-frame chain on blx04 (task #1216). D = detail of a frame as a share of the",
     "start picture's (variance of the 4-neighbour Laplacian at 672x384). Served = the clip as a client gets it (frame-0",
     "pin, x264 veryfast crf 17); lossless = the frames as rendered. Flicker = static flicker on lossless frames 24..242",
     "(grey levels). LightX2V = the chat's 8-clip chain of LightX2V as served (start of next clip: frame 240 there, 242 here).",
     "",
     "clip seed | D served: last  f120 | D lossless: last | LightX2V D last | flicker: sign text  leaves | mean luma"]
for r in d["rows"]:
    k, s, f = r["clip"], r.get("served"), fl.get(r["clip"])
    last = str(r["frames"] - 1)
    t.append(f"{k:>4} {r['seed']!s:>4} | " + (f"{s[last]:14.2f} {s['120']:5.2f}" if s else " " * 15 + "    -")
             + f" | {r['lossless'][last]:16.2f} | {lx[k - 1]:15.2f} | "
             + (f"{f['static']['sign text']:18.2f} {f['static']['leaves']:7.2f} | {f['mean_luma']:9.2f}" if f else "-"))
sv = d["D_served_last"]
t += ["", "D served (last frame): " + " ".join(f"{x:.2f}" for x in sv), "LightX2V, same chain:   " + " ".join(f"{x:.2f}" for x in lx)]
for label in ("served", "lossless"):
    if f"verdict_1_4_{label}" in d:
        t.append(f"RULE.txt over clips 1..4 on the {label} frames: '{d[f'verdict_1_4_{label}']}' (slope over the clips read {d[f'slope_{label}']:+.3f} per clip)")
if len(sv) >= 4:
    t.append(f"D_4/D_1 = {sv[3] / sv[0]:.2f} (LightX2V {lx[3] / lx[0]:.2f})" + (f"; D_8/D_1 = {sv[7] / sv[0]:.2f} (LightX2V {lx[7] / lx[0]:.2f})" if len(sv) >= 8 else ""))
(res / "TABLE.txt").write_text("\n".join(t) + "\n")
print("\n".join(t))
