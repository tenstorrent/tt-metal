"""table1122.py: TABLE.txt of /home/smarton/fasth3/private/served-vs-dense from the jobs' own records (clips/index.jsonl) and, where it was run,
the chat agent's first.py output (measures/first.txt: data, no verdict). One row a clip: what ran, read from the record, never from the plan."""
import json
import re
from pathlib import Path

OUT = Path("/home/smarton/fasth3/private/served-vs-dense")
MODEL = {"hf": "HyperFlow", "lx": "LightX2V"}
ARM = {"a": "as served (the tree's defaults, as serving sends no switch)", "b": "a + H3_SOL_ATTN=0", "c": "b + MINIMAX_H3_LOWRES_STEPS=0",
       "d": "c + accurate/HiFi4 matmuls, no step cache, no AdaLN precompute (switched at load)", "e": "tt-metal main ef845e9eb28a as it is"}
TREE = {"e": "main ef845e9eb28a"}
first = {}
f = OUT / "measures" / "first.txt"
if f.exists():
    for line in f.read_text().splitlines():
        m = re.match(r"(\S+)\.mp4\s.*\| dark (\S+) \| (.*?) \| soft (.*?) \| static text (\S+) leaves (\S+)", line)
        if m:
            dark = dict(x.split(":") for x in m.group(3).split())
            soft = dict(x.split(":") for x in m.group(4).split())
            first[m.group(1)] = f"{m.group(5)} / {m.group(6)} | {dark.get('24', '?')} | {soft.get('0', '?')}"
rows = [json.loads(x) for x in (OUT / "clips" / "index.jsonl").read_text().splitlines() if x.strip()]
rows.sort(key=lambda r: (r["label"].partition(".")[0], r["kind"], -r["seconds"], r["seed"], r["case"], r["mode"]))
fastest = {}
for r in rows:
    k = (r["label"], r["mode"], r["seconds"], r["kind"])
    fastest[k] = min(fastest.get(k, 1e9), r["render_s"])
head = ("model | case | prompt kind | s | seed | arm | what the arm is | forwards ran (L low-res, d dense, s Sol-Attn sparse) | Sol preset (tau, dense steps, sinks) | "
        "speed defaults still on | device s the clip | forwards s | start noise video/audio sha256 | tree | blx04 job | static change sign / leaves window (first.py) | "
        "luma at 1 s against frame 0 | sharpness frame 0 / frame 24 | clip")
out = ["Served default against all dense, main and every optimization off: one row a clip, from the job records (clips/index.jsonl).",
       "Device seconds are read from the job log as it ran (no timing run); a clip marked * carries one-time set-up (the first clip of a process, or a prompt encoded for the first time).",
       "The last three columns are the chat agent's measures (first.py): data, no verdict; its windows were made for the still-camera ex4 start-frame clip.",
       "An AI read stills and crops; nobody watched motion. The reading is in README.", "", head]
for r in rows:
    p = r["pattern_ran"]
    variant = r["label"].partition(".")[2]
    m = re.search(r"tau=([\d.]+), dense_steps=(\d+).*?sinks=(\w+)", r.get("sol_schedule") or "")
    sol = f"tau {m.group(1)}, dense steps {m.group(2)}, sinks {m.group(3)}" if m and "s" in p else "none (no sparse forward ran)"
    on = []
    if "s" in p:
        on.append("Sol-Attn")
    if "L" in p:
        on.append(f"low-res first {p.count('L')} forwards ({r['lowres_latent']})")
    if variant == "":
        on += ["ltx-rt matmul fidelity", "AdaLN precompute", "ltx-rt VAE decode"]
    elif variant == "d":
        on.append("ltx-rt VAE decode code (matmuls HiFi4)")
    if r.get("ring_matmul_lofi"):
        on.append("LoFi ring matmuls")
    # one-time set-up in the clip's seconds: a prompt encoded for the first time, or well over the fastest clip of the same arm
    star = "*" if r["to_denoise_s"] > 1 or r["render_s"] > 1.15 * fastest[(r["label"], r["mode"], r["seconds"], r["kind"])] else ""
    n = (r.get("noise_sha256") or [{}])[0]
    out.append(" | ".join(str(x) for x in (
        MODEL.get(r["label"].partition(".")[0], r["label"]), r["case"], r["kind"], r["seconds"], r["seed"], r["mode"], ARM.get(r["mode"], r["mode"]), p, sol,
        ", ".join(on) or "none", f"{r['render_s']}{star}", round(sum(r["step_s"]), 2), f"{n.get('video')}/{n.get('audio')}",
        TREE.get(variant, "ltx-rt 9cf21b09f31b"), r["job"], first.get(r["name"], "not run | not run | not run"), f"clips/{r['name']}.mp4")))
(OUT / "TABLE.txt.tmp").write_text("\n".join(out) + "\n")
(OUT / "TABLE.txt.tmp").replace(OUT / "TABLE.txt")
print(f"TABLE.txt: {len(rows)} rows, {len(first)} with first.py measures")
