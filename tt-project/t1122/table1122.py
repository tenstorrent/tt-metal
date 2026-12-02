"""table1122.py: TABLE.txt of /home/smarton/fasth3/private/served-vs-dense from the jobs' own records (clips/index.jsonl) and, where it was run,
the chat agent's first.py output (measures/first.txt: data, no verdict). One row a clip: what ran, read from the record, never from the plan.
Each clip's forwards, shift, tree, switches and speed defaults still on are copied from its job's records by facts1122.py (update of 23:50 PST 12-01)."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's own folder off the path
import facts1122  # noqa: E402

OUT = Path("/home/smarton/fasth3/private/served-vs-dense")
MODEL = {"hf": "HyperFlow", "lx": "LightX2V"}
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
head = ("model | case | prompt kind | s | seed | arm | switches of the request | switched back at the job's load | other switches at the job's load | "
        "forwards ran (L low-res, d dense, s Sol-Attn sparse) | video/audio shift | video sigma grid | speed defaults still on | "
        "device s the clip | forwards s | start noise video/audio sha256 | tree | blx04 job | static change sign / leaves window (first.py) | "
        "luma at 1 s against frame 0 | sharpness frame 0 / frame 24 | clip")
out = ["Served default against all dense, main and every optimization off: one row a clip, from the job records (clips/index.jsonl).",
       "Forwards, switches, shift, sigma grid, tree and the speed defaults still on are copied from each clip's job records by script (facts1122.py: the clip's record in "
       "renders.jsonl, the job's load record in setup.jsonl, the tree copy named in run.log); a switch the load record does not hold was left at the tree's default.",
       "Device seconds are read from the job log as it ran (no timing run); a clip marked * carries one-time set-up (the first clip of a process, or a prompt encoded for the first time).",
       "The last three columns are the chat agent's measures (first.py): data, no verdict; its windows were made for the still-camera ex4 start-frame clip.",
       "An AI read stills and crops; nobody watched motion. The reading is in README.", "", head]
for r in rows:
    p = r["pattern_ran"]
    f = facts1122.facts(r)
    grid = " ".join(f"{x:.4f}" for x in f["video_sigmas"]) if f.get("video_sigmas") else "not recorded"
    # one-time set-up in the clip's seconds: a prompt encoded for the first time, or well over the fastest clip of the same arm
    star = "*" if r["to_denoise_s"] > 1 or r["render_s"] > 1.15 * fastest[(r["label"], r["mode"], r["seconds"], r["kind"])] else ""
    n = (r.get("noise_sha256") or [{}])[0]
    out.append(" | ".join(str(x) for x in (
        MODEL.get(r["label"].partition(".")[0], r["label"]), r["case"], r["kind"], r["seconds"], r["seed"], r["mode"], facts1122.kv(f["arm_env"]),
        facts1122.kv(f["load_switched_back"]), facts1122.kv(f["load_switches_other"]), p, facts1122.shift_text(f), grid,
        "; ".join(f["speed_defaults"]) or "none", f"{r['render_s']}{star}", round(sum(r["step_s"]), 2), f"{n.get('video')}/{n.get('audio')}",
        f["tree"] or "not recorded", r["job"], first.get(r["name"], "not run | not run | not run"), f"clips/{r['name']}.mp4")))
(OUT / "TABLE.txt.tmp").write_text("\n".join(out) + "\n")
(OUT / "TABLE.txt.tmp").replace(OUT / "TABLE.txt")
print(f"TABLE.txt: {len(rows)} rows, {len(first)} with first.py measures")
