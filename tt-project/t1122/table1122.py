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
MODEL = {"hf": "HyperFlow", "lx": "LightX2V", "v1t": "ErosMax low-step file (v1t.safetensors)",
         "v1tm025": "ErosMax low-step file with Mystic 0.25 fused (v1tm025.safetensors)"}
# arm a of a variant file (order of 01:35 PST 12-02: variants come off the park): serving's per-request switches of its release
# 6c2e4e1e are part of the arm (drive_t1122.py served_env); the request column shows them
ARM_A_VARIANT = "a (as served at the user's renders: tree defaults of 9cf21b09f31b and serving's per-request switches)"


def arm_name(r, f):
    if r["mode"] == "a" and r["label"].startswith("v1t"):
        fault = facts1122.arm_a_fault(r, f["arm_env"])
        return f"a ({fault})" if fault else ARM_A_VARIANT
    return ARM.get(r["mode"], r["mode"])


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
head = ("model | case | prompt kind | prompt format, chars | s | seed | arm | switches of the request | switched back at the job's load | other switches at the job's load | "
        "forwards ran (L low-res, d dense, s Sol-Attn sparse) | video/audio shift | video sigma grid | speed defaults still on | "
        "device s the clip | forwards s | start noise video/audio sha256 | tree | blx04 job | static change sign / leaves window (first.py) | "
        "luma at 1 s against frame 0 | sharpness frame 0 / frame 24 | clip")
ARM = {"a": "a (tree defaults of served commit 9cf21b09f31b, before sulphur's switch)", "d12": "d12 (not the vendor's setting: the vendor recommends video shift 6 for this adapter)",
       "cp": "cp (c, official prompt format)", "dp": "dp (d, official prompt format)"}
out = ["Tree defaults of served commit 9cf21b09f31b against all dense, main and every optimization off: one row a clip, from the job records (clips/index.jsonl).",
       "Arm a is the tree defaults of served commit 9cf21b09f31b, before sulphur's switch: sulphur now sets H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 for LightX2V and "
       "HyperFlow (its commit 67bad3cb6), which is arm c here.",
       "Prompt format: plain = the case's text as it is; official = the same text after MiniMax's start-frame instruction line, a blank line and "
       "'integrated_multimodal_description: [Shot 1] ' (docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md lines 19, 34, 39 of huggingface.co/MiniMaxAI/MiniMax-H3).",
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
        MODEL.get(r["label"].partition(".")[0], r["label"]), r["case"], r["kind"],
        f"{(r.get('prompt_format') or 'plain').partition(':')[0]}, {r.get('prompt_chars') or 'not recorded'}", r["seconds"], r["seed"], arm_name(r, f), facts1122.kv(f["arm_env"]),
        facts1122.kv(f["load_switched_back"]), facts1122.kv(f["load_switches_other"]), p, facts1122.shift_text(f), grid,
        "; ".join(f["speed_defaults"]) or "none", f"{r['render_s']}{star}", round(sum(r["step_s"]), 2), f"{n.get('video')}/{n.get('audio')}",
        f["tree"] or "not recorded", r["job"], first.get(r["name"], "not run | not run | not run"), f"clips/{r['name']}.mp4")))
(OUT / "TABLE.txt.tmp").write_text("\n".join(out) + "\n")
(OUT / "TABLE.txt.tmp").replace(OUT / "TABLE.txt")
print(f"TABLE.txt: {len(rows)} rows, {len(first)} with first.py measures")
