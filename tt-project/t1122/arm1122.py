"""arm1122.py <chain> <label> <clip name>...: the text of the job-end notify (update of 00:50 PST 12-02: each remaining arm as its
job ends). The job's id and exit come from the chain's state file, one line a clip from the job's own records, then the pairs
made of them. No reading and no measure: those follow from the worker's next run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's own folder off the path
import facts1122  # noqa: E402

D = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/private/served-vs-dense")
ARM = {"a": "tree defaults of served commit 9cf21b09f31b, before sulphur's switch", "b": "Sol-Attn off", "c": "Sol-Attn off, no low-res first forwards",
       "cp": "c, same text in MiniMax's official prompt format", "d": "c with every other optimization of ours switched back",
       "dp": "d, same text in MiniMax's official prompt format", "d12": "d at video shift 12: not the vendor's setting", "e": "tt-metal main"}
chain, label, names = sys.argv[1], sys.argv[2], sys.argv[3:]
variant = label.startswith("v1t")
if variant:  # serving's per-request switches of its release 6c2e4e1e are part of arm a (drive_t1122.py served_env)
    ARM["a"] = "as served at the user's renders: tree defaults of 9cf21b09f31b and serving's per-request switches"
    ARM["c"] = "full attention, no low-res first forwards"


def arm_text(r, f):
    fault = facts1122.arm_a_fault(r, f["arm_env"]) if variant and r["mode"] == "a" else ""
    return fault or ARM.get(r["mode"], r["mode"])


ends = [f.split("\t") for f in (D / f"{chain}.state").read_text().splitlines()]
ends = [f for f in ends if len(f) >= 5 and f[1] == "end"]
job, status, code = (ends[-1][2], ends[-1][3], ends[-1][4]) if ends else ("none", "no job ended", "-")
rows = {}
for line in (OUT / "clips" / "index.jsonl").read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        rows[r["name"]] = r


def set_of(name):  # hf-ex4s-10-f8-cp-s44 -> hf-ex4s-10-f8-s44, the name post1122.py gives the set
    p = name.split("-")
    return "-".join(p[:4] + p[5:])


out, left, pairs = [], [], []
for name in names:
    r = rows.get(name)
    if r is None or str(r.get("job")) != job:
        if r is None:
            left.append(name)
        continue
    f = facts1122.facts(r)
    others = {json.dumps(o["noise_sha256"]) for o in rows.values() if o["name"] != name and set_of(o["name"]) == set_of(name)}
    noise = "the set's only clip so far" if not others else ("start noise as the set's other clips" if others == {json.dumps(r["noise_sha256"])} else "START NOISE DIFFERS from the set's other clips")
    fmt = r.get("prompt_format")
    out.append(f"- clips/{name}.mp4: arm {r['mode']} ({arm_text(r, f)}); {r['case']} ({r.get('kind', 'text')}), {r['seconds']} s, seed {r['seed']}; "
               f"forwards {r['pattern_ran']}{'; request switches ' + facts1122.kv(f['arm_env']) if variant else ''}; video/audio shift {facts1122.shift_text(f)}; prompt {fmt or 'plain'}"
               f"{', %s chars' % r['prompt_chars'] if r.get('prompt_chars') else ''}; {noise}")
    arm = r["mode"]
    pairs += sorted(p.name for p in (OUT / "pairs").glob(f"{set_of(name)}-*.mp4") if arm in p.stem[len(set_of(name)) + 1:].split("-vs-"))
model = {"hf": "HyperFlow 8 forwards", "lx": "LightX2V 4 forwards", "v1t": "ErosMax low-step file (v1t.safetensors)",
         "v1tm025": "ErosMax low-step file with Mystic 0.25 fused (v1tm025.safetensors)"}.get(label.partition(".")[0], label)
tree = "tt-metal main ef845e9eb28a" if label.endswith(".e") else "ltx-rt 9cf21b09f31b"
text = [f"task #1122, blx04 job {job} ended (exit {code}, {status}): {model} on {tree}, {'the served file as it is' if variant else 'base H3'}, 1344x768. New in /home/smarton/fasth3/private/served-vs-dense/ "
        f"(facts from the job's records; nobody watched the clips; crops and my reading follow):"]
text += out or ["- no clip of this job's plan was kept"]
if left:
    text.append("Not rendered in this job: " + ", ".join(left) + (" (exit 7 = out of time: the chain's next job renders them)" if code == "7" else ""))
if pairs:
    text.append("Pairs to play (pairs/, left and right labelled): " + ", ".join(dict.fromkeys(pairs)))
sets = sorted({set_of(n) for n in names if n in rows and str(rows[n].get("job")) == job})
if sets:
    text.append("Temporal crops (same 256 px windows in every arm, 8 frames): crops/look/<set>-still-1.png, -still-2.png, -moving.png for " + ", ".join(sets))
print("\n".join(text))
