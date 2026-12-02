"""early1122.py <clip name>...: the text of the early notify (update of 23:00 PST 12-01): one line an arm from the job's own records.
No reading, crops or measures: file names, attention mode, speed defaults still on, device seconds."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's own folder off the path
import facts1122  # noqa: E402

OUT = Path("/home/smarton/fasth3/private/served-vs-dense")
# early.retired, one clip list a line: a watcher an earlier run started for these clips sends nothing (its non-zero exit ends
# early1122.sh before the notify); arm1122.sh's job-end notify names the clips instead (update of 00:50 PST 12-02)
RETIRED = Path(__file__).resolve().parent / "early.retired"
if RETIRED.exists() and " ".join(sys.argv[1:]) in RETIRED.read_text().splitlines():
    sys.exit("early1122: retired for these clips; the job-end notify (arm1122.sh) names them")
ARM = {"a": "tree defaults of served commit 9cf21b09f31b, before sulphur's switch", "cp": "c with the same text in MiniMax's official start-frame prompt format", "dp": "d with the same text in MiniMax's official start-frame prompt format", "b": "every forward dense", "c": "every forward dense, no low-res first forwards", "d": "c + main's matmul fidelity, no step cache, no AdaLN precompute",
       "d12": "d at video shift 12, beside d at shift 6: not the vendor's setting (the vendor recommends 6 for this adapter)", "e": "tt-metal main"}
rows = {}
for line in (OUT / "clips" / "index.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]] = r
out, noise, jobs, loads = [], set(), set(), set()
for name in sys.argv[1:]:
    r = rows.get(name)
    if r is None:
        out.append(f"- {name}: not exported yet")
        continue
    p = r["pattern_ran"]
    low, dense, sparse = p.count("L"), p.count("d"), p.count("s")
    mode = f"{low} low-res + {dense} dense + {sparse} sparse forwards ({p})" if low or sparse else f"all {dense} forwards dense ({p})"
    f = facts1122.facts(r)  # copied from the job's records, never typed (update of 23:50 PST 12-01)
    loads.add(f"{f['tree'] or 'not recorded'}; switched back at load: {facts1122.kv(f['load_switched_back'])}; "
              f"other load switches: {facts1122.kv(f['load_switches_other'])}")
    steps = r["step_s"]
    noise.add(json.dumps(r["noise_sha256"]))
    jobs.add(str(r.get("job")))
    out.append(f"- clips/{name}.mp4: arm {r['mode']} ({ARM.get(r['mode'], r['mode'])}); {mode}; video/audio shift {facts1122.shift_text(f)}; "
               f"switches of the request: {facts1122.kv(f['arm_env'])}; speed defaults still on: {'; '.join(f['speed_defaults']) or 'none'}; device {r['render_s']} s the clip, {round(sum(steps), 2)} s in its {len(steps)} forwards (last forward {steps[-1]} s)")
got = [rows[n] for n in sys.argv[1:] if n in rows]
label = got[0].get("label", "") if got else ""
model = {"hf": "HyperFlow 8 forwards", "lx": "LightX2V 4 forwards"}.get(label.partition(".")[0], label)
tree = " / ".join(sorted(loads)) + " (from the job's load record)"
cells = sorted({f"case {r['case']} ({r.get('kind', 'text')}), {r['seconds']} s, seed {r['seed']}" for r in got})
head = (f"task #1122, clips posted before any reading (no crops, no measures yet; nobody watched them): {model}, base H3, 1344x768; {'; '.join(cells)}; "
        f"blx04 job {', '.join(sorted(jobs))}; tree: {tree}. Folder {OUT}/ :")
same = "one start noise in all of them (one noise sha256 in the records)" if len(noise) == 1 else f"start noise by clip: {sorted(noise)}"
tail = (f"{same}; seed 42 at 10 s on the served tree draws video 3fde9827836fc7a0 / audio 5db5528fac75b9a4. The first clip of a process carries one-time set-up in its seconds. "
        f"Export: x264 veryfast crf 17, no sharpen. Records: {OUT}/clips/index.jsonl. Crops, strips, pairs and my reading follow.")
print("\n".join([head, *out, tail]))
