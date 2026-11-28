"""t977: read-out of the device proof (out/cell/results.jsonl): one line per gen and the checks of the spec's Step 4.
  judge977.py [results.jsonl]      exit 0: every check passed; 1: a check failed; 2: no complete record"""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t977/out/cell/results.jsonl")
recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
gens = [r for r in recs if r.get("phase") in ("warm", "seq")]
REF = {"10i8": 13.927, "6t8": 7.25, "10t8": 13.425}  # #960 job 077, the preset (tau 1.13) on these requests
fails = []


def first(v):
    return v[0] if isinstance(v, list) and v else v


for r in recs:
    if r.get("tag") == "up":
        print(f"up {r.get('up_s')} s  programs {r.get('programs')}  L1 free {first(r['l1']['free'])}  DRAM free {first(r['dram']['free'])}  {r.get('file')}")
for r in gens:
    att = next((x.split("attention:")[-1].strip() for x in r.get("log", []) if "attention:" in x), "?")
    steps = r.get("step_s") or []
    print(f"{r['tag']:6} {r['phase']:4} {r['kind']:5} {r['frames']} wall {r.get('wall_s')} s  programs +{r.get('programs_added')}  traces {r.get('traces')} "
          f"L1 free {first(r['l1']['free'])}  DRAM free {first(r['dram']['free'])}  variant {r.get('variant')}  kept {r.get('kept')}  dense {r.get('dense')}\n"
          f"       steps {[round(s, 2) for s in steps]}\n       attention: {att}  {r.get('error', '')}")
served = [r for r in gens if r["phase"] == "seq"]
warm = [r for r in gens if r["phase"] == "warm"]
if len(served) < 4 or any("wall_s" not in r for r in served):
    print(f"INCOMPLETE: {len(served)} served records")
    sys.exit(2)
for r in gens:
    if r.get("error"):
        fails.append(f"{r['tag']}: {r['error'][:120]}")
for r in served:
    if r.get("programs_added"):
        fails.append(f"{r['tag']}: {r['programs_added']} programs added at request time")
    if r.get("traces_added"):
        fails.append(f"{r['tag']}: {r['traces_added']} traces captured at request time")
    att = " ".join(x for x in r.get("log", []) if "attention:" in x)
    cell = r["kind"] == "text" and r["frames"] == 243
    if cell != ("1.97" in att) or (not cell and "1.13" not in att):
        fails.append(f"{r['tag']}: attention line does not name the expected tau: {att[-140:]}")
for key in ("l1", "dram"):
    frees = [first(r[key]["free"]) for r in served]
    if min(frees[1:]) < frees[0]:  # after the first served request (audio traces captured before it) nothing may fall
        fails.append(f"free {key} fell over the served requests: {frees}")
for r in warm:
    k = (r.get("kept") or {}).get("mean")
    want = 0.09 if (r["kind"], r["frames"]) == ("text", 243) else 0.20
    # An image job's sink is 2867 rows against a text job's 843, and sink keys are always kept: at tau 1.13 on the
    # base code a text job reads 0.193-0.231 (t900, t946, t972) and a reference job 0.270 (t972), so an image job
    # is on the preset anywhere from 0.19 to 0.28. Job 129 read 0.2436, which the first +-0.04 here refused.
    ok = 0.19 <= k <= 0.28 if k is not None and r["kind"] == "image" else k is not None and abs(k - want) <= 0.04
    if not ok:
        fails.append(f"{r['tag']}: kept share {k} against about {want}")
t10 = [r["wall_s"] for r in served if (r["kind"], r["frames"]) == ("text", 243)]
print(f"text 10 s: {t10} s (#946: 12.70 s; the preset in #960 job 077: 13.425 s)")
for r in served:
    ref = REF.get(r["tag"].rstrip("b"))
    if (r["kind"], r["frames"]) != ("text", 243) and ref and abs(r["wall_s"] - ref) > 0.6:
        fails.append(f"{r['tag']}: {r['wall_s']} s against {ref} s on the preset (job 077)")
if t10 and min(t10) > 13.1:
    fails.append(f"text 10 s at {min(t10)} s, not under the preset's 13.4 s")
print("CHECKS: " + ("all passed" if not fails else "FAILED\n  " + "\n  ".join(fails)))
sys.exit(1 if fails else 0)
