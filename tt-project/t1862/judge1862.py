# t1862: the read of the check job before the landing (sendmx1862.sh). Prints one line a clip and a verdict line.
# Pass = both parts have `done` and no `failed`, 9 + 3 clip rows, every row byte-equal (frames and sound) with the
# earlier clip of the same request, and no error line in the job's log.   judge1862.py [<tree folder name>] [<job name>]
import json
import re
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/flash-ref-overhead")
tree = sys.argv[1] if len(sys.argv) > 1 else "tree-cfce12888e58"
job = sys.argv[2] if len(sys.argv) > 2 else "t1862-jf"
want = {"mx-ref": 9, "mx-plain": 3}
ok = True
for part, count in want.items():
    o = D / "out" / tree / part
    rows = (
        [json.loads(l) for l in (o / "results.jsonl").read_text().splitlines()]
        if (o / "results.jsonl").exists()
        else []
    )
    rows = [r for r in rows if r.get("kind") == "clip" and r.get("job") == job]
    state = [n for n in ("done", "failed", "stopped") if (o / n).exists()]
    print(f"{part}: files {state or 'none'}, {len(rows)} of {count} clip rows")
    ok = ok and state == ["done"] and len(rows) == count
    for r in rows:
        e = (r.get("against") or {}).get("earlier") or {}
        live = [t.rsplit(":", 1) for t in r.get("traces", [])]
        tr = " ".join(f"{k[-34:]}={c}" for k, c in (x if len(x) == 2 else (x[0], "?") for x in live))
        print(
            f"  {r['req']:5} same {r['same']} (frames {e.get('same')}, sound {(e.get('sound') or {}).get('same')}) "
            f"seq {r['seq']} steps {r['steps']} sha {r['sha'][:12]} load1 {r.get('load1')} clock {r.get('aiclk')} "
            f"traces {len(live)}: {tr}"
        )
        ok = ok and r["same"] is True
    if (o / "error.txt").exists():
        print("  error.txt: " + (o / "error.txt").read_text()[:600].replace("\n", " | "))
log = D / "jobs" / f"{job}.log"
bad = (
    [
        l[:260]
        for l in log.read_text(errors="replace").splitlines()
        if re.search(r"Error|FAILED|Traceback|refus|TT_FATAL|TT_THROW|Out of Memory|trace region", l)
    ]
    if log.exists()
    else ["no job log"]
)
for l in bad[:6]:
    print("log: " + l)
res = D / "jobs" / f"{job}.res"
print(
    f"job {job}: res {res.read_text().strip() if res.exists() else 'none'}; verdict: {'PASS' if ok and not bad else 'NO PASS'}"
)
sys.exit(0 if ok and not bad else 1)
