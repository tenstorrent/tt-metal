#!/bin/bash
# fin1143.sh: task #1143's last reads, model-free. Waits until chains tl (the fix's default path, label v1nm025.t)
# and e2 (base H3 full, label h3.d) ended, then writes one digest a worker reads in one go:
# what each job loaded and applied, device seconds, the t clips paired with arms d and a, the method, the table, the page.
# Reads only; safe to run twice (the pairs append to pairs.jsonl). Marker: fin.done holds the first non-zero step code, else 0.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=$(dirname "$D"); R=/home/smarton/fasth3/data/t1143; OUT=/home/smarton/fasth3/private/full-steps
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; G=$OUT/DIGEST-fin.txt; first=0
trap 'echo $first > "$D/fin.done"' EXIT
step() { "$@" >> "$G" 2>&1; local s=$?; echo "[step rc=$s] $*" >> "$G"; [ $s -eq 0 ] || [ $first -ne 0 ] || first=$s; return 0; }
post() { (cd "$R/tmp" && "$P/harness/bin/fasth3-cpu" "$PY" -I "$D/post1143.py" "$@"); }
n=0; until bash "$D/wait1143.sh" tl e2 > "$D/fin.wait" 2>&1; do n=$((n + 1)); [ $n -lt 240 ] || { first=75; echo "fin1143: 4 h passed, chains not ended" > "$G"; exit 75; }; sleep 60; done
{ date '+digest written %H:%M %Z %F'; cat "$D/fin.wait"; for N in tl e2; do echo "== $N.state"; tail -4 "$D/$N.state"; echo "== $N.done $(cat "$D/$N.done" 2> /dev/null)"; done; } > "$G"
facts() { "$PY" -I - "$R/out" "$OUT/measures.json" "$@" <<'PYE'
import json, statistics, sys, pathlib
out, measures, labels = pathlib.Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3:]
def lines(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []
for lab in labels:
    d = out / lab
    print(f"== {lab}: {d} {'exists' if d.exists() else 'MISSING'}")
    log = d / "run.log"
    if log.exists():
        print("  " + next((l.strip() for l in open(log, errors="replace") if l.startswith("rootdir:")), "no rootdir line"))
    for r in lines(d / "setup.jsonl"):
        if r.get("kind") == "load":
            sw = {k: v for k, v in (r.get("switches") or {}).items() if "MM" in k or "STEP_CACHE" in k or "ADALN" in k or "SOL" in k}
            print(f"  load job {r.get('job')} load_s {r.get('load_s')} file {str(r.get('transformer_file'))[-60:]}\n    switches {sw}\n    applied {r.get('applied')}")
    for r in lines(d / "renders.jsonl"):
        st = r.get("step_s") or []
        print(f"  render {r.get('name')} job {r.get('job')} render_s {r.get('render_s')} steps {len(st)} median step_s {round(statistics.median(st), 3) if st else None}"
              f" to_denoise_s {r.get('to_denoise_s')} noise {r.get('noise_sha256')} latent {r.get('latent_sha256')}\n    load_env {r.get('load_env')} arm_env {r.get('arm_env')}"
              f" sol {r.get('sol_schedule')} step_cache {r.get('step_cache_log')} warnings {r.get('warnings')}")
print("== measures (change per frame on static regions, chroma U,V at frames 24 and 120, mean luma)")
for k in sorted(measures):
    if any(s in k for s in ("f49-a-", "f49-d-", "f49-t-")):
        m = measures[k]
        print(f"  {k}: static {m.get('static')} whole {m.get('whole_frame')} chroma {m.get('chroma')} luma {m.get('luma_mean')}")
PYE
}
step facts v1nm025.t h3.d v1nm025 v1nm025.d
for s in "alley-10-f49 s6" "ex4s-10-f49 s44"; do set -- $s
  for arm in d a; do step post --pair "v1nm025-$1-t-$2" "v1nm025-$1-$arm-$2"; done
done
step post --method; step post --table; step post --page
step cat "$OUT/TABLE.txt"; step cat "$OUT/method-ex4s.json"
{ echo "== crops and clips of the new labels"; ls -1 "$OUT/crops" "$OUT/clips" 2> /dev/null | grep -E -- '-t-s|^h3-' ; echo "== post logs"; tail -5 "$D/tl.post.log" "$D/e2.post.log" 2>&1; } >> "$G"
"$P/harness/bin/ttp" progress report "$([ $first -eq 0 ] && echo result || echo failure)" --key t1143-fin "digest $G, first non-zero step code $first" > /dev/null 2>&1 || true
exit $first
