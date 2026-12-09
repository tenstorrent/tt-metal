#!/bin/bash
# chain1551.sh <host>: stage VBench scoring on the host with the existing tool, run the parity clip, write the
# host's parity file when every dimension is within 0.0005 of blx04's, read the route. Model-free (task 1551).
# The tool's stage step refuses while bean-off exists, so bean-off is saved and removed first; until the parity
# file exists the route stays shut by the parity rule. Any failure puts bean-off back with the reason.
set -u
A=${1:?host}
R=/home/smarton/fasth3/tt-metal
B=$R/tt-project/harness/bin
S=$R/tt-project/state/fasth3-score
D=/home/smarton/fasth3/data/t1551
CLIP=/home/smarton/fasth3/data/t1445/post/clips/flashA-ex4s-n243-f6-e-s42-raw.mp4
mkdir -p "$D"; cd "$R" || exit 1
est() { TZ=America/Toronto date '+%H:%M EST %m-%d'; }
say() { echo "$(est) $*" | tee -a "$D/chain.log"; }
tell() { ttp note "$*" > /dev/null 2>&1 || true; }
fail() {
  say "FAILED: $*"
  if [ ! -e "$S/bean-off" ]; then
    { echo "$(est), task 1551's chain: $*. Stays until the parity clip passes on a staged host."; cat "$R/tt-project/t1551/bean-off.was" 2> /dev/null; } > "$S/.bean-off.t1551" && mv "$S/.bean-off.t1551" "$S/bean-off"
  fi
  echo "$*" > "$D/FAILED"; tell "t1551 chain FAILED on $A: $*; bean-off is back"; exit 1
}
rm -f "$D/FAILED" "$D/DONE"
if [ -e "$S/bean-off" ]; then
  [ -s "$R/tt-project/t1551/bean-off.was" ] || cp "$S/bean-off" "$R/tt-project/t1551/bean-off.was"
  rm -f "$S/bean-off"; say "bean-off saved to tt-project/t1551/bean-off.was and removed (the stage needs it gone; the parity rule keeps the route shut)"
fi
export FASTH3_SCORE_BEAN_HOST=$A
ok=""
for try in 1 2 3; do
  say "stage try $try on $A"
  "$B/fasth3-score-bean" stage "$A" > "$D/stage.$try.log" 2>&1; rc=$?
  last=$(grep -E "^STAGE_(OK|FAILED)" "$D/stage.$try.log" | tail -1 | cut -c1-300)
  say "stage try $try: rc $rc, $last"
  if [ "$rc" = 0 ] && [ "${last%% *}" = STAGE_OK ]; then ok=1; break; fi
  case "$last" in *"a rerun resumes"*|*"does not answer"*) sleep 60 ;; *) break ;; esac
done
[ -n "$ok" ] || fail "the stage on $A did not end OK (${last:-no STAGE line, rc $rc}; log $D/stage.$try.log)"
tell "t1551: VBench scoring staged on $A at $(est) (/mnt/raid/smarton/fasth3-score); parity clip next"
L=$D/parity.$A.log; rm -f "$L"
echo "$CLIP parity1551-${A#yyz2-} subject_consistency,background_consistency,imaging_quality $L" > "$D/parity.$A.list"
t0=$(date +%s)
FASTH3_SCORE_BEAN_PARITY_RUN=1 "$B/fasth3-score" --bean --list "$D/parity.$A.list" > "$D/parity.$A.out" 2>&1; rc=$?
say "parity run: rc $rc in $(( $(date +%s) - t0 )) s"
grep -q '^VB {' "$L" 2> /dev/null || fail "the parity clip gave no VB line on $A (rc $rc; $(tail -1 "$D/parity.$A.out" | cut -c1-200))"
python3 - "$A" "$L" "$D/parity.$A.json" "$(( $(date +%s) - t0 ))" <<'PY' || fail "the parity clip on $A is outside 0.0005 of blx04's values ($D/parity.$A.json)"
import json, re, sys
host, log, out, wall = sys.argv[1:5]
want = {"subject_consistency": 0.9758637600447521, "background_consistency": 0.9862827629097237, "imaging_quality": 0.7850762405709475}
lines = open(log).read().splitlines()
vb = json.loads([x for x in lines if x.startswith("VB {")][-1][3:])
rows = dict((k, {"blx04": v, "beanfield": vb.get(k), "diff": abs(vb[k] - v) if isinstance(vb.get(k), float) else None}) for k, v in want.items())
ok = all(r["diff"] is not None and r["diff"] <= 0.0005 for r in rows.values())
json.dump({"ok": ok, "clip": "flashA-ex4s-n243-f6-e-s42-raw.mp4 (task 1445)", "host": host, "rows": rows,
           "host_parts": [x for x in lines if x.startswith("[score] part")], "wall_s_with_copies": int(wall),
           "by": "task 1551, beside Quad's soak 15422 and task 1536's render"}, open(out, "w"), indent=1)
sys.exit(0 if ok else 1)
PY
cp "$D/parity.$A.json" "$S/.bean-parity.$A.t1551" && mv "$S/.bean-parity.$A.t1551" "$S/bean-parity.$A"
say "parity passed on $A: $(python3 -c "import json,sys; print(', '.join('%s diff %.6f' % (k, v['diff']) for k, v in json.load(open(sys.argv[1]))['rows'].items()))" "$D/parity.$A.json")"
env -u FASTH3_SCORE_BEAN_HOST "$B/fasth3-score-bean" up --fresh > "$D/route.json" 2>&1; rc=$?
say "route: rc $rc $(tail -1 "$D/route.json" | cut -c1-300)"
[ "$rc" = 0 ] || fail "the route does not read usable after the parity file ($(tail -1 "$D/route.json" | cut -c1-200))"
echo "$(est)" > "$D/DONE"
tell "t1551: SCORING on $A since $(est): parity clip within 0.0005 of blx04's, bean-off gone, fasth3-score-bean up reads usable"
