#!/bin/bash
# chain1610.sh [host]: make the host (default yyz2-c21u08) a VBench scoring host behind yyz2-c31u02, with the existing
# tool: wait for the host's lock, stage (scripts, blx04's model cache, the env), check sha256 of every model file
# against blx04's copy, run the parity clip, write the host's parity file when every dimension is within 0.0005 of
# blx04's, read the route. Model-free (task 1610, after chain1551.sh). A rerun resumes: the stage and the list skip
# what is done. It touches no bean-off file and no other host: until the parity file exists the driver skips the host.
set -u
A=${1:-yyz2-c21u08}
R=/home/smarton/fasth3/tt-metal
B=$R/tt-project/harness/bin
S=$R/tt-project/state/fasth3-score
D=/home/smarton/fasth3/data/t1610
HR=/mnt/raid/smarton/fasth3-score
VC=/home/smarton/fasth3/data/t707/vbench_cache
CLIPW=$HOME/.cache/clip/ViT-B-32.pt
CLIP=/home/smarton/fasth3/data/t1445/post/clips/flashA-ex4s-n243-f6-e-s42-raw.mp4
END=$(( $(date +%s) + ${CHAIN1610_LIMIT_S:-10800} ))
mkdir -p "$D"; cd "$R" || exit 1
est() { TZ=America/Toronto date '+%H:%M EST %m-%d'; }
say() { echo "$(est) $*" | tee -a "$D/chain.log"; }
tell() { "$B/ttp" note "$*" > /dev/null 2>&1 || true; }
fail() { say "FAILED: $*"; echo "$*" > "$D/FAILED"; tell "t1610 chain FAILED on $A: $*; scoring stays on yyz2-c31u02"; exit 1; }
late() { [ "$(date +%s)" -ge "$END" ]; }
waitlock() {  # a new read hold queues behind an exclusive waiter (a device job of the lane): wait in the queue once
  local t0; t0=$(date +%s)
  "$B/ttp" lock --shared --timeout 1500 "$A" -- true > /dev/null 2>&1; local rc=$?
  say "lock $A: rc $rc after $(( $(date +%s) - t0 )) s"; return $rc
}
rm -f "$D/FAILED" "$D/DONE"
[ ! -e "$S/bean-off" ] || fail "state/fasth3-score/bean-off exists: the stage refuses and this chain does not remove it"
export FASTH3_SCORE_BEAN_HOST=$A
ok=""; last=""; rc=0
for try in 1 2 3 4 5 6 7 8; do
  late && break
  waitlock || continue
  say "stage try $try on $A"
  "$B/fasth3-score-bean" stage "$A" > "$D/stage.$try.log" 2>&1; rc=$?
  last=$(grep -E "^STAGE_(OK|FAILED)" "$D/stage.$try.log" | tail -1 | cut -c1-300)
  say "stage try $try: rc $rc, $last"
  if [ "$rc" = 0 ] && [ "${last%% *}" = STAGE_OK ]; then ok=1; break; fi
  case "$last" in *"is not a disk of its own"*|*"asked back"*|*"withdrawn"*) break ;; esac
  sleep 60
done
[ -n "$ok" ] || fail "the stage on $A did not end OK (${last:-no STAGE line, rc $rc}; logs $D/stage.*.log)"
tell "t1610: VBench scoring staged on $A at $(est) ($HR); sha256 of the model files and the parity clip next"

# sha256 of every model file, blx04's copy against the host's
if [ ! -s "$D/sha.blx04.txt" ]; then
  "$B/fasth3-cpu" bash -c 'cd "$1" && find . -type f ! -name "*token*" -print0 | sort -z | xargs -0 sha256sum; sha256sum "$2" | sed "s|  .*|  ./home/.cache/clip/$(basename "$2")|"' sha "$VC" "$CLIPW" > "$D/sha.blx04.tmp" 2> "$D/sha.blx04.err" \
    && mv "$D/sha.blx04.tmp" "$D/sha.blx04.txt" || fail "sha256 of blx04's model files failed ($(tail -1 "$D/sha.blx04.err" | cut -c1-200))"
fi
ok=""
for try in 1 2 3 4; do
  late && break
  waitlock || continue
  echo "cd $HR/vbench_cache && find . -type f ! -name .fh-ok -print0 | sort -z | xargs -0 nice -n 19 sha256sum" \
    | "$B/ttp" lock --shared --timeout 1500 "$A" -- timeout 250 "$B/ssh" -o BatchMode=yes -o ConnectTimeout=15 "$A" bash -s > "$D/sha.$A.txt" 2> "$D/sha.$A.err"; rc=$?
  say "sha256 on $A try $try: rc $rc, $(grep -c . "$D/sha.$A.txt") files"
  [ "$rc" = 0 ] && { ok=1; break; }
  sleep 30
done
[ -n "$ok" ] || fail "sha256 of the model files on $A could not be read (rc $rc; $(tail -1 "$D/sha.$A.err" | cut -c1-200))"
python3 - "$D/sha.blx04.txt" "$D/sha.$A.txt" "$D/sha.$A.json" <<'PY' || fail "the model files on $A differ from blx04's by sha256 ($D/sha.$A.json)"
import json, re, sys
def read(p):
    return dict((m.group(2), m.group(1)) for m in (re.match(r"^([0-9a-f]{64})  (\./.*)$", x) for x in open(p).read().splitlines()) if m)
want, have = read(sys.argv[1]), read(sys.argv[2])
bad = sorted(p for p in want if have.get(p) != want[p])
extra = sorted(p for p in have if p not in want)
json.dump({"ok": bool(want) and not bad, "files": len(want), "same": len(want) - len(bad), "differ_or_missing": bad, "only_on_host": extra},
          open(sys.argv[3], "w"), indent=1)
sys.exit(0 if want and not bad else 1)
PY
say "sha256: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('%d of %d model files the same as blx04\'s, %d only on the host' % (d['same'], d['files'], len(d['only_on_host'])))" "$D/sha.$A.json")"

# the parity clip, through fasth3-score
L=$D/parity.$A.log
echo "$CLIP parity1610-${A#yyz2-} subject_consistency,background_consistency,imaging_quality $L" > "$D/parity.$A.list"
t0=$(date +%s)
for try in 1 2 3; do
  late && break
  waitlock || continue
  FASTH3_SCORE_BEAN_PARITY_RUN=1 "$B/fasth3-score" --bean --list "$D/parity.$A.list" > "$D/parity.$A.out.$try" 2>&1; rc=$?
  say "parity run try $try: rc $rc, $(( $(date +%s) - t0 )) s since the first try"
  grep -q '^VB {' "$L" 2> /dev/null && break
  sleep 60
done
grep -q '^VB {' "$L" 2> /dev/null || fail "the parity clip gave no VB line on $A (rc $rc; $(tail -1 "$D/parity.$A.out.$try" 2> /dev/null | cut -c1-200))"
python3 - "$A" "$L" "$D/parity.$A.json" "$(( $(date +%s) - t0 ))" "$D/sha.$A.json" <<'PY' || fail "the parity clip on $A is outside 0.0005 of blx04's values ($D/parity.$A.json)"
import json, sys
host, log, out, wall, sha = sys.argv[1:6]
want = {"subject_consistency": 0.9758637600447521, "background_consistency": 0.9862827629097237, "imaging_quality": 0.7850762405709475}
lines = open(log).read().splitlines()
vb = json.loads([x for x in lines if x.startswith("VB {")][-1][3:])
rows = dict((k, {"blx04": v, "beanfield": vb.get(k), "diff": abs(vb[k] - v) if isinstance(vb.get(k), float) else None}) for k, v in want.items())
ok = all(r["diff"] is not None and r["diff"] <= 0.0005 for r in rows.values())
s = json.load(open(sha))
json.dump({"ok": ok, "clip": "flashA-ex4s-n243-f6-e-s42-raw.mp4 (task 1445)", "host": host, "rows": rows,
           "host_parts": [x for x in lines if x.startswith("[score] part")], "wall_s_with_copies": int(wall),
           "model_files_sha256": "%d of %d the same as blx04's" % (s["same"], s["files"]),
           "by": "task 1610, beside task 1542's render and the spilled check shards"}, open(out, "w"), indent=1)
sys.exit(0 if ok else 1)
PY
cp "$D/parity.$A.json" "$S/.bean-parity.$A.t1610" && mv "$S/.bean-parity.$A.t1610" "$S/bean-parity.$A"
rows=$(python3 -c "import json,sys; print(', '.join('%s %.6f (blx04 %.6f)' % (k, v['beanfield'], v['blx04']) for k, v in json.load(open(sys.argv[1]))['rows'].items()))" "$D/parity.$A.json")
say "parity passed on $A: $rows"
"$B/fasth3-score-bean" up --fresh > "$D/route.$A.json" 2>&1; rc=$?
say "route with only $A: rc $rc $(tail -1 "$D/route.$A.json" | cut -c1-200)"
[ "$rc" = 0 ] || fail "$A does not read usable after its parity file ($(tail -1 "$D/route.$A.json" | cut -c1-200))"
env -u FASTH3_SCORE_BEAN_HOST "$B/fasth3-score-bean" up --fresh > "$D/route.json" 2>&1; rc=$?
say "default route: rc $rc $(tail -1 "$D/route.json" | cut -c1-200)"
echo "$(est)" > "$D/DONE"
tell "t1610: $A is a VBench scoring host since $(est) ($A:$HR): model files sha256 the same as blx04's, parity clip $rows. fasth3-score takes yyz2-c31u02 first and fails over to $A by itself; one host by hand: FASTH3_SCORE_BEAN_HOST=$A tt-project/harness/bin/fasth3-score --bean --list FILE"
