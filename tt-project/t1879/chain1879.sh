#!/bin/bash
# chain1879.sh: make yyz2-d26u08 FastH3's VBench scoring host under the rules of message id 5096, then score the six
# clips of cell A-fl (task 1857). Model-free (task 1879, after tt-project/t1610/chain1610.sh). Steps: log what runs
# on the box, stage with the task's copy of the tool
# (scripts, model cache and the env copied from blx04 with `ttp copy`, every file compared by sha256; nothing installed
# on the box), run the parity clip, write the parity file when every dimension is within 0.0005 of blx04's, time
# `fasth3-score-bean up`, score the list. A rerun resumes: the stage, the parity run and the list skip what is done.
# The box's lock (the coordinator's update of 03:25 PST 12-14): copies into our own folder and plain reads take no
# lock; a CPU-only step of the tool (sha256 of our files, the import test, the start of the scoring) waits for it
# 300 s at most and then runs without it at nice 19, with a `[bean] ... runs without it` line in its log. The box is
# loaded: 4 scoring processes of 2 threads (8 threads) at nice 19.
set -u
A=yyz2-d26u08
R=/home/smarton/fasth3/tt-metal
B=$R/tt-project/harness/bin
W=$R/tt-project/state/harness-worktrees/t1879/bin   # the task's copy: time limit per host, home-folder host
S=$R/tt-project/state/fasth3-score
D=/home/smarton/fasth3/data/t1879
HR=/home/smarton/fasth3-score
CLIP=/home/smarton/fasth3/data/t1445/post/clips/flashA-ex4s-n243-f6-e-s42-raw.mp4
LIST=${CHAIN1879_LIST:-/home/smarton/fasth3/data/t1857/vb/list.txt}
END=$(( $(date +%s) + ${CHAIN1879_LIMIT_S:-14400} ))
mkdir -p "$D"; cd "$R" || exit 1
pst() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
say() { echo "$(pst) $*" | tee -a "$D/chain.log"; }
tell() { "$B/ttp" note "$*" > /dev/null 2>&1 || true; }
fail() { say "FAILED: $*"; echo "$*" > "$D/FAILED"; tell "t1879 chain FAILED on $A: $*"; exit 1; }
late() { [ "$(date +%s)" -ge "$END" ]; }
waitup() {  # the host reads not usable (no CPUs free for scoring, Quad's row busy): ask every 2 min until the limit
  local n=0 rc
  while :; do
    "$W/fasth3-score-bean" up --fresh > "$D/route.$A.json" 2>&1; rc=$?
    [ "$rc" = 0 ] && return 0
    late && return 1
    [ $(( n % 15 )) = 0 ] && say "waiting for $A: up rc $rc $(tail -1 "$D/route.$A.json" | cut -c1-200)"
    n=$(( n + 1 )); sleep 120
  done
}
onbox() {  # onbox <seconds>: the script on stdin runs on the box (a plain read: no lock)
  timeout "$1" "$B/ssh" -o BatchMode=yes -o ConnectTimeout=15 "$A" bash -s
}
rm -f "$D/FAILED" "$D/DONE"
[ -n "${TTP_RUN_DIR:-}" ] || fail "TTP_RUN_DIR is not set: the tool's CPU-only steps would not ask for the box's lock at all"
[ -x "$W/fasth3-score-bean" ] || fail "the task's copy of the tool is gone ($W)"
[ ! -e "$S/bean-off" ] || fail "state/fasth3-score/bean-off exists: the stage refuses and this chain does not remove it"
export FASTH3_SCORE_BEAN_HOST=$A FASTH3_SCORE_STATE=$S FASTH3_SCORE_BEAN=$W/fasth3-score-bean
export FASTH3_SCORE_BEAN_REQ=$R/tt-project/exabox/remote/score-requirements.txt
export FASTH3_CHECKS_STAMPS=$R/tt-project/state/fasth3-checks-stage
export FASTH3_SCORE_BEAN_PROCS=4   # 4 processes x 2 threads: at most 8 threads on the box

# what runs on the box (read only): the folders of ours, the load, the big processes
onbox 60 > "$D/box.txt" 2> "$D/box.err" <<'SH'
uptime; nproc; df -h /home | tail -1; ls -d /home/smarton/fasth3-* 2> /dev/null
ps -eo pid,user,ni,rss,nlwp,etime,args --sort=-rss | head -12 | cut -c1-220
SH
say "box: $(head -1 "$D/box.txt" | cut -c1-120); folders $(grep -c '^/home/smarton/fasth3-' "$D/box.txt")"

# stage: scripts, model cache, env (the tool compares sha256 of every file with blx04's)
last=""; rc=0; ok=""
for try in 1 2 3 4 5 6; do
  late && break
  say "stage try $try on $A"
  "$B/fasth3-cpu" "$W/fasth3-score-bean" stage "$A" > "$D/stage.$try.log" 2>&1; rc=$?
  last=$(grep -E "^STAGE_(OK|FAILED)" "$D/stage.$try.log" | tail -1 | cut -c1-300)
  say "stage try $try: rc $rc, $last"
  if [ "$rc" = 0 ] && [ "${last%% *}" = STAGE_OK ]; then ok=1; break; fi
  case "$last" in *"asked back"*|*"withdrawn"*|*"is not the build of"*|*"free on"*) break ;; esac
  sleep 60
done
[ -n "$ok" ] || fail "the stage on $A did not end OK (${last:-no STAGE line, rc $rc}; logs $D/stage.*.log)"
nolock=$(cat "$D"/stage.*.log | grep -c "runs without it")
say "stage: $nolock CPU-only steps ran without the box's lock (held over 300 s)"
sha=$(grep -h "^\[bean\] \(cache\|env\) sha256" "$D"/stage.*.log | sort -u | sed 's/^\[bean\] //' | paste -sd';' | cut -c1-300)
tell "t1879: VBench scorer staged on $A at $(pst) ($HR; $sha); the parity clip next"

# the parity clip, through fasth3-score (the route's guard on the box runs at its start)
L=$D/parity.$A.log
echo "$CLIP parity1879-${A#yyz2-} subject_consistency,background_consistency,imaging_quality $L" > "$D/parity.$A.list"
t0=$(date +%s); try=0
for try in 1 2 3; do
  late && break
  FASTH3_SCORE_BEAN_PARITY_RUN=1 "$B/fasth3-score" --bean --list "$D/parity.$A.list" > "$D/parity.$A.out.$try" 2>&1; rc=$?
  say "parity run try $try: rc $rc, $(( $(date +%s) - t0 )) s since the first try; $(tail -1 "$D/parity.$A.out.$try" | cut -c1-200)"
  grep -q '^VB {' "$L" 2> /dev/null && break
  sleep 60
done
grep -q '^VB {' "$L" 2> /dev/null || fail "the parity clip gave no VB line on $A (rc $rc; $(tail -1 "$D/parity.$A.out.$try" 2> /dev/null | cut -c1-240))"
python3 - "$A" "$L" "$D/parity.$A.json" "$(( $(date +%s) - t0 ))" "$sha" <<'PY' || fail "the parity clip on $A is outside 0.0005 of blx04's values ($D/parity.$A.json)"
import json, sys
host, log, out, wall, sha = sys.argv[1:6]
want = {"subject_consistency": 0.9758637600447521, "background_consistency": 0.9862827629097237, "imaging_quality": 0.7850762405709475}
lines = open(log).read().splitlines()
vb = json.loads([x for x in lines if x.startswith("VB {")][-1][3:])
rows = dict((k, {"blx04": v, "beanfield": vb.get(k), "diff": abs(vb[k] - v) if isinstance(vb.get(k), float) else None}) for k, v in want.items())
ok = all(r["diff"] is not None and r["diff"] <= 0.0005 for r in rows.values())
json.dump({"ok": ok, "clip": "flashA-ex4s-n243-f6-e-s42-raw.mp4 (task 1445)", "host": host, "rows": rows,
           "host_parts": [x for x in lines if x.startswith("[score] part")], "wall_s_with_copies": int(wall),
           "model_files_sha256": sha, "env": "copied from blx04's build of the pinned list, every file the same by sha256",
           "by": "task 1879, under the rules of message id 5096"}, open(out, "w"), indent=1)
sys.exit(0 if ok else 1)
PY
cp "$D/parity.$A.json" "$S/.bean-parity.$A.t1879" && mv "$S/.bean-parity.$A.t1879" "$S/bean-parity.$A"
rows=$(python3 -c "import json,sys; print(', '.join('%s %.6f (blx04 %.6f)' % (k, v['beanfield'], v['blx04']) for k, v in json.load(open(sys.argv[1]))['rows'].items()))" "$D/parity.$A.json")
say "parity passed on $A: $rows"

# the probe, timed: this host alone, then the tool's own list
t1=$(date +%s); "$W/fasth3-score-bean" up --fresh > "$D/route.$A.json" 2>&1; rc=$?
say "up, $A alone: rc $rc in $(( $(date +%s) - t1 )) s $(tail -1 "$D/route.$A.json" | cut -c1-200)"
[ "$rc" = 0 ] || waitup || fail "$A does not read usable after its parity file ($(tail -1 "$D/route.$A.json" | cut -c1-240))"
t1=$(date +%s); env -u FASTH3_SCORE_BEAN_HOST "$W/fasth3-score-bean" up --fresh > "$D/route.json" 2>&1; rc=$?
say "up, the tool's list: rc $rc in $(( $(date +%s) - t1 )) s $(tail -1 "$D/route.json" | cut -c1-200)"
tell "t1879: $A scores since $(pst): parity clip $rows; fasth3-score-bean up rc $rc in $(( $(date +%s) - t1 )) s; the six clips of cell A-fl next"


# the lists, in order (each resumes): cell A-fl first, then the lists named in $D/more-lists.txt (one path a line);
# a list that does not finish is named in FAILED after the others have run
bad=""
for L in "$LIST" $(cat "$D/more-lists.txt" 2> /dev/null); do
  k=$(basename "$L" .list); [ "$L" = "$LIST" ] && k=list
  [ -s "$L" ] || { say "$k: $L is missing or empty"; bad="$bad $k(no list)"; continue; }
  n=$(grep -c . "$L"); have=0; rc=none; try=0; idle=0
  # a try that scores no further clip counts as idle; three idle tries end the list (a wait for the host is no try)
  while [ "$idle" -lt 3 ] && ! late; do
    waitup || break
    try=$(( try + 1 )); before=$have
    "$B/fasth3-score" --bean --list "$L" > "$D/$k.out.$try" 2>&1; rc=$?
    have=$(awk '{print $NF}' "$L" | xargs grep -l '^VB {' 2> /dev/null | grep -c .)
    say "$k try $try: rc $rc, $have of $n clips have a VB line; $(tail -1 "$D/$k.out.$try" | cut -c1-200)"
    [ "$have" = "$n" ] && break
    if [ "$have" -gt "$before" ]; then idle=0; else idle=$(( idle + 1 )); fi
    sleep 60
  done
  if [ "$have" = "$n" ]; then
    pst > "$D/done.$k"; tell "t1879: $n of $n clips of $L are scored on $A at $(pst)"
  else
    bad="$bad $k($have/$n,rc=$rc)"; say "$k: ended with $have of $n clips scored (rc $rc)"
  fi
done
[ -z "$bad" ] || fail "lists not fully scored:$bad"
pst > "$D/DONE"
say "DONE: every list is scored on $A"
