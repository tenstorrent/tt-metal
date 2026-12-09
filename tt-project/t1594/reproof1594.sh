#!/bin/bash
# FastH3 task 1594, blx04 side: the proof clip of yyz2-d26u08 again after Quad's chip work, with no worker run.
#   reproof1594.sh jobs    on_pass_cmd of the wait on gate1594.sh: two plain proof jobs under one hold of the lock (labels
#                          flashon-d26r, flashon-d26s; a label that is done is skipped), then their records beside the
#                          blx04 twin in $D/REPROOF.txt. It judges nothing. Exit 0 rows written; 10 box or lock busy;
#                          11 a job read under 32 chips; 12 a job failed or did not fit the step's 600 s.
#   reproof1594.sh rows    the probe of the next stage: exit 0 once $D/REPROOF.txt exists.
#   reproof1594.sh finish  on_pass_cmd of that stage. Both row clips byte-equal to blx04's: PROOF.txt, the READY marker,
#                          the ROWS and READY notes, the receipt of o634 and the done hand-off at $TTP_RESULT; exit 0.
#                          Else the rows are printed for the worker this wakes: exit 5 bytes differ, 6 a text failed,
#                          7 the marker or its commit failed.
#   reproof1594.sh _jobs <start epoch>   inside the lock.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1594; BOX=yyz2-d26u08; T=/home/smarton/fasth3-d26u08
D=/home/smarton/fasth3/data/t1594; TTP=$P/harness/bin/ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
TW=/home/smarton/fasth3/data/t1526/out
TWIN=$TW/flashon-b1574/flashon-b1574-$CLIP.json     # blx04 job 343 (tree 14036f3c9c2f)
TIP=$TW/flashon-b21574/flashon-b21574-$CLIP.json    # blx04 job 366 (tree ba296b215de6, the box's build); same bytes
LABELS=${T1594_LABELS:-"flashon-d26t flashon-d26u"}   # round 1 (04:07 EST 12-09) used d26r and d26s: its rows are in $D/REPROOF-0407.txt
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
mkdir -p $D/chain

case ${1:-} in
_jobs)
  t0=$2
  for L in $LABELS; do
    $SSH $BOX "test -e $T/out/$L/done" && { say "$L: done already"; continue; }
    left=$((t0 + 570 - $(date +%s)))
    [ $left -ge 180 ] || { say "REPROOF_NO: $left s left of this step, no room for the job of $L: run the step again"; exit 12; }
    budget=$((left < 220 ? left : 220)); k=${L#flashon-d26}; tag=${k}1-$(date -u +%H%M%S)
    say "$L: job $tag, budget $budget s"
    $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1594.sh flash $tag $budget $L $PLAN > $D/chain/$tag.log 2>&1; rc=$?
    if [ $rc = 255 ]; then   # the ssh was lost: the job goes on by itself on the box
      for _ in $(seq 16); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
      $SSH $BOX "test -e $T/out/$L/done" && rc=0
    fi
    [ $rc = 0 ] && continue
    say "REPROOF_NO: job $tag of $L rc=$rc; its first error line, then the log's last 20 lines:"
    grep -a -m 1 -E 'error|Error|FAILED|Traceback|refus|CHIPS' $D/chain/$tag.log | cut -c1-300
    tail -n 20 $D/chain/$tag.log | cut -c1-300
    [ $rc = 9 ] && exit 11
    exit 12
  done
  exit 0 ;;
cache)  # the lane's DiT cache (90 G) was removed at 08:31 EST 12-09 for task 1495's render (change ledger 8670).
        # Rebuilds it in build jobs of at most 570 s each under the lock; run it detached, and only after Quad's
        # settled state says chip 05:00.0 passes. T1594_DRY=1: the df rule only, no job.
  CL=${T1594_CACHE_LABEL:-flashon-d26c}
  set -- $($SSH $BOX "df -BG --output=avail $T | tail -n 1 | tr -dc 0-9; echo; du -s -BG $T/cache/dit 2> /dev/null | cut -f1 | tr -dc 0-9; echo; test -e $T/out/$CL/done && echo done")
  avail=${1:-}; have=${2:-0}
  [ -n "$avail" ] || { say "REPROOF_NO: no df from $BOX"; exit 12; }
  [ "${3:-}" = done ] && { say "CACHE_OK $CL: done already ($have G of cache, $avail G free)"; exit 0; }
  after=$((avail - (have < 90 ? 90 - have : 0)))
  [ $after -ge 160 ] || { say "REPROOF_NO: $avail G free on the root disk of $BOX, about $after G once the 90 G cache is rebuilt: under the 160 G that must stay free (task 1495's render). No job started"; exit 13; }
  [ -n "${T1594_DRY:-}" ] && { say "CACHE_DRY $avail G free, $have G of cache there, about $after G free after the rebuild: would build under label $CL"; exit 0; }
  i=0
  while [ $i -lt 14 ]; do
    i=$((i + 1)); tag=c$i-$(date -u +%H%M%S)
    timeout 30 $TTP occupancy $BOX --step test > $D/chain/cache.occ 2>&1 \
      || { say "REPROOF_NO: occupancy says stay off $BOX: $(tail -n 1 $D/chain/cache.occ | cut -c1-200)"; exit 10; }
    say "$CL: build job $tag"
    $TTP lock --timeout 1500 $BOX -- $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1594.sh flash $tag 570 $CL $PLAN build.env > $D/chain/$tag.log 2>&1; rc=$?
    $SSH $BOX "test -e $T/out/$CL/done" && { say "CACHE_OK $CL: built in $i jobs"; exit 0; }
    { [ $rc = 0 ] || [ $rc = 7 ] || [ $rc = 255 ]; } && continue
    say "REPROOF_NO: build job $tag of $CL rc=$rc; its first error line, then the log's last 20 lines:"
    grep -a -m 1 -iE 'error|FAILED|Traceback|refus' $D/chain/$tag.log | cut -c1-300; tail -n 20 $D/chain/$tag.log | cut -c1-300
    [ $rc = 9 ] && exit 11
    [ $rc = 75 ] && exit 10
    exit 12
  done
  say "REPROOF_NO: $CL not done after 14 build jobs"; exit 12 ;;
jobs)
  t0=$(date +%s)
  $SSH $BOX "[ \$(ls $T/cache/dit/minimax-h3 2> /dev/null | wc -l) -ge 6 ]" \
    || { say "REPROOF_NO: the lane's DiT cache is not on $BOX (removed 08:31 EST 12-09, change ledger 8670): run '$H/reproof1594.sh cache' detached first, then this step"; exit 13; }
  timeout 30 $TTP occupancy $BOX --step test > $D/chain/reproof.occ 2>&1 \
    || { say "REPROOF_NO: occupancy says stay off $BOX: $(tail -n 1 $D/chain/reproof.occ | cut -c1-200)"; exit 10; }
  $TTP lock --timeout 90 $BOX -- $H/reproof1594.sh _jobs $t0; rc=$?
  [ $rc = 75 ] && { say "REPROOF_NO: lock $BOX stayed busy for 90 s"; exit 10; }
  [ $rc = 0 ] || exit $rc
  recs=""
  for L in $LABELS; do
    mkdir -p $D/out/$L
    scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ || say "no record of $L"
    scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-w$CLIP.json $D/out/$L/ 2> /dev/null
    recs="$recs $D/out/$L/$L-$CLIP.json"
  done
  python3 - $TWIN $recs > $D/REPROOF.txt.new <<'PY' || { say "REPROOF_NO: the rows step failed"; exit 12; }
import json, os, sys
keys = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
recs = [(p, json.load(open(p))) for p in sys.argv[1:] if os.path.exists(p)]
twin = recs[0][1]
for p, r in recs:
    print(json.dumps({"record": p, "tree": r.get("tree", "")[:12], "job": r.get("job"), "call_s": r.get("call_s"),
                      "forwards": r.get("forwards"), "frames_shape": r.get("frames_shape"),
                      "step_t": r.get("step_t"), "marks": r.get("marks"), "host": r.get("host"),
                      "first_of_kind_in_process": r.get("first_of_kind_in_process"),
                      **{k: (r.get(k) if isinstance(r.get(k), dict) else str(r.get(k))[:16]) for k in keys},
                      "equal_to_twin": {k: r.get(k) == twin.get(k) for k in keys}}))
ok = len(recs) == len(sys.argv) - 1 >= 3 and all(r.get(k) == twin.get(k) for _, r in recs[1:] for k in keys)
print("BYTES_EQUAL" if ok else "BYTES_DIFFER", "row clips of %d job(s) against" % (len(recs) - 1), sys.argv[1])
PY
  grep -ahE 'job1594 .*(start|end) ' $(for L in $LABELS; do echo "$D/chain/${L#flashon-d26}1-*.log"; done) 2> /dev/null | cut -c1-200 | sed 's/^/LOAD /' >> $D/REPROOF.txt.new
  mv $D/REPROOF.txt.new $D/REPROOF.txt
  say "rows written: $(grep -a '^BYTES_' $D/REPROOF.txt | cut -c1-200)"
  exit 0 ;;
rows)
  [ -s $D/REPROOF.txt ] && { echo "t1594 rows: $D/REPROOF.txt is written"; exit 0; }
  echo "t1594 rows: waiting for $D/REPROOF.txt"; exit 1 ;;
finish)
  [ -n "${TTP_RESULT:-}" ] || { say "REPROOF_NO: TTP_RESULT is not set (finish is the wait's own step)"; exit 1; }
  if ! grep -aq '^BYTES_EQUAL ' $D/REPROOF.txt 2> /dev/null; then
    say "REPROOF_NO: the row clips are not byte-equal to blx04's (frames 0b9816e082610250, latent 9e4ba95f7a2ecf18). Rows:"
    grep -a -E '^(BYTES_|LOAD)' $D/REPROOF.txt 2> /dev/null | cut -c1-300
    grep -a '^{' $D/REPROOF.txt 2> /dev/null | python3 -c '
import json, sys
for l in sys.stdin:
    r = json.loads(l); print(r.get("job"), r.get("call_s"), r.get("equal_to_twin"), r.get("latent_sha256"), r.get("frames_sha256"), r.get("audio_sha256"))'
    exit 5
  fi
  F=${LABELS%% *}
  out=$(python3 $H/finish1594.py proof $D/REPROOF.txt $D/out/$F/$F-$CLIP.json $TIP $D 2>&1) \
    || { say "REPROOF_NO: proof text: $(echo "$out" | tail -n 3 | cut -c1-300)"; exit 6; }
  say "$(echo "$out" | tail -n 2 | cut -c1-300)"
  python3 $H/handoff1594.py prooftail $D >> $D/PROOF.txt || { say "REPROOF_NO: the second proof line failed"; exit 6; }
  put=$($H/ready1594.sh put 2>&1); echo "$put" | grep -q '^READY_PUT ' && $SSH $BOX "test -s $T/READY" \
    || { say "REPROOF_NO: READY is not on the box: $(echo "$put" | tail -n 2 | cut -c1-300)"; exit 7; }
  say "$(echo "$put" | grep '^READY_PUT ')"
  (cd /home/smarton/fasth3/tt-metal && $P/harness/bin/tp-commit "tt-project: t1594 READY marker text of the yyz2-d26u08 lane

Co-Authored-By: Claude <noreply@anthropic.com>" tt-project/t1594/READY) > $D/ready.commit 2>&1 \
    || { say "REPROOF_NO: READY is on the box, its text is not committed: $(tail -n 1 $D/ready.commit | cut -c1-200)"; exit 7; }
  [ -e $D/rows.noted ] || { $TTP note "$(cat $D/ROWSNOTE.txt)" > /dev/null 2>&1 && touch $D/rows.noted; }
  [ -e $D/ready.noted ] || { $TTP note "READY: yyz2-d26u08, lane folder $T, marker file $T/READY (lock yyz2-d26u08). The box's build is at ltx-rt commit https://github.com/tenstorrent/tt-metal/commit/ba296b215de653fbed0076d0a75e3e1915e176db, not at the tip. The Flash proof clip equals blx04's bytes in two jobs (FastH3 task #1594: https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1594).
$(cat $D/READY.txt)" > /dev/null 2>&1 && touch $D/ready.noted; }
  ev="READY marker $T/READY on yyz2-d26u08 written $(TZ=America/Toronto date '+%H:%M EST'); $(sed -n 2p $D/PROOF.txt | cut -c1-300)"
  [ -e $D/receipt.done ] || { $TTP obligation receipt o634 "$ev" > $D/receipt.log 2>&1 && touch $D/receipt.done; }
  [ -e $D/o639.done ] || { $TTP obligation progress o639 "$ev" > $D/o639.log 2>&1 && touch $D/o639.done; }
  python3 $H/handoff1594.py ready $D "$TTP_RESULT.new" && mv "$TTP_RESULT.new" "$TTP_RESULT" \
    || { say "REPROOF_NO: READY is written, the hand-off text failed"; exit 6; }
  say "REPROOF_OK READY is written, hand-off at $TTP_RESULT"
  exit 0 ;;
*) sed -n 2,12p "$0"; exit 2 ;;
esac
