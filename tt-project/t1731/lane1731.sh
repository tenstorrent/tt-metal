#!/bin/bash
# FastH3 task 1731, blx04 side: the device jobs of the yyz2-d35u02 set-up, one at a time under `ttp lock yyz2-d35u02`:
#   cache  at most two build jobs (label flashon-d35c: the six Flash DiT leaves and the kernel cache; the label's job
#          also renders the clip)
#   proof  the proof clip twice (labels flashon-d35p and flashon-d35q, one job of 300 s each) and the rows against
#          the twin from blx04: $D/PROOF.txt ends with BYTES_EQUAL|BYTES_DIFFER and REPEAT_EQUAL|REPEAT_DIFFER
#   all    waits for the set-up's PROOF_READY, then cache, then proof
# Each job queues on the lock all projects share (a waiting FastH3 job is what Quad's soak 15777 yields to); the job
# script's first step on the box, before any device open, is its own look that no process of anyone works there.
# While a job waits or runs, a holder or waiter of another project other than that soak (gate1731.sh quad) ends it
# (job1731.sh stop; a waiting one leaves the queue) and the lane ends: we wait for Quad's word. Fewer than 32 chips, a
# hung job or another project's process on the box under our lock: the lane ends, one line for Quad in
# $D/chain/QUAD_LINE.txt, no reset, no repair, no kill. Each job's seconds go to fasth3-box-hours.
# After the rows `all` runs finish1731.sh (USABLE and READY, the lanes row, the ROWS note) when both lines say EQUAL.
# While the lane holds or wants the device, $D/chain/device-wants keeps setup1731.sh's CPU steps off the host.
# Exit: 0 rows written; 10 the lock was not granted; 11 chips; 12 a job failed; 13 no DiT cache; 14 no PROOF_READY;
# 15 another project's process on the box under our lock (nothing opened); 16 another project's test holds or wants
# the box; 17 a job hung past its budget.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02
D=/home/smarton/fasth3/data/t1731; TTP=$P/harness/bin/ttp; QS=/home/smarton/quad/results/yyz2-803/box-status.tsv
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
PLAN=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44; CLIP=ex4s-n243-f6-e-s44
TWIN=${T1731_TWIN:-/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-$CLIP.json}   # blx04 job 343 (tree 14036f3c9c2f)
CL=flashon-d35c; PL=flashon-d35p; QL=flashon-d35q
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*"; }
mkdir -p $D/chain
trap 'rm -f $D/chain/device-wants' EXIT
fail() {  # fail <tag> <rc>: the first error line and the last 20 lines of a failed job's log
  say "LANE_NO: job $1 rc=$2; its first error line, then the log's last 20 lines:"
  grep -a -m 1 -E 'error|Error|FAILED|Traceback|refus|CHIPS' $D/chain/$1.log | cut -c1-300
  tail -n 20 $D/chain/$1.log | cut -c1-300
  if [ "$2" = 4 ]; then
    quadline "FastH3 task 1731 job $1 opened nothing: $(grep -a -m 1 CHIPS $D/chain/$1.log | cut -c1-160); no reset or repair by us, we stay off until your word"
  fi
}
quadline() { echo "yyz2-d35u02, $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'): $* [Authored by AI]" > $D/chain/QUAD_LINE.txt; }
waitgate() {  # the box's reach and occupancy (with the lock shared the gate reads nothing else); up to 30 min
  local i
  for i in $(seq 60); do
    if $P/t1731/gate1731.sh > $D/chain/gate.out 2>&1; then touch $D/chain/device-wants; return 0; fi
    rm -f $D/chain/device-wants
    [ $i = 1 ] && say "waiting for $BOX: $(tail -n 1 $D/gate.log | cut -c1-220)"
    sleep 30
  done
  say "LANE_NO: $BOX not free after 30 min: $(tail -n 1 $D/gate.log | cut -c1-220)"; return 75
}
job() {  # job <tag> <budget> <label> [tasks file]: one device job under its own hold of the shared lock
  local rc n pid i st now qw
  for i in $(seq 6); do   # six waits of at most 600 s on the lock, then the lane ends (no endless retry)
    waitgate || return 75
    $TTP lock --timeout 600 $BOX -- $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1731.sh flash $1 $2 $3 $PLAN ${4:-} > $D/chain/$1.log 2>&1 &
    pid=$!; st=; qw=
    while kill -0 $pid 2> /dev/null; do
      sleep 20; now=$(date +%s)
      [ -z "$st" ] && grep -aq "start $1: label" $D/chain/$1.log && st=$now
      if $P/t1731/gate1731.sh quad > /dev/null 2>&1; then
        qw=1; say "another project holds or wants $BOX ($(tail -n 1 $D/gate.log | cut -c1-200)): ending job $1"
        if [ -n "$st" ]; then $SSH $BOX $T/bin/job1731.sh stop $1 >> $D/chain/$1.stop 2>&1
        else kill $pid 2> /dev/null; fi   # our own waiting `ttp lock`, by its pid: it leaves the queue
        break
      fi
      if [ -n "$st" ] && [ $((now - st)) -gt $(($2 + 150)) ]; then
        say "LANE_NO: job $1 still runs $((now - st)) s after its start (budget $2 s): hung. No kill and no reset by us; its hold of the lock stays."
        tail -n 6 $D/chain/$1.log | cut -c1-300
        quadline "FastH3 task 1731 job $1 hangs $((now - st)) s after its start (budget $2 s) with the device open; no kill, no reset and no repair by us, nothing more of ours runs there until your word"
        return 17
      fi
    done
    wait $pid; rc=$?
    n=$(grep -a -oE 'end .* after [0-9]+ s' $D/chain/$1.log | grep -oE '[0-9]+ s' | tail -n 1 | cut -d' ' -f1)
    [ -n "$n" ] && $P/harness/bin/fasth3-box-hours add $BOX 1731 $n "$3 job $1 (rc $rc)" > /dev/null 2>&1
    [ -n "$qw" ] && return 16
    [ $rc = 75 ] || return $rc
    if grep -aq 'another project works on the box' $D/chain/$1.log; then
      say "LANE_NO: our lock was granted while a process of another project was on $BOX; nothing opened, lock released:"
      grep -aE '^(open|name|other) [0-9]+ ' $D/chain/$1.log | head -n 8 | cut -c1-200
      quadline "our lock yyz2-d35u02 was granted for FastH3 task 1731 job $1 while these processes ran on the box: $(grep -aE '^(open|name|other) [0-9]+ ' $D/chain/$1.log | head -n 4 | cut -c1-150 | tr '\n' ';') we opened no device and released the lock; the lock does not yet keep our two projects apart; we wait for your second note"
      return 15
    fi
    say "job $1 not started (75), wait $i of 6: $(tail -n 1 $D/chain/$1.log | cut -c1-200)"
    sleep 2
  done
  return 75
}
leaves() { $SSH $BOX "[ \$(ls $T/cache/dit/minimax-h3 2> /dev/null | wc -l) -ge 6 ]"; }
cache() {
  local i=0 tag rc
  $SSH $BOX "test -e $T/out/$CL/done" && { say "CACHE_OK $CL: done already"; return 0; }
  while [ $i -lt 2 ]; do
    i=$((i + 1)); tag=c$i-$(date -u +%H%M%S)
    say "$CL: build job $tag"
    job $tag 570 $CL build.env; rc=$?
    grep -ahE 'job1731 .*(start|end) ' $D/chain/$tag.log | cut -c1-200 | sed 's/^/LOAD /'
    $SSH $BOX "test -e $T/out/$CL/done" && { say "CACHE_OK $CL: built in $i jobs"; return 0; }
    { [ $rc = 0 ] || [ $rc = 7 ]; } && continue
    fail $tag $rc
    [ $rc = 4 ] && return 11
    [ $rc = 75 ] && return 10
    [ $rc -ge 15 ] && [ $rc -le 17 ] && return $rc
    return 12
  done
  leaves && { say "CACHE_OK $CL: six leaves after 2 build jobs, the label's clip not rendered"; return 0; }
  say "LANE_NO: $CL not done after 2 build jobs (the cap)"; return 12
}
proof() {
  local tag rc L recs
  leaves || { say "LANE_NO: no DiT cache on $BOX"; return 13; }
  for L in $PL $QL; do
    $SSH $BOX "test -e $T/out/$L/done" && continue
    tag=${L#flashon-d35}1-$(date -u +%H%M%S); say "$L: proof job $tag"
    job $tag 300 $L; rc=$?
    grep -ahE 'job1731 .*(start|end) ' $D/chain/$tag.log | cut -c1-200 | sed "s/^/LOAD $L /" | tee -a $D/chain/proof.load
    [ $rc = 0 ] || { fail $tag $rc; [ $rc = 4 ] && return 11; [ $rc = 75 ] && return 10; [ $rc -ge 15 ] && [ $rc -le 17 ] && return $rc; return 12; }
  done
  recs=""
  for L in $PL $QL $CL; do   # the two proof renders; the build label's clip as one more row
    mkdir -p $D/out/$L
    scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-$CLIP.json $D/out/$L/ 2> /dev/null || { say "no record of $L"; continue; }
    scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$L/$L-w$CLIP.json $D/out/$L/ 2> /dev/null
    recs="$recs $D/out/$L/$L-$CLIP.json"
  done
  T1731_PL=$PL T1731_QL=$QL python3 -I - $TWIN $recs > $D/PROOF.txt.new <<'PY' || { say "LANE_NO: the rows step failed"; return 12; }
import json, os, sys
keys = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
pl, ql = os.environ["T1731_PL"], os.environ["T1731_QL"]
recs = [(p, json.load(open(p))) for p in sys.argv[1:] if os.path.exists(p)]
twin = recs[0][1]
for p, r in recs:
    print(json.dumps({"record": p, "tree": r.get("tree", "")[:12], "job": r.get("job"), "call_s": r.get("call_s"),
                      "forwards": r.get("forwards"), "frames_shape": r.get("frames_shape"),
                      "step_t": r.get("step_t"), "host": r.get("host"),
                      "first_of_kind_in_process": r.get("first_of_kind_in_process"),
                      **{k: (r.get(k) if isinstance(r.get(k), dict) else str(r.get(k))[:16]) for k in keys},
                      "equal_to_twin": {k: r.get(k) == twin.get(k) for k in keys}}))
def rec(label):
    for p, r in recs[1:]:
        if "/" + label + "/" in p:
            return r
a, b = rec(pl), rec(ql)
eq = a is not None and all(a.get(k) is not None and a.get(k) == twin.get(k) for k in keys)
rep = a is not None and b is not None and all(a.get(k) is not None and a.get(k) == b.get(k) for k in keys)
print("BYTES_EQUAL" if eq else "BYTES_DIFFER", "proof clip", pl, "against", sys.argv[1])
print("REPEAT_EQUAL" if rep else "REPEAT_DIFFER", pl, "against", ql)
PY
  cat $D/chain/proof.load >> $D/PROOF.txt.new 2> /dev/null
  mv $D/PROOF.txt.new $D/PROOF.txt
  say "rows written: $(grep -aE '^(BYTES|REPEAT)_' $D/PROOF.txt | tr '\n' ' ' | cut -c1-300)"
}
case ${1:-} in
cache) cache ;;
proof) proof ;;
all)
  i=0
  until [ -e $D/PROOF_READY ]; do
    i=$((i + 1))
    if [ -s "${T1731_SETUP_RC:-/nonexistent}" ] || [ $i -gt 120 ]; then say "LANE_NO: the set-up ended or 60 min passed with no PROOF_READY"; exit 14; fi
    sleep 30
  done
  cache; rc=$?; [ $rc = 0 ] || { say "LANE_END rc $rc"; exit $rc; }
  proof; rc=$?
  if [ $rc = 0 ]; then $P/t1731/finish1731.sh 2>&1 | cut -c1-400; say "finish1731 rc ${PIPESTATUS[0]}"; fi
  say "LANE_END rc $rc"; exit $rc ;;
*) sed -n 2,21p "$0"; exit 2 ;;
esac
