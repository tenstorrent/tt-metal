#!/bin/bash
# chain1716f2.sh: task 1716's device before/after pair on f201 (160 W limit) through its broker (the 16:02 PST 12-12
# update: the pair does not wait for blx04, which the serving project holds). One job at a time under `ttp lock f201`,
# behind the gate of t1597 and the serving project's warm-cover check (both read right before each submit: no pass, no
# submit), each job preemptable and 600 s at most. A job p<i> runs both arms in one broker job (job1716f.sh: before =
# tree 2714361fe8e8, after = tree 2e1ce1686eb7, 280 s an arm), each arm one process with the plan a5-s42,a5-s42,a8-s42,
# anc-s42: a first request, the same again, a new soundtrack, and the twin with no audio ref while time is left.
# A pair is whole when both arms of one job have their three audio-ref requests. After each whole pair: the judge
# (judge1716.py <before> <after> f201) writes DEVICE-ROWS-1716.tsv, the ROWS note goes out, and f201/PAIR-<n> holds the
# verdict. The first whole pair is also the warm-up of the box; a second one is run to confirm, then the chain ends.
# If two jobs with both arms give no whole pair, each arm gets broker jobs of its own (q<i>b, q<i>a, 570 s), back to back.
# Whichever box takes the two-arm job first counts: once f201 accepts a job the blx04 chain is stopped; if blx04's
# chain got its job B accepted first, this chain ends without a submit. Ends with $F/CHAIN-END (one line).
# Launch: ttp detach t1716-f201c --idle-ok "waits on the f201 broker" -- bash /home/smarton/fasth3/data/t1716/job/chain1716f2.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1716
D=/home/smarton/fasth3/data/t1716; F=$D/f201; ME=$D/job/chain1716f2.sh; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
BLOG=/home/smarton/fasth3/data/box-hours/2026-12-12.tsv
B4RCF=$D/blx04/CHAIN-RC  # the rc file of the blx04 chain now running, written at its launch
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "chain1716f2 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
if [ "${1:-}" = _job ]; then
  shift; tag=$1; mode=$2; plan=$3
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$F/chain1716f2.state; CHAIN_LOG=$F/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  CHAIN_BOX=f201; CHAIN_TASK=1716
  if [ -z "$(_chain_last "$tag" | cut -f2)" ]; then
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
    # the serving project's read-only check, right before the submit (chain_job reads it once more for CHAIN_BOX=f201)
    w=$($P/harness/bin/fasth3-warm-cover $BOX 2>&1 | tail -n 1); wrc=${PIPESTATUS[0]}
    echo "WARMCOVER rc=$wrc $w"
    [ $wrc = 0 ] || { echo "GATE warm-cover check says no (rc $wrc): $w"; exit 77; }
  fi
  chain_job $tag $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$Q/job1716f.sh $tag $mode $plan'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1716|ARM1716|RESULT1716|T1707 (load|loaded|build|clip|warn|stop|end)|Error|TT_THROW|TT_FATAL' | tail -n 40 | cut -c1-400; echo RESULT \$(cat $Q/res/$tag 2> /dev/null || echo none)") || exit 255
  echo "$out"
  case $(echo "$out" | grep -a '^RESULT ' | tail -n 1) in
  "RESULT DONE"*) exit 0 ;;
  "RESULT STOPPED"*) exit 7 ;;
  "RESULT REFUSED busy"*) exit 76 ;;
  "RESULT REFUSED chips"*) exit 9 ;;
  "RESULT REFUSED"*) exit 3 ;;
  "RESULT FAILED"*) exit 6 ;;
  *) exit 8 ;;
  esac
fi
wait_line() {  # wait_line <start epoch> <why>: a wait over 5 min for the box goes in the box log
  local m=$(( ($(date +%s) - $1) / 60 ))
  [ $m -ge 5 ] || return 0
  printf 'WAIT\t%s\t1716\tf201\t%s\t%s\n' "$(TZ=America/Los_Angeles date -d @$1 '+%H:%M PST')" "$m" "$2" >> $BLOG
}
accepted() { awk -F'\t' -v k="$1" '$1 == k && $2 == "job" { f = 1 } END { exit !f }' $2 2> /dev/null; }
end() { say "CHAIN1716F2 $*"; echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" > $F/CHAIN-END; }
FIRST=; ROUTE=
first_job() {  # once, when f201 has accepted this chain's first job: the note to sulphur, the wait line since 15:56 PST, the blx04 chain's end
  [ -z "$FIRST" ] || return 0
  FIRST=1
  local w0; w0=$(TZ=America/Los_Angeles date -d '2026-12-12 15:56' +%s)
  printf 'WAIT\t15:56 PST\t1716\tblx04\t%s\t%s\n' "$(( ($(date +%s) - w0) / 60 ))" "the serving project holds the project host's galaxy (its hold file, its task 10416): job B refused there; the pair went to f201 ($1)$ROUTE" >> $BLOG
  $P/harness/bin/ttp note --to sulphur "FastH3 task 1716 has a job on f201's broker from now (tag $1): the device before/after pair of audio-ref cut 2, ltx-rt 2714361fe8e8 against 2e1ce1686eb7, a first+last clip with an audio ref, 3 to 8 clips an arm. Preemptable, 600 s at most a job, up to 4 jobs, one at a time, each sent only after your warm-cover check and the gate pass; a user job takes the box back at once. Nothing to do on your side. [Authored by AI]" > $F/sulphur-note.log 2>&1 || say "note to sulphur rc $?: $(tail -n 1 $F/sulphur-note.log | cut -c1-200)"
  if ! accepted B.1 $D/blx04/chain1716b.state; then
    $P/harness/bin/ttp detach --stop $(cat $B4RCF) --why "f201 took task 1716's two-arm job first (16:02 PST update)" > $F/blx04-stop.log 2>&1
    say "blx04 chain stopped (rc $?): $(tail -n 1 $F/blx04-stop.log | cut -c1-200)"
  fi
}
job() {  # job <tag> <mode> <plan>: 0 done, 7 stopped on time, 6/3/8/9/91 failed, 75/76/77 box busy or held, 78 blx04 took the job, 255 ssh lost
  local tag=$1 rc n=0 g= glast= g0= lp
  while :; do
    if [ -z "$FIRST" ] && accepted B.1 $D/blx04/chain1716b.state; then say "$tag: blx04's broker took job B first: nothing sent here"; return 78; fi
    $P/harness/bin/ttp occupancy $BOX --step test > $F/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      if accepted $tag $F/chain1716f2.state || g=$($P/t1597/gate1597.sh check); then
        $P/harness/bin/ttp lock --timeout 1500 $BOX -- bash $ME _job "$@" > $F/$tag.log 2>&1 &
        lp=$!
        while [ -e /proc/$lp ]; do accepted $tag $F/chain1716f2.state && first_job $tag; sleep 15; done
        wait $lp; rc=$?
      else
        echo "GATE $g" > $F/$tag.log; rc=77
      fi
      if [ $rc = 77 ]; then
        g=$(grep -a '^GATE ' $F/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || say "$tag: no job sent: $g; a read every 2 min"
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        [ $(($(date +%s) - g0)) -ge ${T1716_GATE_MAX:-10800} ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      [ -n "$g0" ] || g0=$(date +%s); glast="the f201 lock is held by another FastH3 task"
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $F/$tag.occ | cut -c1-200); again in 1 min"; rc=75
      [ -n "$g0" ] || g0=$(date +%s); glast="a live stream holds f201 (occupancy check)"
    fi
    n=$((n + 1)); [ $n -ge 60 ] && break
    sleep 60
  done
  [ -z "$g0" ] || wait_line $g0 "${glast:-f201 busy}"
  accepted $tag $F/chain1716f2.state && first_job $tag
  say "$tag rc=$rc: $(grep -a . $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-300)"
  return $rc
}
fetch() {  # fetch <label>: the label's rows from the box
  local label=$1 n
  mkdir -p $D/out/$label
  for n in 1 2 3; do
    $SSH $BOX "cat $Q/out/$label/results.jsonl 2> /dev/null" > $D/out/$label/results.jsonl.tmp && break
    sleep 30
  done
  [ -s $D/out/$label/results.jsonl.tmp ] && mv $D/out/$label/results.jsonl.tmp $D/out/$label/results.jsonl
}
have() { [ "$(grep -ac '"frames_sha256": "' $D/out/$1/results.jsonl 2> /dev/null)" -ge 3 ] 2> /dev/null && ! grep -aq '"event": "clip_failed"' $D/out/$1/results.jsonl; }
clips() { grep -ac '"frames_sha256": "' $D/out/$1/results.jsonl 2> /dev/null || true; }
twin() {  # twin <before label>: its first clip against job 591's first clip (blx04, the same tree) by the hashes of the bytes
  $PY - $D/out/$1/results.jsonl $D/out/w1-before/results.jsonl <<'PYEOF' 2>&1 | tail -n 1
import json, sys
def first(p):
    for l in open(p, errors="replace"):
        try: r = json.loads(l)
        except ValueError: continue
        if r.get("frames_sha256"): return r
    return {}
a, b = first(sys.argv[1]), first(sys.argv[2])
ks = ("latent_sha256", "frames_sha256", "audio_sha256")
print("first clip against its twin of job 591 (blx04): " + ", ".join(f"{k[:-7]} {'equal' if a.get(k) and a.get(k) == b.get(k) else 'DIFFER ' + str(a.get(k))[:12] + ' here, ' + str(b.get(k))[:12] + ' there'}" for k in ks))
PYEOF
}
NP=0
judge() {  # judge <before label> <after label> <how the pair ran>: the rows file, the ROWS note, PAIR-<n>
  local line rc tw; NP=$((NP + 1))
  line=$($PY $D/job/judge1716.py $1 $2 f201 2>&1 | tail -n 1); rc=${PIPESTATUS[0]}
  tw=$(twin $1)
  say "judge rc $rc (pair $NP): $line; $tw"
  cp $D/DEVICE-ROWS-1716.tsv $F/DEVICE-ROWS-pair$NP.tsv 2> /dev/null
  $P/harness/bin/ttp note "ROWS /home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv (f201 at its 160 W limit, pair $NP, $3): $line; $tw" || true
  echo "judge=$rc before=$1 after=$2 how=$3" > $F/PAIR-$NP
  $P/harness/bin/ttp progress report result --key t1716-pair "pair $NP on f201 judged, rc $rc: $(echo "$line" | cut -c1-160)" > /dev/null 2>&1 || true
  LASTJ="judge=$rc before=$1 after=$2"
}
mkdir -p $F/res $D/out; rm -f $F/CHAIN-END $F/PAIR-*
route_wait() {  # the route to f201 (the Mac bridge, down since 16:15 PST 12-12) is not ours: no ssh while the occupancy read says the box cannot be read
  local t0 n=0 rc; t0=$(date +%s)
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $F/route.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      timeout 25 $SSH -o ConnectTimeout=12 $BOX true > $F/route.ssh 2>&1 && break
      rc="ssh: $(tail -n 1 $F/route.ssh | cut -c1-120)"
    fi
    [ $n = 0 ] && say "route to f201 not usable yet (occupancy rc or ssh: $rc): a read every 3 min, at most ${T1716_ROUTE_MAX:-10800} s"
    n=$((n + 1))
    [ $(($(date +%s) - t0)) -ge ${T1716_ROUTE_MAX:-10800} ] && return 1
    sleep 180
  done
  if [ $n -gt 0 ]; then
    say "route to f201 back after $n reads"
    wait_line $t0 "the route to f201 was down (the Mac bridge, since 16:15 PST)"
    ROUTE="; the route to f201 was down from 16:15 PST (the Mac bridge) to $(TZ=America/Los_Angeles date '+%H:%M PST')"
  fi
}
if [ ! -e $F/STAGED ]; then
  route_wait || { end "judge=none HELD: no route to f201 for ${T1716_ROUTE_MAX:-10800} s (the Mac bridge), nothing staged, nothing sent"; exit 75; }
  bash $D/job/stage1716f2.sh > $F/stage.log 2>&1 || { end "judge=none FAILED staging: $(head -c 200 $F/STAGE-FAILED 2> /dev/null)"; exit 6; }
fi
say "staged: $(cat $F/STAGED)"
PLAN=${T1716_PLAN:-a5-s42,a5-s42,a8-s42,anc-s42,a5-s43,anc-s43,a5-s44,anc-s44}  # judged: the first three; then the twin and seeds 43, 44 with their twins while time is left (message id 5048)
FAILS=0; LOST=0; LASTJ=
run() {  # run <tag> <mode>: one job; sets RC; ends the chain on a held box, a lost route or a second failure
  local tag=$1 mode=$2 arm
  while :; do
    job $tag $mode $PLAN; RC=$?
    echo "$(TZ=America/Los_Angeles date '+%H:%M PST') rc=$RC $(grep -a '^RESULT ' $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-200)" > $F/res/$tag
    [ $RC = 78 ] && { end "${LASTJ:-judge=none} blx04 took job B first: read $D/blx04/CHAIN-END"; exit 0; }
    case $mode in both) for arm in before after; do fetch $tag-$arm; done ;; *) fetch $tag-$mode ;; esac
    case $RC in
    0 | 7) return 0 ;;
    75 | 76 | 77) end "${LASTJ:-judge=none} HELD at $tag (rc $RC): f201 busy or held"; exit 75 ;;
    255) LOST=$((LOST + 1)); [ $LOST -ge 4 ] && { end "${LASTJ:-judge=none} FAILED: the route to f201 was lost 4 times, last at $tag"; exit 6; }; sleep 120 ;;
    *) FAILS=$((FAILS + 1))
       [ $FAILS -ge 2 ] && { end "${LASTJ:-judge=none} FAILED at $tag (rc $RC), second failure: $(grep -aE 'Error|TT_THROW|TT_FATAL|REFUSED|missing' $F/$tag.log | head -n 1 | cut -c1-200)"; exit 6; }
       return 0 ;;
    esac
  done
}
WHOLE=0; PART=0; i=0
while [ $i -lt ${T1716_MOST:-4} ]; do
  i=$((i + 1)); run p$i both
  if have p$i-before && have p$i-after; then
    WHOLE=$((WHOLE + 1)); say "p$i whole: $(clips p$i-before) + $(clips p$i-after) clip rows"
    judge p$i-before p$i-after "both arms in one broker job, $(awk -F'\t' -v k=p$i '$1 == k && $2 == "job" { j = $3 } END { print j }' $F/chain1716f2.state)"
    [ $WHOLE -ge 2 ] && break
  else
    PART=$((PART + 1)); say "p$i not whole (rc $RC): $(clips p$i-before) + $(clips p$i-after) clip rows"
    [ $WHOLE = 0 ] && [ $PART -ge 2 ] && break
  fi
done
if [ $WHOLE -ge 1 ]; then end "$LASTJ DONE: $WHOLE whole pairs of $i jobs sent (one broker job, both arms)"; exit 0; fi
# both arms do not fit one job: each arm in jobs of its own, back to back; an arm's first job with three rows is its row set
QB=; QA=
for i in 1 2 3; do
  [ -z "$QB" ] && { run q${i}b before; have q${i}b-before && QB=q${i}b-before; }
  [ -z "$QA" ] && { run q${i}a after; have q${i}a-after && QA=q${i}a-after; }
  [ -n "$QB" ] && [ -n "$QA" ] && break
done
if [ -n "$QB" ] && [ -n "$QA" ]; then
  judge $QB $QA "an arm a broker job, back to back: both arms did not fit one 570 s job"
  end "$LASTJ DONE: pair $QB $QA (an arm a broker job)"; exit 0
fi
end "judge=none FAILED: no whole pair; before '${QB:-none}', after '${QA:-none}'; partial rows in $D/out"
exit 6
