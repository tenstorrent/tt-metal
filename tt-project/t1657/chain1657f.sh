#!/usr/bin/env bash
# t1657, blx04 side: the one timed ErosMax job on f201 (route change of 12-09 17:32 PST), start to FIRST line.
#   ttp detach t1657-f201 --idle-ok "waits on the f201 broker" -- tt-project/t1657/chain1657f.sh
# Steps: the staged files are whole; the gate of t1597 says GO (a BUSY is waited out, never passed); then, under
# `ttp lock f201` and right before the submit: `ttp occupancy f201 --step test`, 32 chips, the gate again, one note to
# the serving project; the job goes in by tt-project/t1597/submit1597.sh (f201's broker, preemptable, 600 s, budget
# 570 s) with plan s7,s9,t7,k (the rule's arms first; K, the control job 485 already measured, is what a short job
# loses); the chips are read again after it; the rows come back to blx04, RULE-cb.md is checked for its bytes, the
# judge runs and one `FIRST:` note goes out. A chip count under 32 before or after the job: Quad is told with the time
# and the job does not count (exit 9). One job only: a rerun adopts the recorded job (chainlib) and sends nothing new.
# We reset nothing, write no chip and touch nothing of the serving project's or Quad's.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201
D=/home/smarton/fasth3/data/t1657; C=$D/chain-f201
TAG=${T1657_TAG:-t1657-cb-1}; LABEL=t1657-cb; PLAN=s7,s9,t7,k; RULE=f45b9449f667
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"; TTP=$P/harness/bin/ttp
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
now() { TZ=America/Toronto date '+%H:%M EST'; }
mkdir -p $C

if [ "${1:-}" = _job ]; then  # inside `ttp lock f201`
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$C/chain.state; CHAIN_LOG=$C/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=1; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  submit() { $P/t1597/submit1597.sh "$@" > $C/submit.out 2>&1; local rc=$?; grep -av '^GATE ' $C/submit.out; return $rc; }
  if [ -z "$(_chain_last "$TAG" | cut -f2)" ]; then
    $TTP occupancy $BOX --step test > $C/occupancy.out 2>&1 || { echo "OCCUPIED $(tail -n 1 $C/occupancy.out | cut -c1-160)"; exit 75; }
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
    chips=$($SSH $BOX "$T/bin/job1597.sh chips" 2>&1 | grep -ao 'CHIPS [0-9]* of 32.*' | tail -n 1); echo "BEFORE ${chips:-no chip read}"
    case $chips in "CHIPS 32 of 32"*) ;; CHIPS*) exit 9 ;; *) exit 255 ;; esac
    if [ ! -e $C/sulphur-noted ]; then
      $TTP note --to sulphur "FastH3 task 1657 sends one device job to f201 (om-f2-gbh01) at $(now), through f201's broker under ttp lock f201: preemptable, at most 600 s, one job only. It renders ErosMax 8+3 start-picture clips (10 s, 1344x768, tree 48f9f6a47a13) to time the frames callback of your server releases f24efa8d53ce and 7e905fb9e66c against each other, from our own copies of your code. v1t.safetensors is read in place from your store; nothing of yours is written, no reset, no chip write. Your worker preempts it whenever you need the box. [Authored by AI]" > $C/sulphur-noted 2>&1
      echo "note to sulphur: rc=$? $(grep -aoE '[0-9a-f]{16}' $C/sulphur-noted | head -n 1)"
    fi
  fi
  chain_job $TAG submit $TAG 570 $LABEL $PLAN t1657.env; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && { cut -c1-240 $C/submit.out | tail -n 5; exit 91; }
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1597 |T1205 |T1597 |CHIPS|Error|Traceback' | tail -n 45 | cut -c1-260; echo RESULT \$(cat $T/jobs/$TAG/result 2> /dev/null || echo none); echo AFTER \$($T/bin/job1597.sh chips 2>&1 | grep -ao 'CHIPS [0-9]* of 32.*' | tail -n 1)") || exit 255
  echo "$out"
  echo "JOBID $CHAIN_JOB_ID"
  case $(echo "$out" | grep -a '^RESULT ' | tail -n 1) in
    "RESULT DONE"*) exit 0 ;; "RESULT STOPPED"*) exit 7 ;; "RESULT REFUSED busy"*) exit 76 ;;
    "RESULT REFUSED chips"*) exit 9 ;; "RESULT REFUSED"*) exit 3 ;; "RESULT FAILED"*) exit 6 ;; *) exit 8 ;;
  esac
fi

[ -e $C/done ] && { say "CHAIN_DONE already: $(head -c 300 $C/first.txt 2> /dev/null)"; exit 0; }
$P/t1657/stage1657f.sh check > $C/stage.out 2>&1 || { say "STAGE_NOT_WHOLE $(tail -n 1 $C/stage.out)"; exit 3; }
jrc=75; tries=0
while [ $tries -lt 90 ]; do  # a minute between reads, 90 minutes at most
  tries=$((tries + 1))
  g=$($P/t1597/gate1597.sh check); grc=$?
  if [ $grc != 0 ]; then say "gate: $(echo "$g" | cut -c1-200)"; sleep 60; continue; fi
  say "gate: $(echo "$g" | cut -c1-200); asking for the lock"
  $TTP lock --timeout 1500 $BOX -- $P/t1657/chain1657f.sh _job > $C/job.out 2>&1; jrc=$?
  say "job step rc $jrc: $(grep -a 'broker job\|^RESULT\|^BEFORE\|^AFTER\|^OCCUPIED\|^GATE' $C/job.out | tail -n 5 | cut -c1-200 | tr '\n' ';')"
  case $jrc in 75|76|77|255) sleep 60 ;; *) break ;; esac
done
grep -a 'T1205 \|job1597 \|T1597 \|^RESULT\|^AFTER\|^BEFORE' $C/job.out | cut -c1-260 | tail -n 60
# the chips after the job: the broker's own health gate may reset the box right after a job, so a count under 32 is
# read again (5 times, 45 s apart, each under the lock) before it is called a drop
case $jrc in 0|3|6|7|8)
  after=$(grep -a '^AFTER ' $C/job.out | tail -n 1); n=0
  while [ "${after#AFTER CHIPS 32 of 32}" = "$after" ] && [ $n -lt 5 ]; do
    n=$((n + 1)); sleep 45
    after="AFTER $($TTP lock --timeout 300 $BOX -- $SSH $BOX "$T/bin/job1597.sh chips" 2>&1 | grep -ao 'CHIPS [0-9]* of 32.*' | tail -n 1)"
    say "chips read again ($n): $after"; echo "$after" >> $C/job.out
  done
  [ "${after#AFTER CHIPS 32 of 32}" = "$after" ] && jrc=9 ;;
esac
job=$(grep -a '^JOBID ' $C/job.out | tail -n 1 | cut -d' ' -f2)
PATHLINE="Path: f201's broker by tt-project/t1597/submit1597.sh under ttp lock f201 (broker job ${job:-none}, preemptable, 600 s limit, budget 570 s); f201 runs at a 160 W power limit, so these rows are not set beside another box's"
case $jrc in
  75|76|77|255)
    say "NO_JOB after $tries reads (last rc $jrc): the gate, the lock or the route kept it out"; exit 75 ;;
  9)
    when=$(now)
    if [ ! -e $C/quad-noted ]; then
      $TTP note --to Quad "f201 (om-f2-gbh01) read under 32 chips around FastH3's one device job of task 1657 at $when ($(grep -a '^BEFORE\|^AFTER' $C/job.out | tr '\n' ' ' | cut -c1-120); broker job ${job:-none sent}). We reset nothing and send no further job; the job's rows do not count. Reads are from sysfs only. [Authored by AI]" > $C/quad-noted 2>&1
    fi
    echo "FIRST: t1657 callback job on f201: a chip count under 32 at $when ($(grep -a '^BEFORE\|^AFTER' $C/job.out | tr '\n' ' ' | cut -c1-120)), so the job does not count; Quad is told. $PATHLINE." > $C/first.txt
    $TTP note "$(cat $C/first.txt)" > /dev/null 2>&1; say "$(cat $C/first.txt)"; : > $C/done; exit 9 ;;
esac
# the rows come back (also from a stopped or failed job: every clip is in clips.jsonl)
mkdir -p $C/out $C/joblog
rsync -a -e "$SSH" $BOX:$T/out/$LABEL/ $C/out/ > $C/fetch.log 2>&1; frc=$?
rsync -a -e "$SSH" --include='result' --include='*.log' --exclude='*' $BOX:$T/jobs/$TAG/ $C/joblog/ >> $C/fetch.log 2>&1
[ $frc = 0 ] || say "FETCH rc $frc (no rows folder?): $(tail -n 1 $C/fetch.log | cut -c1-200)"
res=$(cat $C/joblog/result 2> /dev/null || echo none)
case $res in DONE*|STOPPED*) ;; *)
  echo "--- the job's log: first error line, then its last 20 lines"
  grep -anE 'error|Error|FAILED|Traceback|refus' $C/joblog/flash.log 2> /dev/null | head -n 1 | cut -c1-300
  tail -n 20 $C/joblog/flash.log 2> /dev/null | cut -c1-300 ;;
esac
if git -C /home/smarton/fasth3/tt-metal diff --quiet $RULE -- tt-project/t1657/RULE-cb.md; then rule="RULE-cb.md unchanged since $RULE"; else rule="RULE-cb.md CHANGED since $RULE: no verdict"; fi
arms=$(python3 - $C/out/clips.jsonl <<'EOF'
import json, statistics, sys
by = {}
try:
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r.get("kind") == "timed":
            by.setdefault(r["arm"], []).append(r)
except OSError:
    pass
cells = []
for arm in ("K", "S7", "S9", "T7"):
    rs = by.get(arm, [])
    if not rs:
        cells.append(f"{arm} no timed clip")
        continue
    dec = [r["decode_profile"]["total"] for r in rs]
    load = [r["load1"] for r in rs]
    cells.append(f"{arm} decode {statistics.median(dec):.3f} s ({len(rs)} clips: {', '.join(f'{d:.3f}' for d in dec)}), "
                 f"wall {statistics.median([r['wall_s'] for r in rs]):.2f} s, callback {statistics.median([r.get('feed_s') or 0 for r in rs]):.3f} s, "
                 f"host load {min(load):.1f}-{max(load):.1f}")
print("; ".join(cells))
EOF
)
python3 $P/t1657/judge1657b.py $C/out/results.jsonl "f201 at 160 W" > $C/judge.out 2>&1; vrc=$?
cut -c1-300 $C/judge.out
verdict=$(grep -a '^FIRST: ' $C/judge.out | tail -n 1 | cut -c8-)
case "$rule" in *CHANGED*) verdict="no verdict ($rule)" ;; esac
echo "FIRST: t1657 callback job on f201, job verdict $res. Per arm: $arms. Judge (rc $vrc): ${verdict:-none}. $rule. $PATHLINE." | cut -c1-3600 > $C/first.txt
$TTP note "$(cat $C/first.txt)" > $C/first-note.out 2>&1; say "FIRST note rc $?"
cat $C/first.txt
: > $C/done
say "CHAIN_DONE job rc $jrc, judge rc $vrc"
exit 0
