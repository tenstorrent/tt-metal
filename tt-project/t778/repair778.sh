#!/bin/bash
# repair778.sh submit|probe|finish: the last step of task #778, model-free (coordinator update 00:38 PST 11-27:
# after the first clip, one board reset attempt on bh-glx-110-a06u08 inside one self-ending sbatch job of ours
# that holds the whole node; if that does not bring it back, leave it out and report fault, job ids and logs).
#   submit  (end of finish778.sh, once the clip is in) queues tt-project/exabox/jobs/repair-node.sh on the node
#           through submit.sh and writes the run's name to tt-project/t778/repair.run ("none: <why>" if nothing
#           could be submitted: then it goes straight to finish)
#   probe   exit 0 once that run ended (the second stage's retry_when), 1 while it has not
#   finish  reads the job's REPAIR_ lines, fills EXABOX.md and NOTES.md, commits, and writes the task's done
#           hand-off to $TTP_RESULT: the clip hand-off finish778.sh left in result-clip.json plus the repair result
# The node stays out of "auto" whatever the result; when the mesh opens again its .bad file is removed so that
# a job can name it (--node bh-glx-110-a06u08). Safe to run twice.
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/exabox; T=$ROOT/tt-project/t778; N=bh-glx-110-a06u08
H=exabox-login; F=/data/smarton/fasth3; RF=$T/repair.run; TTP=$ROOT/tt-project/harness/bin/ttp
# every ssh and rsync below goes over FastH3's one shared connection (user msg #1120, #818): rc 255 while it is down, never a retry loop
RES=${TTP_RESULT:-$T/result-final.json}; CONN=$ROOT/tt-project/harness/bin/fasth3-exabox-conn; SSH="$CONN ssh"
pst() { TZ=America/Los_Angeles date ${1:+-d "$1"} '+%H:%M %Z %m-%d'; }
case ${1:-} in
submit)
  if [ ! -s $RF ]; then
    out=$(timeout 280 $X/submit.sh $ROOT/tt-project/worktrees/t764tip $X/jobs/repair-node.sh --node $N --name repair --time 8 \
      --wait-node 10 --purpose "t778 board reset attempt on $N (chip 18 fails firmware init since job 239960)" 2>&1 < /dev/null); rc=$?
    run=$(sed -n 's/^run=//p' <<<"$out" | tail -1)
    if [ -n "$run" ]; then echo "$run" > $RF.tmp; else echo "none: submit.sh exit $rc: $(tail -2 <<<"$out" | tr '\n' ' ' | cut -c1-200)" > $RF.tmp; fi
    mv $RF.tmp $RF
  fi
  case $(cat $RF) in none:*) exec "$0" finish;; esac
  echo "[repair778] repair run $(cat $RF) is queued; the next stage waits for it"; exit 0;;
probe)
  [ -s $RF ] || { echo "[repair778] waits for the first clip (no repair run yet)"; exit 1; }
  case $(cat $RF) in none:*) exit 0;; esac
  timeout 40 $X/submit.sh status "$(cat $RF)" > /dev/null 2>&1 < /dev/null && exit 0
  echo "[repair778] waits for exabox run $(cat $RF)"; exit 1;;
finish) ;;
*) echo "usage: repair778.sh submit|probe|finish"; exit 5;;
esac
[ -s $T/result-clip.json ] || { echo "[repair778] no result-clip.json: finish778.sh has not passed yet"; exit 1; }
run=$(cat $RF 2>/dev/null); JOBR=; RESET=; OPEN=; CHIPS=; CLK=; D=
case $run in
  ''|none:*) WHY="no repair job could be submitted (${run#none: })";;
  *) D=/home/smarton/fasth3/data/exabox/$run; mkdir -p $D
    timeout 40 $X/submit.sh status $run > /dev/null 2>&1 < /dev/null || { echo "[repair778] run $run has not ended"; exit 1; }
    timeout 120 rsync -a --max-size=40m --exclude '*.bundle' --exclude home --exclude tmp -e "ssh $($CONN opts)" \
      $H:$F/runs/$run/ $D/ || { echo "[repair778] could not read the run folder from exabox"; exit 1; }
    L=$(ls $D/repair-*.log 2>/dev/null | sort -V | tail -1)
    if [ -n "$L" ]; then
      JOBR=${L##*repair-}; JOBR=${JOBR%.log}
      RESET=$(sed -n 's/.*REPAIR_RESET=//p' $L | tail -1); OPEN=$(sed -n 's/.*REPAIR_OPEN=//p' $L | tail -1)
      CHIPS=$(sed -n 's/.*REPAIR_CHIPS=//p' $L | tail -1); CLK=$(sed -n 's/.*REPAIR_AICLK=//p' $L | tail -1 | sed 's/ *$//')
    else
      JOBR=$(ls $D/job-*.rc 2>/dev/null | sed 's/.*job-//; s/\.rc//' | tail -1)
      WHY="the repair job did not reach its script ($(cat $D/run.rc 2>/dev/null | cut -c1-120); $(grep -hE 'refused|usable|unfit|state' $D/run.log 2>/dev/null | tail -1 | cut -c1-200))"
    fi
    Q=$(timeout 30 $SSH "squeue -h -u \$USER -o '%i %j' 2>/dev/null | grep -vi topology" 2>/dev/null < /dev/null)
    for j in $(ls $D/job-*.rc 2>/dev/null | sed 's/.*job-//; s/\.rc//'); do grep -q "^$j " <<<"$Q" && { echo "[repair778] job $j is still in squeue"; exit 1; }; done
    timeout 90 $X/submit.sh jobs > /dev/null 2>&1 < /dev/null; timeout 100 $X/submit.sh fetch $run > /dev/null 2>&1 < /dev/null;;
esac
FAULT="our job 239948 hung there in the weight upload (16 of 32 chips had missed the profiler's sync at its start) and was killed by its time limit; job 239960 then failed with 'Device 18 init: failed to initialize FW! Try resetting the board'. Logs: /home/smarton/fasth3/data/exabox/smoke6s-1127T072228 (quote: tt-project/t778/failed-239960.txt)"
if [ "$OPEN" = ok ]; then
  FIXED=1; timeout 30 $SSH "rm -f $F/nodes/$N.bad" < /dev/null 2>/dev/null
  case $RESET in ran) HOW="our job $JOBR reset the board (tt-smi -glx_reset)";; *) HOW="no reset by us (${RESET:-none}); the chips start again in our job $JOBR";; esac
  LINE="$N (bh_sc36_6) is back since $(pst): $HOW, chips $CHIPS before/after, clocks $CLK MHz, one 4x8 mesh open and close passed. It stays out of \`auto\` (H3 has not been rerun on it); a job can name it with \`--node $N\`. Fault of 23:42 PST 11-26: $FAULT."
  A06="Back but untested with H3: $N (bh_sc36_6). $HOW and one 4x8 mesh open passed; it is not picked automatically, a job can name it."
  PROB="$N (bh_sc36_6): $FAULT. Now: $HOW, and a 4x8 mesh opens and closes again (chips $CHIPS, clocks $CLK MHz). H3 has not been rerun there, so it stays out of the automatic list."
else
  FIXED=0
  case $RESET in ran) HOW="our job $JOBR reset the board (tt-smi -glx_reset) but the mesh still does not open (${OPEN:-not tried})";;
    not-run:*) HOW="our job $JOBR could not reset the board: ${RESET#not-run:}; the mesh open in that job: ${OPEN:-not tried}";;
    failed:*) HOW="tt-smi -glx_reset failed in our job $JOBR (exit ${RESET#failed:}); mesh open: ${OPEN:-not tried}";;
    *) HOW=${WHY:-"the repair job $JOBR left no result"};; esac
  LINE="$N (bh_sc36_6) stays out ($(pst)): $HOW${CHIPS:+; chips $CHIPS before/after, clocks $CLK MHz}. It needs the cluster's admins. Fault: $FAULT${D:+; repair job logs: $D}."
  A06="Not usable: $N (bh_sc36_6): chip 18 no longer starts; $HOW."
  PROB="$N (bh_sc36_6) needs the cluster's admins: $FAULT. Repair attempt: $HOW${D:+ (logs: $D)}. The node is out of our list; nobody has told the cluster's admins yet."
fi
python3 - "$X/EXABOX.md" "$LINE" <<'EOF'
import sys
p, line = sys.argv[1:3]; out = []
for l in open(p).read().split("\n"):
    if "<!-- t778-repair -->" in l: l = "- <!-- t778-repair -->**" + line.split(" ", 1)[0] + "** " + line.split(" ", 1)[1]
    out.append(l)
open(p + ".new", "w").write("\n".join(out))
EOF
mv $X/EXABOX.md.new $X/EXABOX.md
grep -q "^## Repair attempt on $N" $T/NOTES.md || printf '\n## Repair attempt on %s\n\nWritten by `repair778.sh` at %s. Run `%s`, job %s: reset %s, chips %s, clocks %s, mesh open %s. %s\n' \
  "$N" "$(pst)" "${run:-none}" "${JOBR:-none}" "${RESET:-not run}" "${CHIPS:-not read}" "${CLK:-not read}" "${OPEN:-not tried}" "$LINE" >> $T/NOTES.md
(cd $ROOT && tt-project/harness/bin/tp-commit "tt-project: t778 repair attempt on $N (job ${JOBR:-none}): $([ $FIXED = 1 ] && echo back || echo stays out)" \
  tt-project/exabox/EXABOX.md tt-project/exabox/JOBS.md tt-project/t778/NOTES.md) > /dev/null 2>&1
left=$(cd $ROOT && tt-project/harness/bin/tp-commit --check 2>&1 | grep -E 'tt-project/(exabox|t778)/' | head -3)
[ -z "$left" ] || { echo "[repair778] not committed: $left"; exit 1; }
$TTP note "t778: $LINE" > /dev/null 2>&1
python3 - "$T/result-clip.json" "$RES" "$A06" "$PROB" "$LINE" "${JOBR:-none}" "${RESET:-not run}" "${OPEN:-not tried}" "$FIXED" "${run:-none}" "$D" <<'EOF'
import json, sys
src, dst, a06, prob, line, job, reset, opn, fixed, run, d = sys.argv[1:12]
r = json.load(open(src))
for k in ("message", "summary", "conclusion"):
    r[k] = r[k].replace("@@A06@@", a06).replace("@@REPAIR@@", prob)
r["summary"] += " Repair step: " + line
r["metrics"].update({"repair_run": run, "repair_job": job, "repair_reset": reset, "repair_mesh_open": opn})
r["tried"].append({"title": "board reset attempt on bh-glx-110-a06u08 inside our own sbatch job " + job, "outcome": "kept" if fixed == "1" else "rejected", "result": "reset: %s; mesh open: %s" % (reset, opn)})
if d: r["artifacts"].append(d)
r["artifacts"] += ["tt-project/exabox/jobs/repair-node.sh", "tt-project/t778/failed-239960.txt"]
json.dump(r, open(dst, "w"), indent=1)
EOF
echo "[repair778] done: $LINE"; echo "[repair778] hand-off in $RES"
