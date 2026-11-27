#!/bin/bash
# tunnel-back.sh: model-free end of task #800 once the shared exabox connection (harness/bin/fasth3-exabox-conn, message id 1120) is up (the on_pass_cmd of the task's
# wait; coordinator update 06:15 PST 11-27). On exabox it only reads, apart from the toolkit sync every submit does
# and one line in our own node record. Steps: (1) read the log of job 240877 (task 767's job that died rc=5 after
# 8 s on bh-glx-120-a06u08 after t800 moved it there) into diag240877.txt; (2) sync the toolkit, so the rule that
# keeps a job with its own root-disk limit off a fuller node (fh_root_unfit) is live in auto and move, and record
# the node's root use for it; (3) queue and node state, our jobs on that node since the move; (4) JOBS.md;
# (5) commit; (6) the hand-off to $TTP_RESULT (mkresult800.py: done when the log confirms the cause found from
# local records, needs_review otherwise). Exits 1 without a hand-off when exabox cannot be read. Safe to run twice.
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/exabox; T=$ROOT/tt-project/t800; H=exabox-login
F=/data/smarton/fasth3; TTP=$ROOT/tt-project/harness/bin/ttp; N=bh-glx-120-a06u08; D=$T/diag240877.txt
SSHO="-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
r() { timeout 90 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh "$1"; }
locked() { local rc; timeout "$1" "${@:2}"; rc=$?; [ $rc = 75 ] || return $rc; sleep 20; timeout "$1" "${@:2}"; }  # one more try on a busy lock
[ -n "$TTP_RESULT" ] || { echo "[t800] TTP_RESULT is not set: hand-off not written"; exit 1; }
r true || { echo "[t800] the shared exabox connection is down (fasth3-exabox-conn up): nothing done"; exit 1; }
{ echo "read $(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d') by tunnel-back.sh"
  r '. /data/smarton/fasth3/bin/fh-lib.sh; J=240877
d=$(ls -d $F/runs/*/job-$J.rc $F/runs/*/slurm-$J.out 2>/dev/null | head -1); d=${d%/*}
echo "RUN_DIR=$d"; [ -n "$d" ] || exit 0
echo "--- job-$J.rc: $(cat $d/job-$J.rc 2>&1)"
echo "--- alloc.log:"; grep -h "job=$J" $F/alloc.log | cut -c1-300
for f in $d/job-$J.out $d/slurm-$J.out; do [ -f $f ] || continue
  echo "--- $f first error line:"; grep -m1 -nE "error|Error|FAILED|Traceback|refus|\[t767\] " $f | cut -c1-300
  echo "--- $f last 20 lines:"; tail -20 $f | cut -c1-300; done'
} > $D.tmp 2>&1 || { echo "[t800] could not read job 240877's files"; tail -3 $D.tmp; exit 1; }
grep -q '^RUN_DIR=/' $D.tmp || { echo "[t800] no run folder found for job 240877"; cat $D.tmp; exit 1; }
# (2) the toolkit, as submit.sh does at every submit; then the node's root use, from pre-check job 240835's df
locked 110 $TTP lock exabox -- timeout 90 rsync -a -e "ssh $(/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn opts)" $X/remote/ $ROOT/tt-project/harness/templates/chain/chainlib.sh $H:$F/bin/ \
  || { echo "[t800] toolkit sync failed"; exit 1; }
{ echo "--- node record ($F/nodes/$N.txt, last lines):"
  r "f=$F/nodes/$N.txt; grep -q root_pct= \$f 2>/dev/null || echo \"\$(date -u +%FT%TZ) job=240835 root_pct=91 (df of pre-check job 240835, recorded by t800 for fh_root_unfit)\" >> \$f; tail -2 \$f"
  r ". $F/bin/fh-lib.sh; echo '--- squeue (ours):'; fh_slurm squeue -h -u \$USER -o '%i|%T|%n|%N|%j|%l|%M'; echo '--- sinfo:'; fh_slurm sinfo -h -N -n bh-glx-120-a07u08,bh-glx-120-a07u02,$N -o '%N %T' | sort -u; echo '--- our jobs on $N since the move:'; fh_slurm sacct -n -X -u \$USER -S 2026-11-27T13:27:00 -N $N -o JobID,JobName%40,State,ExitCode,Elapsed,Start; echo '--- end'"
} >> $D.tmp 2>&1 || { echo "[t800] could not read the queue state"; tail -5 $D.tmp; exit 1; }
mv $D.tmp $D
! grep -q fasth3-exabox-conn $X/submit.sh && echo "[t800] submit.sh is not on the shared exabox connection yet: JOBS.md not rewritten" > $T/jobs-md.log || timeout 150 $X/submit.sh jobs > $T/jobs-md.log 2>&1 || echo "[t800] submit.sh jobs failed (JOBS.md not rewritten): $(tail -1 $T/jobs-md.log)"
if grep -q '\[t767\] / at [0-9]*%' $D; then note="job 240877's log confirms it: $(grep -o '\[t767\] / at [0-9]*%' $D | head -1) (exa767.sh's own root-disk check, limit 88%)"
else note="job 240877's log does not show the root-disk line: see tt-project/t800/diag240877.txt"; fi
$TTP note "t800 (for task 767): $note; the wrapper's toolkit with the new move and auto rule is on exabox" 2>&1 | tail -1
( cd $ROOT && tt-project/harness/bin/tp-commit "tt-project: t800 job 240877's log, exabox state after the tunnel came back" tt-project/t800/diag240877.txt tt-project/t800/jobs-md.log 2>&1 | tail -1 )
python3 $T/mkresult800.py $T/result-base.json $D "$(git -C $ROOT log --format=%h 4f31e68631bc..HEAD -- tt-project/t800 | tac | paste -sd' ')" > "$TTP_RESULT.tmp" || { echo "[t800] mkresult800.py failed"; exit 1; }
mv "$TTP_RESULT.tmp" "$TTP_RESULT"
echo "[t800] hand-off written to $TTP_RESULT: $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$TTP_RESULT")"
