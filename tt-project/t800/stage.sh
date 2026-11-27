#!/bin/bash
# t800 stage.sh: clear FastH3's third and fourth exabox node, one at a time (coordinator, 04:15, 04:42 and 04:48 PST
# 11-27). Per node, two runs of ours, both named stage* so fh-submit.sh lets them onto a node that is not cleared:
#   1. the cold-start step (jobs/warm-node.sh, no device use): reads the converted weights and the kernel caches
#      from /data into the node's page cache. Without it the first full-model job cannot load the model inside
#      10 min (job 240694 on a09u02: exit 124 while still reading the text encoder's weights).
#   2. the stage job: the batched dense 6 s job on tree t764tip (seed 0 x 2).
# Pass = both runs end rc 0, the stage job has its 2 rows and the reference clip, and Slurm still shows the node
# idle or allocated afterwards: then /data/smarton/fasth3/nodes/<node>.ok is written ("auto" uses the node) and
# the pending jobs in move.list are re-pointed where that shortens their wait (submit.sh move). Fail = a line in
# nodes/<node>.bad, no .ok, the next node is not tried; if the node itself is unhealthy, both new nodes are taken
# out and the user is told. State per node: warm-<node>.run, stage-<node>.run (run names) and
# stage-<node>.verdict here, so a relaunch adopts the runs and never submits a second one.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t800; D=/home/smarton/fasth3/data/exabox; F=/data/smarton/fasth3; REF=a38d0b828c08289b1323836d82cedb4c
TTP=tt-project/harness/bin/ttp; SUB=tt-project/exabox/submit.sh
x() { timeout 100 $TTP lock exabox -- ssh -o BatchMode=yes -o ConnectTimeout=15 exabox-login "$1"; }
xr() { timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=15 exabox-login "$1"; }  # read-only: needs no lock
say() { echo "[stage $(date -u +%T)] $*"; }
start_run() {  # <state file> <run name prefix> <submit arguments...>: submit once, keep the run's name
  local sf=$1 pre=$2 out rc run; shift 2
  [ ! -s $sf ] || return 0
  out=$($SUB "$@" 2>&1); rc=$?; echo "$out" | tail -8
  run=$(grep -oE "$pre-[0-9]+T[0-9]+" <<<"$out" | head -1)
  [ $rc = 0 ] && [ -n "$run" ] || { echo "FAIL: submit rc=$rc: $(tail -1 <<<"$out" | cut -c1-200)" > $V; return 1; }
  echo "$run" > $sf
}
wait_run() {  # <run>: until it is over, then fetch it
  local t0 o; t0=$(date +%s)
  while :; do
    o=$(timeout 60 $SUB status $1 2>&1) && break
    [ $(( $(date +%s) - t0 )) -lt 4200 ] || { say "run $1 not over after 70 min: $(tail -1 <<<"$o")"; exit 75; }
    sleep 30
  done
  $SUB fetch $1 2>&1 | tail -1
}
for n in bh-glx-120-a09u02 bh-glx-120-a09u08; do
  S=$T/stage-$n.run; W=$T/warm-$n.run; V=$T/stage-$n.verdict; s=${n##*-}; rrc=; rows=; md5=
  if [ -s $V ]; then say "$n: $(cat $V)"; grep -q '^PASS' $V || exit 1; continue; fi
  start_run $W stage-warm-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/warm-node.sh --node $n --time 10 --repeat 3 \
    --name stage-warm-$s --purpose "t800 cold-start step for $n, no device use: read the weights and kernel caches into its page cache" \
    || { say "$n: $(cat $V)"; exit 1; }
  wrun=$(cat $W); say "$n: cold-start run $wrun"; wait_run $wrun
  wrc=$(tr '\n' ' ' < $D/$wrun/run.rc 2>/dev/null); say "$n: cold-start run.rc [$wrc] $(grep -h '^\[warm\] read ended' $D/$wrun/job-*.out 2>/dev/null | paste -sd';')"
  why=; grep -q 'RUN_RC=0' <<<"$wrc" || why="cold-start run $wrun did not end rc 0 ($wrc)"
  if [ -z "$why" ]; then
    start_run $S stage-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-batch.sh \
      --with tt-project/exabox/jobs/test_fh_batch.py --env FH_BATCH_ARMS=dense --env FH_BATCH_SEEDS=0 --env FH_BATCH_REPS=2 \
      --node $n --time 10 --repeat 3 --name stage-$s \
      --purpose "t800 stage job: the first device job of ours on $n after its cold-start step (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node" \
      || { say "$n: $(cat $V)"; exit 1; }
    run=$(cat $S); say "$n: stage run $run"; wait_run $run
    R=$D/$run; rrc=$(tr '\n' ' ' < $R/run.rc 2>/dev/null); rows=$(grep -c . $R/batch-rows.jsonl 2>/dev/null)
    md5=$(md5sum $R/mp4/dense_f158_s0.mp4 2>/dev/null | cut -d' ' -f1)
    grep -q 'RUN_RC=0' <<<"$rrc" || why="run rc is not 0 ($rrc)"
    [ -n "$why" ] || [ "${rows:-0}" = 2 ] || why="${rows:-0} rows of 2"
    [ -n "$why" ] || [ "$md5" = $REF ] || why="seed 0 clip md5 ${md5:-none} is not the reference"
  else run=$wrun; R=$D/$wrun; fi
  st=; for i in 1 2 3 4 5; do  # a busy lock or a dropped ssh must not read as a sick node
    st=$(xr "sinfo -h -N -n $n -o %T 2>/dev/null | grep -vi topology | sort -u | paste -sd,"); [ -z "$st" ] || break; sleep 20; done
  [ -n "$st" ] || { say "$n: could not read the node's state after run $run (ssh): relaunch this script"; exit 75; }
  jobs=$(ls $D/$wrun/job-*.rc $R/job-*.rc 2>/dev/null | sed 's/.*job-\([0-9]*\)\.rc/\1/' | sort -u | paste -sd,)
  say "$n: run.rc [$rrc] rows ${rows:-0} md5 ${md5:-none} node state after [$st] jobs $jobs"
  sick=; case $st in idle|allocated|mixed|completing) ;; *) sick=1; why="node state after the run is [$st]${why:+; $why}";; esac
  stamp=$(date -u +%FT%TZ)
  if [ -z "$why" ]; then
    x "echo '$stamp cleared by t800 runs $wrun and $run (jobs $jobs): rc 0, 2 rows, reference clip, node $st afterwards' > $F/nodes/$n.ok && echo '$stamp stage node=$n run=$run cleared' >> $F/alloc.log" \
      || { say "$n: passed but the .ok file could not be written (ssh): relaunch this script"; exit 75; }
    echo "PASS: runs $wrun and $run (jobs $jobs) rc 0, 2 rows, md5 equal, node $st afterwards; .ok written $stamp" > $V
    $TTP machines change add exabox "/data/smarton/fasth3/nodes/$n.ok: FastH3's wrapper now also sends jobs to $n (coordinator 04:15 PST 11-27; cleared by t800 runs $wrun and $run)" \
      --undo "none: permanent by the coordinator's decision; take the node out with: rm /data/smarton/fasth3/nodes/$n.ok" 2>&1 | tail -1
    mv=$($SUB move --by t800 $(cat $T/move.list 2>/dev/null) 2>&1); echo "$mv" | tee -a $T/moves.log
    $TTP note "t800: $n cleared (jobs $jobs rc 0, node $st). $(grep -E '^(MOVED|REFUSED)' <<<"$mv" | paste -sd';' | cut -c1-600)" > /dev/null 2>&1
  else
    x "echo '$stamp t800 stage run $run: $why' >> $F/nodes/$n.bad"
    echo "FAIL: run $run (jobs $jobs): $why" > $V
    if [ -n "$sick" ]; then  # the node drained or hung under our job: back to the two original nodes
      x "rm -f $F/nodes/bh-glx-120-a09u02.ok $F/nodes/bh-glx-120-a09u08.ok; echo '$stamp stage node=$n unhealthy: both new nodes taken out' >> $F/alloc.log"
      $TTP notify --severity normal "FastH3 exabox: $n is [$st] after our stage run $run (jobs $jobs). Both new nodes are out of use again; our jobs stay on bh-glx-120-a07u02 and bh-glx-120-a07u08." > /dev/null 2>&1
    fi
  fi
  say "$n: $(cat $V)"; grep -q '^PASS' $V || exit 1
done
say "both staged nodes are cleared"
