#!/bin/bash
# t800 stage.sh: add FastH3's third and fourth exabox node, one at a time (charter Resources as of 05:04 PST 11-27;
# coordinator 04:55 and 05:03 PST). Per node, three runs of ours, all named stage*:
#   0. the pre-check (jobs/node-check.sh, seconds, no device use): the node needs free hugepages, or the weights
#      upload on the slow per-tensor path (bh-glx-120-a09u02, job 240694: transformer load 262 s). Not fit, or the
#      check could not run: the node is left out (SKIP) and the next one is tried.
#   1. the cold-start step (jobs/warm-node.sh, no device use): reads the converted weights and the kernel caches
#      from /data into the node's page cache (210 s on a09u02, job 240759). Run here as a 2 min job with
#      long-repeat.on, so its repeat after exit 75 is the test of the 30 min repeat (fh-submit.sh).
#   2. the stage job: the batched dense 6 s job on tree t764tip (seed 0 x 2), 15 min so that it ends in one job.
# Pass = runs 1 and 2 end rc 0, the stage job has its 2 rows and the reference clip, and Slurm still shows the node
# idle or allocated afterwards: then /data/smarton/fasth3/nodes/<node>.ok is written ("auto" uses the node) and
# our pending jobs are re-pointed where that shortens their wait (submit.sh move, oldest wait first). Fail = a
# line in nodes/<node>.bad, no .ok, the next node is not tried; if the node itself is unhealthy, the new nodes are
# taken out and the user is told. State per node: check-<node>.run, warm-<node>.run, stage-<node>.run (run names)
# and stage-<node>.verdict here, so a relaunch adopts the runs and never submits a second one.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t800; D=/home/smarton/fasth3/data/exabox; F=/data/smarton/fasth3; REF=a38d0b828c08289b1323836d82cedb4c
TTP=tt-project/harness/bin/ttp; SUB=tt-project/exabox/submit.sh
x() { timeout 100 $TTP lock exabox -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh "$1"; }
xr() { timeout 40 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh "$1"; }  # read-only: needs no lock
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
for n in bh-glx-120-a09u08 bh-glx-120-a06u08; do
  C=$T/check-$n.run; S=$T/stage-$n.run; W=$T/warm-$n.run; V=$T/stage-$n.verdict; s=${n##*-}; rrc=; rows=; md5=
  if [ -s $V ]; then say "$n: $(cat $V)"; grep -q '^FAIL' $V && exit 1; continue; fi
  start_run $C stage-check-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/node-check.sh --node $n --time 2 \
    --name stage-check-$s --purpose "t800 pre-check of $n, seconds, no device use: free hugepages, memory, load" \
    || { say "$n: $(cat $V)"; exit 1; }
  crun=$(cat $C); say "$n: pre-check run $crun"; wait_run $crun
  crc=$(tr '\n' ' ' < $D/$crun/run.rc 2>/dev/null); fit=$(grep -h '^NODE_CHECK=' $D/$crun/job-*.out 2>/dev/null | tail -1)
  say "$n: pre-check run.rc [$crc] $fit $(grep -h '^\[node-check\]' $D/$crun/job-*.out 2>/dev/null | tail -1)"
  if [ "$fit" != NODE_CHECK=fit ] || ! grep -q 'RUN_RC=0' <<<"$crc"; then
    echo "SKIP: pre-check run $crun: ${fit:-did not run} ($(grep -h '^\[node-check\]' $D/$crun/job-*.out 2>/dev/null | tail -1 | cut -c1-120); run.rc $crc)" > $V
    say "$n: $(cat $V)"; $TTP note "t800: $n left out: $(cut -c1-300 $V)" > /dev/null 2>&1; continue
  fi
  start_run $W stage-warm-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/warm-node.sh --node $n --time 2 --repeat 6 \
    --with $T/long-repeat.on --name stage-warm-$s \
    --purpose "t800 cold-start step for $n, no device use: read the weights and kernel caches into its page cache" \
    || { say "$n: $(cat $V)"; exit 1; }
  wrun=$(cat $W); say "$n: cold-start run $wrun"; wait_run $wrun
  wrc=$(tr '\n' ' ' < $D/$wrun/run.rc 2>/dev/null); say "$n: cold-start run.rc [$wrc] $(grep -h '^\[warm\] read ended' $D/$wrun/job-*.out 2>/dev/null | paste -sd';')"
  long=$(xr "grep -E 'submit job=.* min=30 name=stage-warm-$s ' $F/alloc.log | tail -1"); say "$n: 30 min repeat: ${long:-none}"
  why=; grep -q 'RUN_RC=0' <<<"$wrc" || why="cold-start run $wrun did not end rc 0 ($wrc)"
  if [ -z "$why" ]; then
    start_run $S stage-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-batch.sh \
      --with tt-project/exabox/jobs/test_fh_batch.py --env FH_BATCH_ARMS=dense --env FH_BATCH_SEEDS=0 --env FH_BATCH_REPS=2 \
      --node $n --time 15 --repeat 2 --name stage-$s \
      --purpose "t800 stage job: the first device job of ours on $n after its pre-check and cold-start step (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node" \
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
    x "echo '$stamp cleared by t800 runs $crun, $wrun and $run (jobs $jobs): hugepages free, rc 0, 2 rows, reference clip, node $st afterwards' > $F/nodes/$n.ok && echo '$stamp stage node=$n run=$run cleared' >> $F/alloc.log" \
      || { say "$n: passed but the .ok file could not be written (ssh): relaunch this script"; exit 75; }
    echo "PASS: runs $crun, $wrun and $run (jobs $jobs) rc 0, 2 rows, md5 equal, node $st afterwards; .ok written $stamp" > $V
    $TTP machines change add exabox "/data/smarton/fasth3/nodes/$n.ok: FastH3's wrapper now also sends jobs to $n (charter Resources 05:04 PST 11-27; cleared by t800 runs $crun, $wrun and $run)" \
      --undo "none: permanent by the coordinator's decision; take the node out with: rm /data/smarton/fasth3/nodes/$n.ok" --expires 7d 2>&1 | tail -1
    if [ -n "$long" ] && ! xr "test -e $F/long-repeat.on"; then  # the 30 min repeat and a job over 10 min both worked on our own runs: on for every run
      x "echo '$stamp on by t800 (coordinator 04:55 PST 11-27): a repeat after exit 75 gets 30 min; tested by runs $wrun and $run; off: rm this file' > $F/long-repeat.on" && \
      $TTP machines change add exabox "/data/smarton/fasth3/long-repeat.on: every FastH3 run's repeat after exit 75 now asks Slurm for 30 min instead of its own limit (coordinator decision 04:55 PST 11-27; tested by t800 runs $wrun and $run)" \
        --undo "none: permanent by the coordinator's decision; off switch: tt-project/harness/bin/fasth3-exabox-conn ssh rm /data/smarton/fasth3/long-repeat.on" --expires 7d 2>&1 | tail -1
    fi
    ids=$(xr "squeue -h -u smarton -t PD --sort=V -o '%i %j' 2>/dev/null | grep -vi topology | grep -v -e fasth3-stage -e fasth3-t800 | cut -d' ' -f1 | paste -sd' '")
    mv=$($SUB move --by t800 $ids 2>&1); echo "$mv" | tee -a $T/moves.log
    $TTP note "t800: $n cleared (jobs $jobs rc 0, node $st). $(grep -E '^(MOVED|REFUSED)' <<<"$mv" | paste -sd';' | cut -c1-600)" > /dev/null 2>&1
  else
    x "echo '$stamp t800 stage run $run: $why' >> $F/nodes/$n.bad"
    echo "FAIL: run $run (jobs $jobs): $why" > $V
    if [ -n "$sick" ]; then  # the node drained or hung under our job: back to the two original nodes
      x "rm -f $F/nodes/bh-glx-120-a09u08.ok $F/nodes/bh-glx-120-a06u08.ok; echo '$stamp stage node=$n unhealthy: the new nodes are taken out' >> $F/alloc.log"
      $TTP notify --severity normal "FastH3 exabox: $n is [$st] after our stage run $run (jobs $jobs). The new nodes are out of use again; our jobs stay on bh-glx-120-a07u02 and bh-glx-120-a07u08." > /dev/null 2>&1
    fi
  fi
  say "$n: $(cat $V)"; grep -q '^PASS' $V || exit 1
done
say "staging over: $(for f in $T/stage-bh-glx-120-a09u08.verdict $T/stage-bh-glx-120-a06u08.verdict; do echo "$(basename $f .verdict | sed s/stage-//) $(cut -c1-4 $f)"; done | paste -sd';')"
