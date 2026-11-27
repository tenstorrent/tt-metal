#!/bin/bash
# t849 stage.sh <node|check:node>...: add exabox nodes for FastH3 one at a time (charter Resources: a seconds-long
# CPU-only pre-check that shows free hugepages, then a staging batch of ours that ends clean with the node still
# healthy). From tt-project/t800/stage.sh. Per node, three runs of ours:
#   0. the pre-check (jobs/node-check.sh as stage-check-<s>, seconds, no device use; fh-job.sbatch also counts
#      the chips that read all ones and the available memory at its start). Not fit: the node is left out (SKIP).
#   1. the cold-start step (jobs/warm-node.sh, no device use): the weights and kernel caches into its page cache.
#   2. the stage job: the batched dense 6 s job on tree t764tip (seed 0 x 2), 10 min (376 s on bh-glx-120-a06u08, t800).
# Pass = runs 1 and 2 end rc 0, the stage job has its 2 rows and the reference clip, and Slurm still shows the node
# idle or allocated afterwards: then /data/smarton/fasth3/nodes/<node>.ok is written ("auto" uses the node).
# Fail = a line in nodes/<node>.bad, no .ok, and the next node is tried; a node that is unhealthy after our run
# stops the script. "check:<node>" runs the pre-check only (a keep-off or unfit node: FH_RECHECK in fh-lib.sh) and
# changes no list. It never moves or changes another task's job. State per node: check-<node>.run,
# warm-<node>.run, stage-<node>.run (run names) and stage-<node>.verdict here: a relaunch adopts the runs.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t849; D=/home/smarton/fasth3/data/exabox; F=/data/smarton/fasth3; REF=a38d0b828c08289b1323836d82cedb4c
TTP=tt-project/harness/bin/ttp; SUB=tt-project/exabox/submit.sh
x() { local i; for i in 1 2 3 4 5; do timeout 100 $TTP lock exabox -- /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn ssh "$1" && return 0; sleep 60; done; return 1; }  # a busy lock: try again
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
    sleep 60
  done
  $SUB fetch $1 2>&1 | tail -1
}
for arg in "$@"; do
  n=${arg#check:}; only=; [ "$arg" = "$n" ] || only=1
  C=$T/check-$n.run; S=$T/stage-$n.run; W=$T/warm-$n.run; V=$T/stage-$n.verdict; s=${n##*-}; rrc=; rows=; md5=
  if [ -s $V ]; then say "$n: $(cat $V)"; continue; fi
  start_run $C stage-check-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/node-check.sh --node $n --time 2 \
    --name stage-check-$s --purpose "t849 pre-check of $n, seconds, no device use: free hugepages, memory, chips that read all ones" \
    || { sed -i 's/^FAIL/SKIP/' $V; say "$n: $(cat $V)"; $TTP note "t849: $n left out: $(cut -c1-300 $V)" > /dev/null 2>&1; continue; }
  crun=$(cat $C); say "$n: pre-check run $crun"; wait_run $crun
  crc=$(tr '\n' ' ' < $D/$crun/run.rc 2>/dev/null); fit=$(grep -h '^NODE_CHECK=' $D/$crun/job-*.out 2>/dev/null | tail -1)
  cj=$(ls $D/$crun/job-*.rc 2>/dev/null | sed 's/.*job-\([0-9]*\)\.rc/\1/' | paste -sd,)
  det=$(grep -hE '^\[node-check\]|unfit|all ones|0xffffffff' $D/$crun/job-*.out $D/$crun/slurm-*.out 2>/dev/null | tail -1 | cut -c1-200)
  say "$n: pre-check run.rc [$crc] job ${cj:-none} $fit $det"
  if [ "$fit" != NODE_CHECK=fit ] || ! grep -q 'RUN_RC=0' <<<"$crc"; then
    echo "SKIP: pre-check run $crun (job ${cj:-none}): ${fit:-did not run} ($det; run.rc $crc)" > $V
    say "$n: $(cat $V)"; $TTP note "t849: $n left out: $(cut -c1-300 $V)" > /dev/null 2>&1; continue
  fi
  if [ -n "$only" ]; then
    echo "CHECK-FIT: pre-check run $crun (job $cj): $det; no list changed" > $V
    say "$n: $(cat $V)"; $TTP note "t849: $n pre-check passed (job $cj): $det" > /dev/null 2>&1; continue
  fi
  start_run $W stage-warm-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/warm-node.sh --node $n --time 10 --repeat 3 \
    --name stage-warm-$s \
    --purpose "t849 cold-start step for $n, no device use: read the weights and kernel caches into its page cache" \
    || { say "$n: $(cat $V)"; continue; }
  wrun=$(cat $W); say "$n: cold-start run $wrun"; wait_run $wrun
  wrc=$(tr '\n' ' ' < $D/$wrun/run.rc 2>/dev/null); say "$n: cold-start run.rc [$wrc] $(grep -h '^\[warm\] read ended' $D/$wrun/job-*.out 2>/dev/null | paste -sd';')"
  why=; grep -q 'RUN_RC=0' <<<"$wrc" || why="cold-start run $wrun did not end rc 0 ($wrc)"
  if [ -z "$why" ]; then
    start_run $S stage-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-batch.sh \
      --with tt-project/exabox/jobs/test_fh_batch.py --env FH_BATCH_ARMS=dense --env FH_BATCH_SEEDS=0 --env FH_BATCH_REPS=2 \
      --node $n --time 10 --repeat 2 --name stage-$s \
      --purpose "t849 stage job: the first device job of ours on $n after its pre-check and cold-start step (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node" \
      || { say "$n: $(cat $V)"; continue; }
    run=$(cat $S); say "$n: stage run $run"; wait_run $run
    R=$D/$run; rrc=$(tr '\n' ' ' < $R/run.rc 2>/dev/null); rows=$(grep -c . $R/batch-rows.jsonl 2>/dev/null)
    md5=$(md5sum $R/mp4/dense_f158_s0.mp4 2>/dev/null | cut -d' ' -f1)
    grep -q 'RUN_RC=0' <<<"$rrc" || why="run rc is not 0 ($rrc)"
    [ -n "$why" ] || [ "${rows:-0}" = 2 ] || why="${rows:-0} rows of 2"
    [ -n "$why" ] || [ "$md5" = $REF ] || why="seed 0 clip md5 ${md5:-none} is not the reference"
  else run=$wrun; R=$D/$wrun; fi
  st=; for i in 1 2 3 4 5; do  # a dropped ssh must not read as a sick node
    st=$(xr "sinfo -h -N -n $n -o %T 2>/dev/null | grep -vi topology | sort -u | paste -sd,"); [ -z "$st" ] || break; sleep 60; done
  [ -n "$st" ] || { say "$n: could not read the node's state after run $run (ssh): relaunch this script"; exit 75; }
  jobs=$(ls $D/$crun/job-*.rc $D/$wrun/job-*.rc $R/job-*.rc 2>/dev/null | sed 's/.*job-\([0-9]*\)\.rc/\1/' | sort -u | paste -sd,)
  say "$n: run.rc [$rrc] rows ${rows:-0} md5 ${md5:-none} node state after [$st] jobs $jobs"
  sick=; case $st in idle|allocated|mixed|completing) ;; *) sick=1; why="node state after the run is [$st]${why:+; $why}";; esac
  stamp=$(date -u +%FT%TZ)
  if [ -z "$why" ]; then
    x "echo '$stamp cleared by t849 runs $crun, $wrun and $run (jobs $jobs): hugepages free, rc 0, 2 rows, reference clip, node $st afterwards' > $F/nodes/$n.ok && echo '$stamp stage node=$n run=$run cleared' >> $F/alloc.log" \
      || { say "$n: passed but the .ok file could not be written (ssh or lock): relaunch this script"; exit 75; }
    echo "PASS: runs $crun, $wrun and $run (jobs $jobs) rc 0, 2 rows, md5 equal, node $st afterwards; .ok written $stamp" > $V
    $TTP machines change add exabox "/data/smarton/fasth3/nodes/$n.ok: FastH3's wrapper now also sends jobs to $n (charter Resources: up to 4 nodes; cleared by t849 runs $crun, $wrun and $run, jobs $jobs)" \
      --undo "none: stays while the node is healthy; take the node out with: tt-project/harness/bin/fasth3-exabox-conn ssh rm /data/smarton/fasth3/nodes/$n.ok" --expires 7d 2>&1 | tail -1
    $TTP note "t849: exabox node $n cleared for FastH3 jobs (jobs $jobs rc 0, 2 rows, reference clip, node $st)" > /dev/null 2>&1
  else
    x "echo '$stamp t849 stage run $run: $why' >> $F/nodes/$n.bad"
    echo "FAIL: run $run (jobs $jobs): $why" > $V
    $TTP note "t849: exabox node $n NOT added: $(cut -c1-300 $V)" > /dev/null 2>&1
    [ -z "$sick" ] || { say "$n: $(cat $V): the node is unhealthy after our run, stopping"; exit 1; }
  fi
  say "$n: $(cat $V)"
done
say "staging over: $(for arg in "$@"; do n=${arg#check:}; echo "$n $(cut -d: -f1 $T/stage-$n.verdict 2>/dev/null)"; done | paste -sd';')"
