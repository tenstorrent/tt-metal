#!/bin/bash
# t910 stage.sh <node>...: pre-check exabox nodes for FastH3 one at a time and add the ones that pass both steps
# (charter Resources: a seconds-long CPU-only pre-check that shows free hugepages, then a staging batch of ours that
# ends clean with the node still healthy). From tt-project/t878/stage.sh, plus PHASE=check: stop each node after its
# pre-check (run910.sh does the inode clean-up between the pre-checks and the stage jobs; a second call without PHASE
# adopts the pre-check runs and goes on). Per node:
#   a. read-only: Slurm must show the node idle now, else it is skipped (never a node in another user's job,
#      drained, down or reserved; the wrapper refuses keep-off and held nodes and bh_sc36_2 itself).
#   0. the pre-check (jobs/node-check.sh as stage-check-<s>, 2 min limit, seconds, no device use; fh-job.sbatch also
#      counts the chips that read all ones and the available memory at its start). Not fit: the node is left out.
#      A pre-check that has not ended 12 min after its submit (another job took the node first) is cancelled (our
#      own run only) and the node is skipped.
#   1. the cold-start step (jobs/warm-node.sh, no device use): the weights and kernel caches into its page cache.
#   2. the stage job: the batched dense 6 s job on tree t764tip (seed 0 x 2), 10 min (376 s on bh-glx-120-a06u08, t800).
# Pass = runs 1 and 2 end rc 0, the stage job has its 2 rows and the reference clip, and Slurm still shows the node
# idle or allocated afterwards: then /data/smarton/fasth3/nodes/<node>.ok is written ("auto" uses the node).
# Fail = a line in nodes/<node>.bad, no .ok, and the next node is tried; a node that is unhealthy after our run
# stops the script. It stops adding after MAXADD (2) nodes passed: our jobs use at most 4 nodes at a time and 2 are
# in use. It never moves or changes another task's job. State per node: check-<node>.run, warm-<node>.run,
# stage-<node>.run (run names) and stage-<node>.verdict here: a relaunch adopts the runs. Each ssh is one try over
# the shared connection; a dropped one ends the script with exit 75 (relaunch it), runs are polled once a minute.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t910; D=/home/smarton/fasth3/data/exabox; F=/data/smarton/fasth3; REF=a38d0b828c08289b1323836d82cedb4c
TTP=tt-project/harness/bin/ttp; SUB=tt-project/exabox/submit.sh; MAXADD=${MAXADD:-2}
CONN=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-exabox-conn
x() { timeout 280 $TTP lock exabox -- $CONN ssh "$1"; }  # a write: under the project's exabox lock
xr() { timeout 40 $CONN ssh "$1"; }  # read-only: needs no lock
say() { echo "[stage $(TZ=America/Los_Angeles date +%T) PST] $*"; }
note() { $TTP note "$1" > /dev/null 2>&1; }
start_run() {  # <state file> <run name prefix> <submit arguments...>: submit once, keep the run's name
  local sf=$1 pre=$2 out rc run; shift 2
  [ ! -s $sf ] || return 0
  out=$($SUB "$@" 2>&1); rc=$?; echo "$out" | tail -8
  run=$(grep -oE "$pre-[0-9]+T[0-9]+" <<<"$out" | head -1)
  [ $rc = 0 ] && [ -n "$run" ] || { echo "FAIL: submit rc=$rc: $(grep -E 'fh-submit|exabox\]' <<<"$out" | tail -1 | cut -c1-240)" > $V; return 1; }
  echo "$run" > $sf
}
wait_run() {  # <run> <cap seconds>: until it is over, then fetch it; 1 = not over within the cap
  local t0 o; t0=$(date +%s)
  while :; do
    o=$(timeout 60 $SUB status $1 2>&1) && break
    [ $(( $(date +%s) - t0 )) -lt $2 ] || { say "run $1 not over after $(( $2 / 60 )) min: $(tail -1 <<<"$o")"; return 1; }
    sleep 60
  done
  $SUB fetch $1 2>&1 | tail -1
}
for n in "$@"; do
  C=$T/check-$n.run; S=$T/stage-$n.run; W=$T/warm-$n.run; V=$T/stage-$n.verdict; s=${n##*-}; rrc=; rows=; md5=
  if [ -s $V ]; then say "$n: $(cat $V)"; continue; fi
  if [ "$(grep -l '^PASS' $T/stage-*.verdict 2>/dev/null | wc -l)" -ge $MAXADD ]; then
    say "$n: not tried: $MAXADD nodes were added by this script (our jobs use at most 4 nodes at a time)"; continue
  fi
  if [ ! -s $C ]; then  # read-only, right before the submit: idle now?
    st=$(xr "sinfo -h -N -n $n -o %T 2>/dev/null | grep -vi topology | sort -u | paste -sd,")
    [ -n "$st" ] || { say "$n: could not read the node's state (the shared connection): relaunch this script"; exit 75; }
    if [ "$st" != idle ]; then
      echo "SKIP: Slurm shows it [$st] at $(TZ=America/Los_Angeles date +%H:%M) PST, not idle: no job of ours submitted" > $V
      say "$n: $(cat $V)"; note "t910: $n left out: $(cut -c1-300 $V)"; continue
    fi
  fi
  start_run $C stage-check-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/node-check.sh --node $n --time 2 \
    --name stage-check-$s --purpose "t910 pre-check of $n, seconds, no device use: free hugepages, memory, chips that read all ones" \
    || { sed -i 's/^FAIL/SKIP/' $V; say "$n: $(cat $V)"; note "t910: $n left out: $(cut -c1-300 $V)"; continue; }
  crun=$(cat $C); say "$n: pre-check run $crun"
  if ! wait_run $crun 720; then
    $SUB cancel $crun 2>&1 | tail -3
    echo "SKIP: pre-check run $crun had not ended 12 min after its submit (another job on the node first): our run cancelled" > $V
    say "$n: $(cat $V)"; note "t910: $n left out: $(cut -c1-300 $V)"; continue
  fi
  crc=$(tr '\n' ' ' < $D/$crun/run.rc 2>/dev/null); fit=$(grep -h '^NODE_CHECK=' $D/$crun/job-*.out 2>/dev/null | tail -1)
  cj=$(ls $D/$crun/job-*.rc 2>/dev/null | sed 's/.*job-\([0-9]*\)\.rc/\1/' | paste -sd,)
  hp=$(grep -hE '^HugePages_(Total|Free)' $D/$crun/job-*.out 2>/dev/null | tr -s ' ' | paste -sd' ')
  det=$(grep -hE '^\[node-check\]|all ones|0xffffffff|memory' $D/$crun/job-*.out $D/$crun/slurm-*.out 2>/dev/null | tail -2 | paste -sd';' | cut -c1-220)
  say "$n: pre-check run.rc [$crc] job ${cj:-none} $fit $hp $det"
  if [ "$fit" != NODE_CHECK=fit ] || ! grep -q 'RUN_RC=0' <<<"$crc"; then
    echo "SKIP: pre-check run $crun (job ${cj:-none}): ${fit:-did not run} ($hp; $det; run.rc $crc)" > $V
    say "$n: $(cat $V)"; note "t910: $n left out: $(cut -c1-300 $V)"; continue
  fi
  [ -e $T/check-$n.fit ] || { note "t910: $n pre-check passed (job $cj): $hp; $det. Its cold-start step and stage job come next"; echo "$crun job $cj" > $T/check-$n.fit; }
  if [ "${PHASE:-all}" = check ]; then say "$n: pre-check passed; its cold-start step and stage job run in the next phase"; continue; fi
  start_run $W stage-warm-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/warm-node.sh --node $n --time 10 --repeat 3 \
    --name stage-warm-$s \
    --purpose "t910 cold-start step for $n, no device use: read the weights and kernel caches into its page cache" \
    || { say "$n: $(cat $V)"; note "t910: exabox node $n NOT added: $(cut -c1-300 $V)"; continue; }
  wrun=$(cat $W); say "$n: cold-start run $wrun"
  wait_run $wrun 4200 || { say "$n: relaunch this script once run $wrun is over"; exit 75; }
  wrc=$(tr '\n' ' ' < $D/$wrun/run.rc 2>/dev/null); say "$n: cold-start run.rc [$wrc] $(grep -h '^\[warm\] read ended' $D/$wrun/job-*.out 2>/dev/null | paste -sd';')"
  why=; grep -q 'RUN_RC=0' <<<"$wrc" || why="cold-start run $wrun did not end rc 0 ($wrc)"
  if [ -z "$why" ]; then
    start_run $S stage-$s tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-batch.sh \
      --with tt-project/exabox/jobs/test_fh_batch.py --env FH_BATCH_ARMS=dense --env FH_BATCH_SEEDS=0 --env FH_BATCH_REPS=2 \
      --node $n --time 10 --repeat 2 --name stage-$s \
      --purpose "t910 stage job: the first device job of ours on $n after its pre-check and cold-start step (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node" \
      || { say "$n: $(cat $V)"; note "t910: exabox node $n NOT added: $(cut -c1-300 $V)"; continue; }
    run=$(cat $S); say "$n: stage run $run"
    wait_run $run 4200 || { say "$n: relaunch this script once run $run is over"; exit 75; }
    R=$D/$run; rrc=$(tr '\n' ' ' < $R/run.rc 2>/dev/null); rows=$(grep -c . $R/batch-rows.jsonl 2>/dev/null)
    md5=$(md5sum $R/mp4/dense_f158_s0.mp4 2>/dev/null | cut -d' ' -f1)
    grep -q 'RUN_RC=0' <<<"$rrc" || why="run rc is not 0 ($rrc)"
    [ -n "$why" ] || [ "${rows:-0}" = 2 ] || why="${rows:-0} rows of 2"
    [ -n "$why" ] || [ "$md5" = $REF ] || why="seed 0 clip md5 ${md5:-none} is not the reference"
  else run=$wrun; R=$D/$wrun; fi
  st=$(xr "sinfo -h -N -n $n -o %T 2>/dev/null | grep -vi topology | sort -u | paste -sd,")  # a dropped ssh must not read as a sick node
  [ -n "$st" ] || { say "$n: could not read the node's state after run $run (the shared connection): relaunch this script"; exit 75; }
  jobs=$(ls $D/$crun/job-*.rc $D/$wrun/job-*.rc $R/job-*.rc 2>/dev/null | sed 's/.*job-\([0-9]*\)\.rc/\1/' | sort -u | paste -sd,)
  say "$n: run.rc [$rrc] rows ${rows:-0} md5 ${md5:-none} node state after [$st] jobs $jobs"
  sick=; case $st in idle|allocated|mixed|completing) ;; *) sick=1; why="node state after the run is [$st]${why:+; $why}";; esac
  stamp=$(date -u +%FT%TZ)
  if [ -z "$why" ]; then
    x "echo '$stamp cleared by t910 runs $crun, $wrun and $run (jobs $jobs): hugepages free, rc 0, 2 rows, reference clip, node $st afterwards' > $F/nodes/$n.ok && echo '$stamp stage node=$n run=$run cleared' >> $F/alloc.log" \
      || { say "$n: passed but the .ok file could not be written (ssh or lock): relaunch this script"; exit 75; }
    echo "PASS: runs $crun, $wrun and $run (jobs $jobs) rc 0, 2 rows, md5 equal, node $st afterwards; .ok written $stamp" > $V
    $TTP machines change add exabox "/data/smarton/fasth3/nodes/$n.ok: FastH3's wrapper now also sends jobs to $n (charter Resources: up to 4 nodes; cleared by t910 runs $crun, $wrun and $run, jobs $jobs)" \
      --undo "none: stays while the node is healthy; take the node out with: tt-project/harness/bin/fasth3-exabox-conn ssh rm /data/smarton/fasth3/nodes/$n.ok" --expires 7d 2>&1 | tail -1 | tee -a $T/ledger.log
    note "t910: exabox node $n ADDED for FastH3 device jobs (jobs $jobs rc 0, 2 rows, reference clip, node $st). Waiting tasks can move pending jobs there: tt-project/exabox/submit.sh move <jobid>"
  else
    x "echo '$stamp t910 stage run $run: $why' >> $F/nodes/$n.bad" || say "$n: the .bad line could not be written (ssh or lock)"
    echo "FAIL: run $run (jobs $jobs): $why" > $V
    note "t910: exabox node $n NOT added: $(cut -c1-300 $V)"
    [ -z "$sick" ] || { say "$n: $(cat $V): the node is unhealthy after our run, stopping"; exit 1; }
  fi
  say "$n: $(cat $V)"
done
say "staging over (phase ${PHASE:-all}): $(for n in "$@"; do echo "$n $(cut -d: -f1 $T/stage-$n.verdict 2>/dev/null)"; done | paste -sd';')"
