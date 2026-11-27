#!/bin/bash
# t800 stage.sh: clear FastH3's third and fourth exabox node, one at a time (coordinator, 04:15 PST 11-27).
# Per node: one stage job of ours (the batched dense 6 s job on tree t764tip, whose weights and kernel cache are
# on /data for every node), named stage-* so fh-submit.sh lets it onto a node that is not cleared yet. Pass =
# the run ends rc 0 with its 2 rows and the reference clip, and Slurm still shows the node idle or allocated
# afterwards: then /data/smarton/fasth3/nodes/<node>.ok is written and "auto" uses the node. Fail = a line in
# nodes/<node>.bad, no .ok, and the next node is not tried. State per node: stage-<node>.run (the run's name)
# and stage-<node>.verdict here, so a relaunch adopts the run and never submits a second one.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t800; D=/home/smarton/fasth3/data/exabox; F=/data/smarton/fasth3; REF=a38d0b828c08289b1323836d82cedb4c
x() { timeout 100 tt-project/harness/bin/ttp lock exabox -- ssh -o BatchMode=yes -o ConnectTimeout=15 exabox-login "$1"; }
say() { echo "[stage $(date -u +%T)] $*"; }
for n in bh-glx-120-a09u02 bh-glx-120-a09u08; do
  S=$T/stage-$n.run; V=$T/stage-$n.verdict
  if [ -s $V ]; then say "$n: $(cat $V)"; grep -q '^PASS' $V || exit 1; continue; fi
  if [ ! -s $S ]; then
    out=$(tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-batch.sh \
      --with tt-project/exabox/jobs/test_fh_batch.py --env FH_BATCH_ARMS=dense --env FH_BATCH_SEEDS=0 --env FH_BATCH_REPS=2 \
      --node $n --time 10 --repeat 3 --name stage-${n##*-} \
      --purpose "t800 stage job: the first job of ours on $n (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node" 2>&1); rc=$?
    echo "$out" | tail -15
    run=$(grep -oE "stage-${n##*-}-[0-9]+T[0-9]+" <<<"$out" | head -1)
    [ $rc = 0 ] && [ -n "$run" ] || { echo "FAIL: submit rc=$rc: $(tail -1 <<<"$out" | cut -c1-200)" > $V; say "$n: $(cat $V)"; exit 1; }
    echo "$run" > $S
  fi
  run=$(cat $S); say "$n: run $run"; t0=$(date +%s)
  while :; do
    o=$(timeout 60 tt-project/exabox/submit.sh status $run 2>&1); rc=$?
    [ $rc != 0 ] || break
    [ $(( $(date +%s) - t0 )) -lt 4200 ] || { say "$n: run $run not over after 70 min: $(tail -1 <<<"$o")"; exit 75; }
    sleep 60
  done
  tt-project/exabox/submit.sh fetch $run 2>&1 | tail -2
  R=$D/$run; rrc=$(tr '\n' ' ' < $R/run.rc 2>/dev/null); rows=$(grep -c . $R/batch-rows.jsonl 2>/dev/null)
  md5=$(md5sum $R/mp4/dense_f158_s0.mp4 2>/dev/null | cut -d' ' -f1)
  st=$(x "sinfo -h -N -n $n -o %T 2>/dev/null | grep -vi topology | sort -u | paste -sd,")
  jobs=$(ls $R/job-*.rc 2>/dev/null | sed 's/.*job-\([0-9]*\)\.rc/\1/' | paste -sd,)
  say "$n: run.rc [$rrc] rows ${rows:-0} md5 ${md5:-none} node state after [$st] jobs $jobs"
  why=
  grep -q 'RUN_RC=0' <<<"$rrc" || why="run rc is not 0 ($rrc)"
  [ -n "$why" ] || [ "${rows:-0}" = 2 ] || why="${rows:-0} rows of 2"
  [ -n "$why" ] || [ "$md5" = $REF ] || why="seed 0 clip md5 ${md5:-none} is not the reference"
  [ -n "$why" ] || case $st in idle|allocated|mixed|completing) ;; *) why="node state after the run is [$st]";; esac
  stamp=$(date -u +%FT%TZ)
  if [ -z "$why" ]; then
    x "echo '$stamp cleared by t800 run $run (jobs $jobs): rc 0, 2 rows, reference clip, node $st afterwards' > $F/nodes/$n.ok && echo '$stamp stage node=$n run=$run cleared' >> $F/alloc.log" \
      || { say "$n: passed but the .ok file could not be written (ssh): relaunch this script"; exit 75; }
    echo "PASS: run $run (jobs $jobs) rc 0, 2 rows, md5 equal, node $st afterwards; .ok written $stamp" > $V
  else
    x "echo '$stamp t800 stage run $run: $why' >> $F/nodes/$n.bad"
    echo "FAIL: run $run (jobs $jobs): $why" > $V
  fi
  say "$n: $(cat $V)"; grep -q '^PASS' $V || exit 1
done
say "both staged nodes are cleared"
