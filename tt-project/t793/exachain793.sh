#!/bin/bash
# t793 exabox driver (runs here, detached; no device of blx04 is touched). The 10Eros-Max scoreboard cells at
# 4 forwards as one run of tt-project/exabox/submit.sh on one named node (rows compared with each other share the
# node): every 10 min job loads the model once and runs the cells that fit, both arms of a cell interleaved in the
# same process (exa793.sh, test_t793_alt.py). The run repeats its job while cells are left and the last job made
# progress (the first jobs of a new tree compile kernels). The ended run is fetched and its out/ merged into
# /home/smarton/fasth3/data/t793/out_exa (the layout table793.py reads). A run that used up its repeats with cells
# left and progress in its last job gets one more run on the same node.
# State: exa.state (<key> pending | <key> run <run> | <key> refused). Relaunch unchanged: a run already submitted
# is adopted, not submitted again; a key left at "pending" stops its unit (a submit died midway: look at
# `tt-project/exabox/submit.sh jobs` before clearing it, a guess would submit a duplicate).
# Results: exa.results (one line per run), exa.log, exa.done (0 = every cell done, else 1). Slurm job rows:
# tt-project/exabox/JOBS.md.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t793; X=$P/exabox; R=/home/smarton/fasth3/data/t793; K=/home/smarton/fasth3/data/t772
S=$D/exa.state; L=$D/exa.log; M=$D/exa.done
NODE=${T793_NODE:-bh-glx-120-a07u08}; WT=$P/worktrees/t793
CELLS=${T793_CELLS:-243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol}
rm -f $M; RC=1; trap 'echo $RC > $M' EXIT
say() { echo "[exa793 $(TZ=America/Los_Angeles date '+%m-%d %H:%M') PST] $*" | tee -a $L; }
last() { awk -v k="$1" '$1 == k {l = $2 " " $3} END {print l}' $S 2>/dev/null; }
left() {  # cells without a done file in the merged output
  local c frames task arms n=0
  for c in ${CELLS//,/ }; do IFS=: read -r frames task arms <<<"$c"
    [ -e $R/out_exa/eros4_f${frames}_$task/$arms/done ] || n=$((n + 1)); done
  echo $n
}
unit() {  # <key> <repeat>: 0 run ended (whatever its result), 1 nothing submitted, 14 pending
  local key=$1 rep=$2 st run= out rc i ids
  st=$(last $key)
  case $st in
    pending*) say "$key: an earlier driver died inside the submit call: resolve by hand (see the header)"; return 14;;
    run\ *) run=${st#run }; say "$key: adopting run $run";;
    *) for i in $(seq 30); do
         echo "$key pending" >> $S; sync
         out=$($X/submit.sh $WT $D/exa793.sh --with $D/test_t793_alt.py --with $K/key_first.png \
           --with $K/key_last.png --env T793_CELLS=$CELLS --env T793_MODEL=eros4 --env T793_CYCLES=3 --node $NODE \
           --wait-node 240 --time 10 --repeat $rep --name t793-$key \
           --purpose "t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job ($CELLS)" 2>&1 < /dev/null); rc=$?
         echo "$out" | tail -25 >> $L
         run=$(echo "$out" | sed -n 's/^run=//p' | tail -1)
         if [ -n "$run" ]; then echo "$key run $run" >> $S; sync; say "$key: run $run submitted for $NODE"; break; fi
         echo "$key refused" >> $S; sync
         # 75: the exabox lock is busy; 255: the alias is down; 5: the wrapper refused (a tree in use, a failed sync)
         case $rc in 75|255|5) say "$key: submit rc $rc (try $i): again in 2 min"; sleep 120;; *) say "$key: submit failed (rc $rc)"; return 1;; esac
       done
       [ -n "$run" ] || { say "$key: no submit went through"; return 1; };;
  esac
  until $X/submit.sh status $run > $D/exa.$key.status 2>&1; do sleep 120; done
  tail -3 $D/exa.$key.status >> $L
  for i in 1 2 3; do out=$($X/submit.sh fetch $run 2>&1 | tail -1) && [ -d "$out/out" ] && break; sleep 60; done
  if [ -d "$out/out" ]; then mkdir -p $R/out_exa && cp -a $out/out/. $R/out_exa/; else say "$key: fetch of $run brought no out/ ($out)"; fi
  ids=$(ls $out/job-*.rc 2>/dev/null | sed 's/.*job-//; s/\.rc//' | sort -n | paste -sd,)
  echo "$key run=$run $(grep -hoE 'RUN_RC=[0-9]+' $out/run.rc 2>/dev/null | tail -1) jobs=$ids node=$(ls $out/node-*.txt 2>/dev/null | sed 's/.*node-//; s/\.txt//' | paste -sd+) cells_left=$(left) pytest_fails=$(cat $out/job-*.out 2>/dev/null | grep -c '^T793_PYTEST_FAIL') fetched=$out" >> $D/exa.results
  $X/submit.sh jobs > /dev/null 2>&1 || true  # refreshes tt-project/exabox/JOBS.md (id, node, start, end per job)
  say "$key: run $run ended: $(tail -1 $D/exa.results)"
  ttp note "t793 exabox run $run ($key) ended: Slurm jobs $ids on $NODE, cells left $(left) of 5; job rows in tt-project/exabox/JOBS.md" > /dev/null 2>&1 || true
  ttp progress report $([ "$(left)" = 0 ] && echo result || echo failure) --key t793-exa-$key "run $run ended, cells left $(left) of 5" > /dev/null 2>&1 || true
}
unit e1 12; rc=$?
if [ $rc = 0 ] && [ "$(left)" != 0 ]; then
  run=$(last e1 | cut -d' ' -f2); lastout=$(ls $R/../exabox/$run/job-*.out 2>/dev/null | sort -V | tail -1)
  if grep -q 'T793_EXIT=75' "${lastout:-/dev/null}"; then unit e1.2 12; rc=$?
  else say "e1: cells left and the last job did not end with progress kept: no second run"; fi
fi
[ $rc = 0 ] && [ "$(left)" = 0 ] && RC=0
say "ended: cells left $(left) of 5 (unit rc $rc)"; exit $RC
