#!/bin/bash
# t772 exabox driver (runs here, detached; no device of blx04 is touched). Waits until #778's exabox recipe
# works (the "First clip in" line at the top of tt-project/exabox/EXABOX.md), then runs the 10Eros-Max units of
# stage 1 on exabox as two runs of tt-project/exabox/submit.sh side by side, each on its own named node and from
# its own staged tree (a tree with a queued job cannot take a second run): every compared pair shares a run and so
# a node. Each ended run is fetched and its out/ merged into /home/smarton/fasth3/data/t772/out_exa (the layout
# eval772.py --root reads; <arm>/box names the node and job). A run that used up its repeats with arms left and
# progress in its last job gets one more run on the same node.
# State: exa.state (<key> pending | <key> run <run> | <key> refused). Relaunch unchanged: a run already submitted
# is adopted, not submitted again; a key left at "pending" stops its unit (a submit died midway: look at
# `tt-project/exabox/submit.sh jobs` before clearing it, a guess would submit a duplicate).
# Results: exa.results (one line per run), exa.log, exa.done (exit code: 0 = every arm done, else the count of
# units with arms left or not run; 11 = no recipe, nothing submitted). Slurm job rows: tt-project/exabox/JOBS.md.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t772; X=$P/exabox; R=/home/smarton/fasth3/data/t772
S=$D/exa.state; L=$D/exa.log; M=$D/exa.done
rm -f $M; RC=1; trap 'echo $RC > $M' EXIT
say() { echo "[exa772 $(TZ=America/Los_Angeles date '+%m-%d %H:%M') PST] $*" | tee -a $L; }
last() { awk -v k="$1" '$1 == k {l = $2 " " $3} END {print l}' $S 2>/dev/null; }
left() {  # <cells>: arms without a done marker in the merged output
  local cell model frames arms arm n=0
  for cell in ${1//,/ }; do IFS=: read -r model frames arms <<<"$cell"
    for arm in ${arms//+/ }; do [ -e $R/out_exa/${model}_f$frames/$arm/done.t2v+fl2v.0+1 ] || n=$((n + 1)); done; done
  echo $n
}
unit() {  # <key> <cells> <repeat> <worktree> <node>: 0 run ended (whatever its result), 1 nothing submitted, 14 pending
  local key=$1 cells=$2 rep=$3 wt=$4 node=$5 st run= out rc i ids
  st=$(last $key)
  case $st in
    pending*) say "$key: an earlier driver died inside the submit call: resolve by hand (see the header)"; return 14;;
    run\ *) run=${st#run }; say "$key: adopting run $run";;
    *) for i in $(seq 30); do
         echo "$key pending" >> $S; sync
         out=$($X/submit.sh $wt $D/exa772.sh --with $D/test_t772_drive.py --with $R/key_first.png \
           --with $R/key_last.png --env T772_CELLS=$cells --node $node --wait-node 240 --time 10 --repeat $rep \
           --name t772-$key --purpose "t772 Sol arms on 10Eros-Max, batched ($cells)" 2>&1 < /dev/null); rc=$?
         echo "$out" | tail -25 >> $L
         run=$(echo "$out" | sed -n 's/^run=//p' | tail -1)
         if [ -n "$run" ]; then echo "$key run $run" >> $S; sync; say "$key: run $run submitted for $node"; break; fi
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
  echo "$key run=$run $(grep -hoE 'RUN_RC=[0-9]+' $out/run.rc 2>/dev/null | tail -1) jobs=$ids node=$(ls $out/node-*.txt 2>/dev/null | sed 's/.*node-//; s/\.txt//' | paste -sd+) arms_left=$(left $cells) pytest_fails=$(cat $out/job-*.out 2>/dev/null | grep -c '^T772_PYTEST_FAIL') fetched=$out" >> $D/exa.results
  $X/submit.sh jobs > /dev/null 2>&1 || true  # refreshes tt-project/exabox/JOBS.md (id, node, start, end per job)
  say "$key: run $run ended: $(tail -1 $D/exa.results)"
  ttp note "t772 exabox run $run ($key) ended: Slurm jobs $ids on $node, arms left $(left $cells); job rows in tt-project/exabox/JOBS.md" > /dev/null 2>&1 || true
}
cells_run() {  # <key> <cells> <repeat> <worktree> <node>: 0 when every arm is done
  local run lastout
  unit "$@" || return $?
  [ "$(left $2)" = 0 ] && return 0
  run=$(last $1 | cut -d' ' -f2); lastout=$(ls $R/../exabox/$run/job-*.out 2>/dev/null | sort -V | tail -1)
  grep -q 'T772_EXIT=75' "${lastout:-/dev/null}" || { say "$1: arms left and the last job did not end with progress kept: no second run"; return 1; }
  unit $1.2 $2 $3 $4 $5 || return $?
  [ "$(left $2)" = 0 ]
}
n=0; until grep -q '^\*\*First clip in at' $X/EXABOX.md || grep -q 'device .*COMPLETED rc=0 | t778 6 s dense smoke' $X/JOBS.md; do
  n=$((n + 1)); [ $n -le 180 ] || { say "no working exabox recipe at the top of EXABOX.md after 6 h: nothing submitted"; RC=11; exit 11; }
  sleep 120; done
say "the exabox recipe works: $(grep -m1 '^\*\*First clip in at' $X/EXABOX.md | cut -c1-160)"
# C: 6 s (158 frames), the arms the 6 s gate still needs, against a dense run of the same node and job batch
cells_run c158 eros8:158:dense+d2+tau05+all,eros4:158:dense+hf+tau05+all 8 $P/worktrees/t772 bh-glx-120-a07u08 & pc=$!
# B: 10 s (243 frames), dense and the two schedules per forward count, plus one Sol repeat as the noise floor (#773)
cells_run b243 eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1 10 $R/t772b bh-glx-120-a07u02 & pb=$!
FAIL=0; wait $pc || FAIL=$((FAIL + 1)); wait $pb || FAIL=$((FAIL + 1))
say "ended: $FAIL of 2 units with arms left or not run"; RC=$FAIL; exit $FAIL
