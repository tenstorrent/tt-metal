#!/bin/bash
# One shot since run 5733 (12-08, coordinator update): this driver never waits for a node and never submits twice. No idle
# node: exit 6. A refused submit or a pre-check that ended RUN_RC=11/75: exit 11, the node marked state/bad.<node>. The
# wait for an idle node is probe-idle.sh (at most one read of the cluster per 10 minutes), run by the daemon.
# t1516 step 4 driver (12-08): waits for a node of partition bh_wan_machines that sinfo shows exactly idle, then runs
# the seconds-long pre-check batch, the two smoke clips of task 1451's lane and the match against blx04's twins.
# Every submit goes through call1516.sh (the node exactly idle with an empty queue, then the toolkit's guarded submit),
# so no job of ours displaces anybody. A model wake was too slow for this: b05u08 was idle 11:11-11:18 EST and gone.
# Launch: ttp detach wait1516 --idle-ok "waits on an idle bh_wan_machines node and on its exabox runs" --resumable \
#           -- bash tt-project/t1516/wait1516.sh
# State, so a restart submits nothing twice (tt-project/t1516/state/):
#   end                the driver's time cap (epoch), kept across restarts
#   check.pending, stage.pending   written before a submit is tried, removed once its outcome is known
#   chk.<node>.run     "<run> <node> <epoch>" of a node's pre-check; fit.<node> its pass (good for 6 h); bad.<node> a fail
#   retest.<node>      newer than bad.<node>: a repair of the node was reported, one new pre-check may test it
#   stage.run          "<run> <node> <epoch>" of the stage run being waited on; stage.<n>.done one that kept no clip pair
#   stage.matched      the stage run the match was made from
# Exit: 0 match table written and every sum equal; 3, 4 the match's own (input missing, a sum differs); 6 no idle node
# before the cap; 8 stage runs used up, a run that never ended, a fetch that failed or an unexpected run result;
# 9 the pre-check failed on a node (a chip that does not read is told to Quad, never reset by us); 10 a set-up check
# failed; 14 a submit whose outcome is not known (resolve by hand, never guess).
cd /home/smarton/fasth3/tt-metal || exit 2
T=${WAIT1516_T:-tt-project/harness/bin/ttp}; C=tt-project/harness/bin/fasth3-exabox-conn; X=${WAIT1516_X:-tt-project/exabox/submit.sh}
K=tt-project/t1516; ST=${WAIT1516_ST:-$K/state}; O=${WAIT1516_O:-tmp/t1516}; DX=${WAIT1516_DX:-/home/smarton/fasth3/data/exabox}
MO=${WAIT1516_MO:-/home/smarton/fasth3/data/t1516/match}; F=/data/smarton/fasth3; KEY=t1516-wait
CALL=${WAIT1516_CALL:-$K/call1516.sh}; PROBE=${WAIT1516_PROBE:-$K/probe-idle.sh}; MATCH=${WAIT1516_MATCH:-tt-project/t1451/match1451.sh}
TPC=${WAIT1516_TPC:-tt-project/harness/bin/tp-commit}; NAP=${WAIT1516_NAP:-sleep}
mkdir -p $ST $O $MO || exit 2
[ -s $ST/end ] || echo $(( $(date +%s) + ${WAIT1516_HOURS:-16} * 3600 )) > $ST/end; END=$(cat $ST/end)
say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M:%S') EST $*"; }
rep() { $T progress report "$1" --key $KEY "$2" > /dev/null 2>&1; }
note() { say "note: $1"; $T note "$1" > /dev/null 2>&1; }
ledger() { $T machines change add exabox "$1" --undo "$2" --expires 5d > /dev/null 2>&1 || say "ledger add failed: $1"; }

status() {  # status <run> <polls> <seconds between>: prints RUN_RC=<n>, DRIVER_GONE or NO_RUN once the run has ended
  local i out
  for i in $(seq $2); do
    $NAP $3; out=$($X status $1 2>&1) || continue
    echo "$out" | grep -oE 'RUN_RC=[0-9]+|DRIVER_GONE|NO_RUN' | tail -n 1; return 0
  done
  return 1
}
evid() {  # evid <node> <epoch before our submit> <label>: every user's jobs on the node since then (AUTOMOVE-FIRST)
  local m=$(( ($(date +%s) - $2) / 60 + 3 ))
  { echo "== $3 | $1 | read $(date -u +%FT%TZ), jobs since now-${m}minutes"
    $T lock exabox -- $C ssh "sacct -a -X -n -P -N $1 -S now-${m}minutes -o jobid,user,partition,state,start,end,jobname | cut -c1-200"; } >> $O/submit-sacct.txt 2>&1
}
submit() {  # submit <node> <check|stage>: 0 submitted (run name in RUN), 1 nothing submitted
  local n=$1 m=$2 rc f=stage; [ $m != check ] || f=chk
  echo "$n $(date +%s)" > $ST/$m.pending
  bash $CALL $n $m > $O/call-$m.log 2>&1; rc=$?
  tail -n 3 $O/call-$m.log | cut -c1-300
  case $rc in
    0) RUN=$(cat $O/$f.run); rm -f $ST/$m.pending; return 0;;
    3|4|5) rm -f $ST/$m.pending; note "t1516 wait: a set-up check failed before the $m submit on $n (call1516.sh rc $rc): nothing submitted, driver stopped"; rep failure "set-up check rc $rc before the $m submit on $n"; exit 10;;
    7|12[6-9]|1[3-9][0-9]|2[0-4][0-9]) note "t1516 wait: the $m submit on $n ended unclear (call1516.sh rc $rc): driver stopped, resolve by hand"; rep failure "$m submit on $n unclear, rc $rc"; exit 14;;
    *) rm -f $ST/$m.pending; say "$m on $n: nothing submitted (rc $rc)"; rep refusal "$m on $n: nothing submitted (rc $rc: node no longer exactly idle, or connection or lock busy)"; return 1;;
  esac
}
check() {  # check <node>: the pre-check batch; 0 passed
  local n=$1 t0=$(date +%s) rr
  submit $n check || return 1
  echo "$RUN $n $t0" > $ST/chk.$n.run
  ledger "t1516: run folder $F/runs/$RUN on exabox (pre-check batch of $n, partition bh_wan_machines)" "$C ssh \"rm -rf $F/runs/$RUN\""
  rr=$(status $RUN 15 60) || { note "t1516 wait: pre-check run $RUN on $n did not end within 15 polls: driver stopped"; rep stall "pre-check run $RUN not ended"; exit 8; }
  evid $n $t0 "pre-check $RUN $rr"
  case $rr in
    RUN_RC=0) touch $ST/fit.$n; ledger "t1516: file $F/nodes/$n.fit on exabox (pre-check pass of $n)" "$C ssh \"rm -f $F/nodes/$n.fit\""
      note "t1516 wait: pre-check run $RUN on $n (bh_wan_machines) passed: every chip read, host memory fine"; rep result "pre-check passed on $n"; return 0;;
    RUN_RC=11|RUN_RC=75)  # not only a refusal: a pre-check job that ran and failed leaves the run no usable node and it also ends RUN_RC=11 (12-08: jobs 265152, 265162, 265198, 265230)
      touch $ST/bad.$n; note "t1516 wait: pre-check run $RUN on $n ended $rr: the guard refused it, or its job failed and left the run no usable node (its run.log says which); node left out here, driver stopped, no second try"; rep refusal "pre-check on $n ended $rr"; exit 11;;
    *) touch $ST/bad.$n; note "t1516 wait: pre-check run $RUN on $n ended $rr: node left out, driver stopped (a chip that does not read goes to Quad; no reset by us)"; rep failure "pre-check on $n ended $rr"; exit 9;;
  esac
}
stage_wait() {  # the stage run on record: wait for its end, fetch, then the match or another try
  local run n t0 rr k c x
  read run n t0 < $ST/stage.run
  rr=$(status $run 110 120) || { note "t1516 wait: stage run $run on $n did not end within 110 polls: driver stopped"; rep stall "stage run $run not ended"; exit 8; }
  evid $n $t0 "stage $run $rr"
  [ ! -s $ST/chk.$n.run ] || { read c x < $ST/chk.$n.run; timeout 120 $X fetch $c > $O/fetch-chk.log 2>&1; $NAP 60; }
  timeout 900 $X fetch $run > $O/fetch-stage.log 2>&1 || { $NAP 60; timeout 900 $X fetch $run > $O/fetch-stage.log 2>&1; } \
    || { note "t1516 wait: fetch of stage run $run ($rr) failed twice: driver stopped"; rep failure "fetch of $run failed"; exit 8; }
  git diff --quiet -- tt-project/exabox/JOBS.md || $TPC "tt-project: t1516 exabox JOBS.md after run $run" tt-project/exabox/JOBS.md > $O/tp-jobs.log 2>&1
  note "t1516 wait: stage run $run on $n (bh_wan_machines) ended $rr; fetched to $DX/$run"
  if [ -s $DX/$run/parts/parts.sha256 ] && [ -s $DX/$run/parts/clips.sha256 ]; then
    [ "$rr" != RUN_RC=0 ] || ledger "t1516: file $F/nodes/$n.ok on exabox (staging batch of $n ended clean)" "$C ssh \"rm -f $F/nodes/$n.ok\""
    mv $ST/stage.run $ST/stage.matched
    MATCH_RUN=$DX/$run MATCH_OUT=$MO bash $MATCH > $O/match.out 2>&1; k=$?
    [ ! -s $MO/match.md ] || cp $MO/match.md $K/match.md
    note "t1516 wait: match of run $run against blx04's twins ended rc $k (0 every sum equal, 4 a sum differs): $MO/match.md"
    [ $k = 0 ] && rep result "match made from $run" || rep failure "match rc $k from $run"
    exit $k
  fi
  k=$(ls $ST/stage.*.done 2>/dev/null | wc -l); mv $ST/stage.run $ST/stage.$((k + 1)).done
  case $rr in
    RUN_RC=11) rm -f $ST/fit.$n; rep refusal "stage run $run refused ($rr)";;
    RUN_RC=75|RUN_RC=77) rep refusal "stage run $run ended $rr with clips left";;
    *) note "t1516 wait: stage run $run on $n ended $rr with no clip pair: driver stopped"; rep failure "stage run $run ended $rr"; exit 8;;
  esac
}

for m in check stage; do
  [ ! -e $ST/$m.pending ] || { note "t1516 wait: restart found $ST/$m.pending ($(cat $ST/$m.pending)): a $m submit whose outcome is not known; driver stopped, resolve by hand"; exit 14; }
done
say "start: cap $(TZ=America/Toronto date -d @$END '+%m-%d %H:%M') EST"
while [ $(date +%s) -lt $END ]; do
  if [ -s $ST/stage.run ]; then stage_wait; continue; fi
  [ $(ls $ST/stage.*.done 2>/dev/null | wc -l) -lt 3 ] || { note "t1516 wait: 3 stage runs ended without both clips: driver stopped"; rep failure "3 stage runs without both clips"; exit 8; }
  line=$(bash $PROBE 2>/dev/null) || { say "no idle node now: nothing submitted; the probe is the wait, not this driver"; exit 6; }
  N=; for c in ${line##*now: }; do case $c in bh-glx-120-b0[2-5]u0[28]) { [ -n "$(find $ST/bad.$c -mmin -1440 2>/dev/null)" ] && [ ! $ST/retest.$c -nt $ST/bad.$c ]; } || { N=$c; break; };; esac; done
  [ -n "$N" ] || { say "no idle node that is not marked bad here: nothing submitted"; exit 6; }
  say "idle: $N"
  if [ -z "$(find $ST/fit.$N -mmin -360 2>/dev/null)" ]; then check $N || { say "pre-check on $N: nothing submitted; no second try"; exit 11; }; fi
  t0=$(date +%s)
  submit $N stage || { say "stage on $N: nothing submitted; no second try"; exit 11; }
  echo "$RUN $N $t0" > $ST/stage.run
  ledger "t1516: run folder $F/runs/$RUN on exabox (staging batch and two smoke clips on $N, partition bh_wan_machines)" "$C ssh \"rm -rf $F/runs/$RUN\""
  note "t1516 wait: stage run $RUN submitted to $N (bh_wan_machines), jobs of at most 30 min"
done
note "t1516 wait: no exactly idle bh_wan_machines node of ours before the cap: nothing more submitted"; rep stall "no idle node before the cap"; exit 6
