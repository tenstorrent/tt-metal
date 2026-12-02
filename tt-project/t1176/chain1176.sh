#!/bin/bash
# chain1176.sh <name>: the one blx04 broker job of task #1176 and its compare.
# Job: run1176.sh on tree 3159993419c8 (job 250's tree), label v1t.rb (the four speed defaults switched back), plan
# c4r-r-f8-x-s42.1,c4r-r-f8-x-s42.2: arm x (every forward fed ComfyUI's own input) twice in one load, the hidden rows of
# forward 1 read back after every block. Two jobs at most: a second one only when the broker preempted or killed the
# first, the queue cancelled it before it started, or its own clock stopped it before both clips were kept (the driver
# skips a kept clip); a job that failed is reported, not rerun. It queues behind every other tenant (no urgent tag).
# After it: cmp1176.py (CPU, through fasth3-cpu). Launch:
#   ttp detach --idle-ok "waits on the blx04 broker" --results '<this folder>/<name>.results' t1176-<name> -- bash chain1176.sh <name>
set -eo pipefail
N=${1:?name}
SHA=3159993419c835d11bfd3161d1c3a7cc22552e8c; LABEL=v1t.rb; PLAN=c4r-r-f8-x-s42.1,c4r-r-f8-x-s42.2; OPT=-
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1176; R=/home/smarton/fasth3/data/t1176; O=$R/out/$LABEL
unset FH_URGENT_TASK
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; FAIL=0
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=2
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
say() { echo "$(now) $*" | tee -a $D/$N.results; }
device_fault_after() {
  grep -lE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' /var/log/tt-device-broker/*_"$1".log 2>/dev/null | head -1
}
submit() {
  local out rc
  out=$(bash $D/blx04-submit.sh "$1" 2>&1); rc=$?
  echo "$out"
  if echo "$out" | grep -q '^job='; then
    ttp note "task #1176 ($P/t1176/): blx04 job $(echo "$out" | sed -n 's/^job=//p' | head -1) submitted at $(now): the ErosMax low-step file, text scene, arm x twice with forward 1's rows read back after every block" > /dev/null 2>&1 || true
  fi
  return $rc
}
for i in $(seq 1 240); do
  $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1 && break
  [ $i = 1 ] && say "waiting for the blx04 broker (fasth3-box-health blx04)"
  sleep 120
done
mkdir -p $R
spec=$D/spec-$N.txt
printf 'ID=t1176-%s\nTASK=t1176\nCONFIG=t1176-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1176.sh %s %s 570 %s %s\n' \
  $N $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL $PLAN $OPT > $spec
bash $D/run1176.sh $SHA $LABEL check $PLAN $OPT >> $D/$N.log 2>&1 || { say "the input check failed: $(tail -1 $D/$N.log)"; FAIL=3; exit 3; }
ran=0
for k in 1 2; do
  set +e
  chain_job $N.$k submit $spec < /dev/null; rc=$?
  set -e
  id=${CHAIN_JOB_ID:-}; st=${CHAIN_JOB_STATUS:-}; ex=${CHAIN_JOB_EXIT:-}
  [ -n "$id" ] || { say "no job was submitted (chain_job rc $rc)"; FAIL=11; exit 11; }
  echo "$id" >> $D/$N.ran
  say "job $id ended: status $st, exit $ex"
  [ "$rc" != 0 ] || { ran=1; break; }
  fault=$(device_fault_after "$id")
  [ -z "$fault" ] || { say "safety stop: the broker log of job $id names a device fault ($fault); no retry"; FAIL=9; exit 9; }
  case "$st" in
    *CANCEL*|*cancel*|*expired*|*preempt*|*PREEMPT*|*kill*|*KILL*)
      [ $k -lt 2 ] || { say "job $id did not run to its end ($st) and no try is left: stop"; FAIL=1; break; }
      say "job $id did not run to its end ($st): one more try (the driver skips kept clips)"; sleep 120; continue ;;
  esac
  if [ "$ex" = 7 ]; then
    ran=1
    [ $k -lt 2 ] || { say "job $id was stopped by its own clock (exit 7) and no job is left: what it kept is compared"; FAIL=7; break; }
    say "job $id was stopped by its own clock (exit 7): the second and last job takes the clip that is left"; sleep 60; continue
  fi
  say "job $id: status $st, exit $ex: stop, no second job"; FAIL=${ex:-1}; [ "$FAIL" != 0 ] || FAIL=1; break
done
[ "$ran" = 1 ] || { [ "$FAIL" != 0 ] || FAIL=1; exit $FAIL; }
cd $D
(cd $R/cwd && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I -B $D/cmp1176.py $R/comfy $O $D/blocks-$N.txt) >> $D/$N.log 2>&1 \
  && say "compare written: $D/blocks-$N.txt" || { say "the compare failed: $(tail -1 $D/$N.log)"; [ "$FAIL" != 0 ] || FAIL=5; }
exit $FAIL
