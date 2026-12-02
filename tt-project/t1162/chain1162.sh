#!/bin/bash
# chain1162.sh <name>: the one blx04 broker job of task #1162 and its compare.
# Job: run1162.sh on tree 3159993419c8 (job 168's tree), label v1t.rb (the four speed defaults switched back), plan
# c4r-r-f8-x-s42 (every forward fed ComfyUI's own input), optional c4r-r-f8-y-s42 (the same with ComfyUI's RoPE
# frequencies). One job only: a second one is submitted only when the broker preempted or killed the first, or the
# queue cancelled it before it started; a job that failed or ran out of its clock is reported, not rerun.
# After it: cmp1125.py over the twins (CPU, through fasth3-cpu). Launch:
#   ttp detach --idle-ok "waits on the blx04 broker" t1162-<name> -- bash chain1162.sh <name>
set -eo pipefail
N=${1:?name}
SHA=3159993419c835d11bfd3161d1c3a7cc22552e8c; LABEL=v1t.rb; PLAN=c4r-r-f8-x-s42; OPT=c4r-r-f8-y-s42
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1162; R=/home/smarton/fasth3/data/t1162; O=$R/out/$LABEL
export FH_URGENT_TASK=t1162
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
    ttp note "task #1162 ($P/t1162/): blx04 job $(echo "$out" | sed -n 's/^job=//p' | head -1) submitted at $(now), the text-scene twins fed ComfyUI's input at every forward" > /dev/null 2>&1 || true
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
printf 'ID=t1162-%s\nTASK=t1162\nCONFIG=t1162-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/run1162.sh %s %s 570 %s %s\n' \
  $N $LABEL $R $P/t636/env636.yaml $D $SHA $LABEL $PLAN $OPT > $spec
bash $D/run1162.sh $SHA $LABEL check $PLAN $OPT >> $D/$N.log 2>&1 || { say "the input check failed: $(tail -1 $D/$N.log)"; FAIL=3; exit 3; }
ran=0
for k in 1 2 3; do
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
      [ $k -lt 3 ] || { say "job $id did not run to its end ($st) and no try is left: stop"; FAIL=1; break; }
      say "job $id did not run to its end ($st): one more try (the driver skips kept clips)"; sleep 120; continue ;;
  esac
  if [ "$ex" = 7 ]; then ran=1; say "job $id was stopped by its own clock (exit 7): what it kept is compared, no second job"; FAIL=7; break; fi
  say "job $id: status $st, exit $ex: stop, no second job"; FAIL=${ex:-1}; [ "$FAIL" != 0 ] || FAIL=1; break
done
[ "$ran" = 1 ] || { [ "$FAIL" != 0 ] || FAIL=1; exit $FAIL; }
cd $D
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $P/t1125/cmp1125.py $O $D/cmp-$N.txt >> $D/$N.log 2>&1 \
  && say "compare written: $D/cmp-$N.txt" || { say "the compare failed: $(tail -1 $D/$N.log)"; [ "$FAIL" != 0 ] || FAIL=5; }
exit $FAIL
