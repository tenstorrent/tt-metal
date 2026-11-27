#!/bin/bash
# fh-run.sh <run dir> (exabox login node, started detached by tt-project/exabox/submit.sh): one run =
# a build job when a tree is not built for its synced state (or the run is build-only), then the device job,
# on the same node when it is still free. Each job goes through fh-submit.sh and chain_job, so a relaunch of
# this driver adopts the job already submitted instead of submitting a second one.
# Reads <run dir>/run.env (TREES NODE MIN BUILD_MIN NAME PURPOSE BUILD_ONLY PREWARM WAIT_NODE REPEAT); writes
# run.log and, at its end, run.rc ("RUN_RC=<rc> <UTC> <what>"). rc: 0 ok, 1 job failed, 4 no usable node within
# WAIT_NODE minutes, 11 submit refused, else chainlib's.
#   WAIT_NODE=M  before each submit, wait up to M minutes for a candidate that may be taken (a read-only check
#                every 2 min; nothing is queued in Slurm while it waits). 0: submit now or end refused.
#   REPEAT=N     run the device job up to N times while the job script exits 75 ("out of time, progress kept":
#                a cold weight-cache fill that does not fit one 10 min job).
set -o pipefail
B=$(dirname "$(readlink -f "$0")"); . $B/fh-lib.sh; . $B/chainlib.sh
R=$(readlink -f "${1:?fh-run.sh <run dir>}"); . $R/run.env || exit 5
: "${WAIT_NODE:=0}" "${REPEAT:=1}"
exec 9>$R/.driver.lock; flock -n 9 || { echo "[fh-run] another driver holds $R"; exit 0; }
echo $$ > $R/driver.pid; rm -f $R/run.rc
CHAIN_STATE=$R/chain.state CHAIN_BACKEND=slurm CHAIN_SSH= CHAIN_LOG=$R/run.log CHAIN_POLL=15 CHAIN_SUBMIT_TRIES=1
WHAT=start
trap 'rc=$?; echo "RUN_RC=$rc $(date -u +%FT%TZ) $WHAT" > $R/run.rc' EXIT
say() { echo "[fh-run $(date -u +%T)] $*" | tee -a $R/run.log; }
node_of() { sacct -n -X -P -j "$1" -o NodeList 2>/dev/null | head -1; }
wait_node() {  # <key> [<minutes> [<nodes>]]: return 0 once one of the nodes may be taken (or the step was submitted before)
  local key=$1 min=${2:-$WAIT_NODE} nodes=${3:-$NODE} end out cur last=
  grep -q "^$key	" $CHAIN_STATE 2>/dev/null && return 0
  [ "$min" -gt 0 ] || return 0
  end=$(( $(date +%s) + min * 60 ))
  while :; do
    out=$($B/fh-submit.sh --check --mode device --node "$nodes" 2>&1)
    if grep -q ': usable now$' <<<"$out" && [ "$(fh_slurm squeue -h -u $USER -o %i | wc -l)" -lt $FH_MAX_JOBS ]; then return 0; fi
    cur=$(sed 's/idle for only [0-9]* min/idle under 2 h/' <<<"$out")
    [ "$cur" = "$last" ] || { say "$key: waiting for a usable node (up to $min min):"; echo "$out" >> $R/run.log; last=$cur; }
    [ "$(date +%s)" -lt $end ] || { say "$key: no usable node after $min min"; return 4; }
    sleep 120
  done
}
IFS=, read -ra T <<<"$TREES"; need=0
for t in "${T[@]}"; do
  cmp -s <(grep build_key $F/trees/.$t.want 2>/dev/null) <(grep build_key $F/trees/.$t.built 2>/dev/null) || { need=1; say "tree $t needs a build"; }
done
if [ "$need" = 1 ] || [ "$BUILD_ONLY" = 1 ] || grep -q "^build	" $CHAIN_STATE 2>/dev/null; then
  WHAT=build
  bhc=0; bto=0
  for key in build build2 build3; do  # once more when the node failed the cluster's health check, once more when the build ran out of time
    wait_node $key || { WHAT="$key: no usable node"; exit 4; }
    chain_job $key $B/fh-submit.sh --mode build --dir $R --trees "$TREES" --node "$NODE" --time "$BUILD_MIN" --name "$NAME-build" \
      $([ "$PREWARM" = 1 ] && echo --prewarm) --purpose "build for: $PURPOSE"
    rc=$?; jrc=$(sed -n 's/^JOB_RC=\([0-9]*\).*/\1/p' $R/job-${CHAIN_JOB_ID:-none}.rc 2>/dev/null)
    say "$key: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none} job exit ${jrc:-none} (rc $rc)"
    if [ $rc = 11 ] && [ $bhc = 0 ] && tail -4 $R/run.log | grep -q "failed the cluster's health check"; then bhc=1; continue; fi
    if [ $rc != 0 ] && [ "$jrc" = 75 ] && [ $bto = 0 ]; then
      bto=1; n=$(node_of "$CHAIN_JOB_ID"); case $n in bh-*) NODE="$n,$NODE";; esac
      say "the build ran out of time with its progress kept (ninja, ccache): one more build job"; continue
    fi
    break
  done
  [ $rc = 0 ] || exit $rc
  n=$(node_of "$CHAIN_JOB_ID"); case $n in bh-*) NODE="$n,$NODE";; esac  # the device job prefers the node the build ran on
fi
[ "$BUILD_ONLY" != 1 ] || { WHAT=build-only-done; exit 0; }
i=1; reps=1; hc=0
while :; do
  key=run; [ $i = 1 ] || key=run$i
  WHAT="device ($key)"
  case ${n:-} in bh-*) wait_node $key 2 "$n" || true;; esac  # our own job just ended on $n: give that node up to 2 min to turn idle
  wait_node $key || { WHAT="$key: no usable node"; exit 4; }
  chain_job $key $B/fh-submit.sh --mode device --dir $R --trees "$TREES" --node "$NODE" --time "$MIN" --name "$NAME" --purpose "$PURPOSE"
  rc=$?; jrc=$(sed -n 's/^JOB_RC=\([0-9]*\).*/\1/p' $R/job-${CHAIN_JOB_ID:-none}.rc 2>/dev/null)
  n=$(node_of "${CHAIN_JOB_ID:-0}")
  say "$key: job ${CHAIN_JOB_ID:-none} on ${n:-no node} status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none} job script exit ${jrc:-none} (rc $rc)"
  WHAT="device job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-none} ($key, run $reps of at most $REPEAT)"
  if [ $rc = 11 ] && [ $hc = 0 ] && tail -4 $R/run.log | grep -q "failed the cluster's health check"; then
    hc=1; i=$((i + 1)); n=; say "that node failed the cluster's health check: once more on the next candidate"; continue
  fi
  [ $rc != 0 ] && [ "$jrc" = 75 ] && [ $reps -lt "$REPEAT" ] || break
  case $n in bh-*) NODE="$n,$NODE";; esac
  i=$((i + 1)); reps=$((reps + 1)); say "the job script ran out of time with its progress kept (exit 75): running it again ($reps of $REPEAT)"
done
exit $rc
