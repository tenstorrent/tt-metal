#!/bin/bash
# fh-run.sh <run dir> (exabox login node, started detached by tt-project/exabox/submit.sh): one run =
# a build job when a tree is not built for its synced state (or the run is build-only), then the device job,
# on the same node when it is still free. Each job goes through fh-submit.sh and chain_job, so a relaunch of
# this driver adopts the job already submitted instead of submitting a second one.
# Reads <run dir>/run.env (TREES NODE MIN BUILD_MIN NAME PURPOSE BUILD_ONLY PREWARM); writes run.log and,
# at its end, run.rc ("RUN_RC=<rc> <UTC> <what>"). rc: 0 ok, 1 job failed, 11 submit refused, else chainlib's.
set -o pipefail
B=$(dirname "$(readlink -f "$0")"); . $B/fh-lib.sh; . $B/chainlib.sh
R=$(readlink -f "${1:?fh-run.sh <run dir>}"); . $R/run.env || exit 5
exec 9>$R/.driver.lock; flock -n 9 || { echo "[fh-run] another driver holds $R"; exit 0; }
echo $$ > $R/driver.pid; rm -f $R/run.rc
CHAIN_STATE=$R/chain.state CHAIN_BACKEND=slurm CHAIN_SSH= CHAIN_LOG=$R/run.log CHAIN_POLL=15 CHAIN_SUBMIT_TRIES=1
WHAT=start
trap 'rc=$?; echo "RUN_RC=$rc $(date -u +%FT%TZ) $WHAT" > $R/run.rc' EXIT
say() { echo "[fh-run $(date -u +%T)] $*" | tee -a $R/run.log; }
node_of() { sacct -n -X -P -j "$1" -o NodeList 2>/dev/null | head -1; }
IFS=, read -ra T <<<"$TREES"; need=0
for t in "${T[@]}"; do
  cmp -s <(grep build_key $F/trees/.$t.want 2>/dev/null) <(grep build_key $F/trees/.$t.built 2>/dev/null) || { need=1; say "tree $t needs a build"; }
done
if [ "$need" = 1 ] || [ "$BUILD_ONLY" = 1 ] || grep -q "^build	" $CHAIN_STATE 2>/dev/null; then
  WHAT=build
  chain_job build $B/fh-submit.sh --mode build --dir $R --trees "$TREES" --node "$NODE" --time "$BUILD_MIN" --name "$NAME-build" \
    $([ "$PREWARM" = 1 ] && echo --prewarm) --purpose "build for: $PURPOSE"
  rc=$?; say "build: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none} (rc $rc)"
  [ $rc = 0 ] || exit $rc
  n=$(node_of "$CHAIN_JOB_ID"); case $n in bh-*) [ "$NODE" != auto ] || NODE="$n,auto";; esac
fi
[ "$BUILD_ONLY" != 1 ] || { WHAT=build-only-done; exit 0; }
WHAT=device
chain_job run $B/fh-submit.sh --mode device --dir $R --trees "$TREES" --node "$NODE" --time "$MIN" --name "$NAME" --purpose "$PURPOSE"
rc=$?; say "device: job ${CHAIN_JOB_ID:-none} on $(node_of "${CHAIN_JOB_ID:-0}") status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none} (rc $rc)"
WHAT="device job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-none}"
exit $rc
