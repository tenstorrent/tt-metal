#!/bin/bash
# fh-run.sh <run dir> (exabox login node, started detached by tt-project/exabox/submit.sh): one run =
# a build job when a tree is not built for its synced state (or the run is build-only), then the device job,
# on the same node when it still takes jobs. Each job goes through fh-submit.sh and chain_job, so a relaunch of
# this driver adopts the job already submitted instead of submitting a second one.
# Every job is queued with sbatch as soon as its step is reached: Slurm decides when it starts, and this driver
# only waits for it to end. There is no idle-time condition (user msg #1027).
# Reads <run dir>/run.env (TREES NODE MIN BUILD_MIN NAME PURPOSE BUILD_ONLY PREWARM WAIT_NODE REPEAT SHARE_BUILD); writes
# run.log and, at its end, run.rc ("RUN_RC=<rc> <UTC> <what>"). rc: 0 ok, 1 job failed, 11 submit refused,
# 143 stopped, else chainlib's.
# While a job of this run is pending, a watcher cancels it when its node stops taking jobs (drained by the
# cluster's health check when our job started, or drained, down or reserved while it waited): Slurm would
# keep it pending for ever. Such a node, and one our own check finds unfit (under 32 chips, a chip reading
# 0xffffffff, too little memory), is left; at most 2 more nodes are tried per run.
#   WAIT_NODE=M  when nothing can be queued at all (no candidate takes jobs, or --node names a third node while
#                our jobs use two others), try again every 2 min for up to M minutes. 0: end refused.
#   REPEAT=N     run the device job up to N times while the job script exits 75 ("out of time, progress kept").
set -o pipefail
B=$(dirname "$(readlink -f "$0")"); . $B/fh-lib.sh; . $B/chainlib.sh
R=$(readlink -f "${1:?fh-run.sh <run dir>}"); . $R/run.env || exit 5
: "${WAIT_NODE:=0}" "${REPEAT:=1}" "${SHARE_BUILD:=0}"
exec 9>$R/.driver.lock; flock -n 9 || { echo "[fh-run] another driver holds $R"; exit 0; }
echo $$ > $R/driver.pid; rm -f $R/run.rc
CHAIN_STATE=$R/chain.state CHAIN_BACKEND=slurm CHAIN_SSH= CHAIN_LOG=$R/run.log CHAIN_POLL=15 CHAIN_SUBMIT_TRIES=1
WHAT=start
trap 'exit 143' TERM INT
trap 'rc=$?; kill ${WPID:-} 2>/dev/null; echo "RUN_RC=$rc $(date -u +%FT%TZ) $WHAT" > $R/run.rc' EXIT
T0=$(date +%s); BADN=0
lost_race() {  # nothing could be queued now: try again while WAIT_NODE lasts
  [ "$WAIT_NODE" -gt 0 ] && [ $(( $(date +%s) - T0 )) -lt $((WAIT_NODE * 60)) ] && grep -qE "refused: our jobs already use|no usable node now|submit lock busy" <<<"$CHAIN_OUT_TEXT" || return 1
  say "nothing could be queued now: trying again in 2 min (for up to $WAIT_NODE min from the run's start)"; sleep 120
}
bad_node() {  # <job script exit>: the node stopped taking jobs while ours was pending, or failed our own check: next candidate
  local id=${CHAIN_JOB_ID:-none} n why
  [ $BADN -lt 2 ] || return 1
  [ -f "$R/cancel-$id.why" ] || [ "$1" = 30 ] || [ "$1" = 32 ] || return 1
  n=$(node_of "$id"); why=$(cut -d' ' -f2- "$R/cancel-$id.why" 2>/dev/null || grep -h " job=$id " $F/nodes/$n.bad 2>/dev/null | tail -n 1 | cut -d' ' -f3-)
  BADN=$((BADN + 1)); say "node $n is skipped as unfit (${why:-health check, state, chips or memory}): next candidate ($BADN of at most 2 more)"
}
watch_pending() {  # background: cancel our own pending job when its node no longer takes jobs
  local id s node info nr ns why
  while sleep 30; do
    kill -0 $DRV 2>/dev/null || exit 0
    id=$(awk -F'\t' '$2 == "job" { id = $3 } $2 == "end" { id = "" } END { print id }' $CHAIN_STATE 2>/dev/null); [ -n "$id" ] || continue
    s=$(fh_slurm squeue -h -j $id -o '%T|%n'); [ "${s%%|*}" = PENDING ] || continue
    node=${s#*|}; [ -n "$node" ] || continue
    info=$(fh_slurm scontrol show node -o $node); nr=$(grep -oP 'Reason=\K\S+' <<<"$info"); ns=$(grep -oP 'State=\K\S+' <<<"$info")
    case $nr in *":$id:"*) why="node_failed_cluster_health_check:$nr"; echo "$(date -u +%FT%TZ) $node $nr" >> $F/bad-nodes.log;;
      *) case $ns in *DRAIN*|*DOWN*|*RESERVED*|*MAINT*|*FAIL*) why="node_state_$ns";; *) continue;; esac;; esac
    echo "$node $why" > $R/cancel-$id.why; scancel $id; fh_alloc "cancel job=$id node=$node reason=$why"
    say "job $id cancelled while pending on $node: $why"
  done
}
say() { echo "[fh-run $(date -u +%T)] $*" | tee -a $R/run.log; }
node_of() { sacct -n -X -P -j "$1" -o NodeList 2>/dev/null | head -1; }
DRV=$$; ( exec 9>&-; watch_pending ) & WPID=$!
IFS=, read -ra T <<<"$TREES"
tree_key() { sed -n 's/^build_key=//p' $F/trees/.$1.$2 2>/dev/null; }
same_key_build() {  # <tree>: a queued or running build job of ours whose tree has the same build key (its job id)
  local k id name trees x; k=$(tree_key $1 want); [ -n "$k" ] || return 0
  fh_slurm squeue -h -u $USER -o '%i %j %k' | while read -r id name trees; do
    case $name in *-build) ;; *) continue;; esac
    for x in $(tr , ' ' <<<"${trees#trees=}"); do [ "$(tree_key $x want)" != "$k" ] || { echo $id; break; }; done
  done | head -1
}
needs_build() {  # sets need. SHARE_BUILD=1 (submit.sh --share-build): a tree takes the build of a built tree with its build key
  local t; need=0
  for t in "${T[@]}"; do
    cmp -s <(grep build_key $F/trees/.$t.want 2>/dev/null) <(grep build_key $F/trees/.$t.built 2>/dev/null) && continue
    if [ "$SHARE_BUILD" = 1 ] && $B/fh-share-build.sh $t >> $R/run.log 2>&1; then say "tree $t took the build of a tree with the same build key: no build job"; continue; fi
    need=1; say "tree $t needs a build"
  done
}
needs_build
if [ "$SHARE_BUILD" = 1 ] && [ "$need" = 1 ] && ! grep -q "^build	" $CHAIN_STATE 2>/dev/null; then
  # never two builds of one build key: while another run's build job for it is queued or running, wait and take its build
  w=0
  while [ $w -lt 120 ]; do
    other=; for t in "${T[@]}"; do other=$(same_key_build $t); [ -z "$other" ] || break; done
    [ -n "$other" ] || break
    [ $w != 0 ] || say "build job $other of ours builds the same build key: waiting for it instead of a second build"
    w=$((w + 1)); sleep 30
  done
  [ $w = 0 ] || needs_build
fi
if [ "$need" = 1 ] || [ "$BUILD_ONLY" = 1 ] || grep -q "^build	" $CHAIN_STATE 2>/dev/null; then
  WHAT=build
  bi=1; bto=0
  while :; do  # again on another node when one is unfit, when nothing could be queued, and once more when the build ran out of time
    key=build; [ $bi = 1 ] || key=build$bi; bi=$((bi + 1))
    chain_job $key $B/fh-submit.sh --mode build --dir $R --trees "$TREES" --node "$NODE" --time "$BUILD_MIN" --name "$NAME-build" \
      $([ "$PREWARM" = 1 ] && echo --prewarm) --purpose "build for: $PURPOSE"
    rc=$?; jrc=$(sed -n 's/^JOB_RC=\([0-9]*\).*/\1/p' $R/job-${CHAIN_JOB_ID:-none}.rc 2>/dev/null)
    say "$key: job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none} job exit ${jrc:-none} (rc $rc)"
    if [ $rc != 0 ] && bad_node "$jrc"; then continue; fi
    if [ $rc = 11 ] && lost_race; then continue; fi
    if [ $rc != 0 ] && [ "$jrc" = 75 ] && [ $bto = 0 ]; then
      bto=1; n=$(node_of "$CHAIN_JOB_ID"); case $n in bh-*) NODE="$n,$NODE";; esac
      say "the build ran out of time with its progress kept (ninja, ccache): one more build job"; continue
    fi
    break
  done
  [ $rc = 0 ] || exit $rc
  # a build job cancelled before it started ends CANCELLED 0:0, which chain_job counts as clean: go on only when the
  # trees really are built (t871's run t871-all-1128T010637 sent a device job to an unbuilt tree this way)
  needs_build
  [ "$need" = 0 ] || { say "$key: job ${CHAIN_JOB_ID:-none} ended ${CHAIN_JOB_STATUS:-none} and left a tree unbuilt: no device job"; WHAT="build job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-none} built nothing"; exit 1; }
  n=$(node_of "$CHAIN_JOB_ID"); case $n in bh-*) NODE="$n,$NODE";; esac  # the device job prefers the node the build ran on
fi
[ "$BUILD_ONLY" != 1 ] || { WHAT=build-only-done; exit 0; }
i=1; reps=1
while :; do
  key=run; [ $i = 1 ] || key=run$i
  WHAT="device ($key)"
  chain_job $key $B/fh-submit.sh --mode device --dir $R --trees "$TREES" --node "$NODE" --time "$MIN" --name "$NAME" --purpose "$PURPOSE"
  rc=$?; jrc=$(sed -n 's/^JOB_RC=\([0-9]*\).*/\1/p' $R/job-${CHAIN_JOB_ID:-none}.rc 2>/dev/null)
  n=$(node_of "${CHAIN_JOB_ID:-0}")
  say "$key: job ${CHAIN_JOB_ID:-none} on ${n:-no node} status ${CHAIN_JOB_STATUS:-none} exit ${CHAIN_JOB_EXIT:-none} job script exit ${jrc:-none} (rc $rc)"
  WHAT="device job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-none} ($key, run $reps of at most $REPEAT)"
  if [ $rc != 0 ] && bad_node "$jrc"; then bn=$n; n=; NODE=$(tr , '\n' <<<"$NODE" | grep -vx "${bn:-none}" | paste -sd,); i=$((i + 1)); continue; fi
  if [ $rc = 11 ] && lost_race; then i=$((i + 1)); continue; fi
  [ $rc != 0 ] && [ "$jrc" = 75 ] && [ $reps -lt "$REPEAT" ] || break
  case $n in bh-*) NODE="$n,$NODE"; export FH_STICK=$n;; esac  # the repeat stays on this run's node (fh-submit.sh)
  i=$((i + 1)); reps=$((reps + 1)); say "the job script ran out of time with its progress kept (exit 75): running it again ($reps of $REPEAT)"
done
exit $rc
