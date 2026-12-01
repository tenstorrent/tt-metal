#!/usr/bin/env bash
# Wait probe for the one dispatched '(Tier 1) Models Unit Tests' run (model=dit-common) on draft PR
# 66680's head a428516beb69 (model-free; read-only). Exit 0 once that run has completed, or once the
# deadline passed (so a stuck run or a dead gh route still wakes the task); 1 in every other state.
# A read goes through the workstation queue: asked, then asked again in this same call (up to 4
# times, 13 s apart) for the answer, so the probe does not depend on how often it is run (a read's
# answer is dropped after 10 min). Once the run completed it also saves the job rows (fetch.sh).
#   ci-probe.sh
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DIR=/home/smarton/fasth3/tt-metal/tt-project/t1097
RUN=46652176674
DEADLINE=1796151600   # 11:00 PST 12-01: 6 h after the dispatch (the job limit is 115 min, plus runner queue)

ask() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs/$RUN" \
    --jq '[.id, .status, (.conclusion // ""), .head_sha, .updated_at] | @tsv' </dev/null 2>&1
}

late() {
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "t1097-ci: deadline 11:00 PST 12-01 passed with run $RUN not seen completed ($1): waking the task"
    exit 0
  fi
}

out=""; rc=75
for i in 1 2 3 4; do
  out=$(ask); rc=$?
  [ "$rc" -eq 75 ] || break
  [ "$i" -lt 4 ] && sleep 13
done
if [ "$rc" -eq 75 ]; then
  late "the read is still queued for the workstation"
  echo "t1097-ci: the read of run $RUN is queued for the workstation"
  exit 1
fi
if [ "$rc" -ne 0 ]; then
  late "the read failed, rc $rc"
  echo "t1097-ci: the read of run $RUN failed (rc $rc): $(printf '%s' "$out" | head -c 300)"
  exit 1
fi
row=$(printf '%s\n' "$out" | awk -F'\t' -v r="$RUN" '$1 == r { print; exit }')
st=$(printf '%s' "$row" | cut -f2); con=$(printf '%s' "$row" | cut -f3)
echo "t1097-ci: Tier 1 dit-common run $RUN: ${st:-not read}/${con}"
if [ "$st" = completed ]; then
  printf '%s\n' "$row" > "$DIR/run.tsv.tmp" && mv "$DIR/run.tsv.tmp" "$DIR/run.tsv"
  bash "$DIR/fetch.sh" >/dev/null 2>&1   # job rows for the wake; its failure does not hold the wake
  exit 0
fi
late "$st"
exit 1
