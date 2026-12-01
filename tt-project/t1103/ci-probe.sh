#!/usr/bin/env bash
# Wait probe for attempt 2 of the '(Tier 1) Models Unit Tests' run 46652176674 (model=dit-common) on
# draft PR 66680's head a428516beb69: the one re-run of its failed jobs, requested 08:19 PST 12-01
# (model-free; read-only, writes nothing). Exit 0 once the run's attempt 2 has completed, or once the
# deadline passed (so a stuck run or a dead gh route still wakes the task); 1 in every other state.
# Before 09:25 PST it asks nothing and exits 1, to keep the workstation queue free.
# A read goes through the workstation queue: asked, then asked again in this same call (up to 4
# times, 13 s apart) for the answer (a read's answer is dropped after 10 min). The wake then runs
# fetch.sh for the job rows, annotations and the log tail (2-3 min, too long for a probe).
#   ci-probe.sh
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
RUN=46652176674
DEADLINE=1796153400   # 11:30 PST 12-01: both jobs started 08:19 PST and a test step is cut at 115 min
EARLIEST=1796145900   # 09:25 PST 12-01: no read before it; the [wh_n150] tests started 08:25 PST and take 66 min on main

ask() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs/$RUN" \
    --jq '[.id, .status, (.conclusion // ""), .head_sha, .run_attempt, .updated_at] | @tsv' </dev/null 2>&1
}

late() {
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "t1103-ci: deadline 11:30 PST 12-01 passed with attempt 2 of run $RUN not seen completed ($1): waking the task"
    exit 0
  fi
}

if [ "$(date +%s)" -lt "$EARLIEST" ]; then
  echo "t1103-ci: before 09:25 PST 12-01: attempt 2 of run $RUN is not asked yet (its tests take 66 min on main)"
  exit 1
fi
out=""; rc=75
for i in 1 2 3 4; do
  out=$(ask); rc=$?
  [ "$rc" -eq 75 ] || break
  [ "$i" -lt 4 ] && sleep 13
done
if [ "$rc" -eq 75 ]; then
  late "the read is still queued for the workstation"
  echo "t1103-ci: the read of run $RUN is queued for the workstation"
  exit 1
fi
if [ "$rc" -ne 0 ]; then
  late "the read failed, rc $rc"
  echo "t1103-ci: the read of run $RUN failed (rc $rc): $(printf '%s' "$out" | head -c 300)"
  exit 1
fi
row=$(printf '%s\n' "$out" | awk -F'\t' -v r="$RUN" '$1 == r { print; exit }')
st=$(printf '%s' "$row" | cut -f2); con=$(printf '%s' "$row" | cut -f3); att=$(printf '%s' "$row" | cut -f5)
echo "t1103-ci: Tier 1 dit-common run $RUN attempt ${att:-?}: ${st:-not read}/${con}"
if [ "$st" = completed ] && [ "${att:-0}" -ge 2 ]; then
  exit 0
fi
late "${st:-not read}, attempt ${att:-?}"
exit 1
