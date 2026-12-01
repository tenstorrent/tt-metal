#!/usr/bin/env bash
# Save what the wake reads about attempt 2 of run 46652176674 (model-free, read-only on GitHub, each
# file written once, one read at a time through the workstation queue):
#   run.tsv                        the run: id, status, conclusion, head sha, attempt, updated
#   jobs.tsv                       attempt 2's jobs: id, attempt, status, conclusion, name, started, completed
#   job-<id>.json                  runner and steps of the two dit-common test jobs
#   annotations-<id>.tsv           their annotations: level, path, message (each failed test's error line)
#   log-tail-142793593658.txt      the last 100 KB of the [wh_n150] log, with the response headers (the
#                                  pytest summary line). ONE ranged read of 100 KB, never a larger one,
#                                  never the [bh_quietbox_2] log: #1097's larger reads held the queue 8.5 min.
#   pr-head.json                   the PR's head, draft state and review requests now
# The small reads are all asked once, then each is asked again up to 6 times, 13 s apart; the log tail
# is asked alone, after them. About 3 min. Run it again for what is still missing. Exit 0 once every
# file is there, else 1.
#   fetch.sh
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DIR=${T1103_DIR:-/home/smarton/fasth3/tt-metal/tt-project/t1103}   # T1103_DIR: a test folder
RUN=46652176674
WH=142793593658   # attempt 2's [wh_n150] job
BH=142793593309   # attempt 2's [bh_quietbox_2] job
R=repos/tenstorrent/tt-metal
JOB='{id, name, run_attempt, status, conclusion, runner_name, started_at, completed_at, html_url, steps: [.steps[] | {number, name, conclusion, started_at, completed_at}]}'
ANN='.[] | [.annotation_level, .path, (.message | gsub("[\\n\\t]"; " ") | .[0:700])] | @tsv'

TRIES=6
ask() {   # ask <file> <gh args...>: 0 once the file is there (it may be empty: no rows)
  local f=$1 out rc=75 i; shift
  [ -e "$DIR/$f" ] && return 0
  for i in $(seq "$TRIES"); do
    out=$("$TTP" gh-queue run -- "$@" </dev/null 2>"$DIR/$f.err"); rc=$?
    [ "$rc" -eq 75 ] || break
    [ "$i" -lt "$TRIES" ] && sleep 13
  done
  if [ "$rc" -eq 0 ]; then
    printf '%s\n' "$out" > "$DIR/$f.tmp" && mv "$DIR/$f.tmp" "$DIR/$f" && rm -f "$DIR/$f.err"
    echo "t1103-fetch: $f: $(wc -c < "$DIR/$f") bytes"; return 0
  fi
  echo "t1103-fetch: $f: not read (rc $rc): $(head -c 300 "$DIR/$f.err" 2>/dev/null)"; return 1
}

small() {   # the small reads; the queue answers a batch about every 30-60 s
  local bad=0
  ask run.tsv api "$R/actions/runs/$RUN" \
    --jq '[.id, .status, (.conclusion // ""), .head_sha, .run_attempt, .updated_at] | @tsv' || bad=1
  ask jobs.tsv api "$R/actions/runs/$RUN/jobs?per_page=100" \
    --jq '.jobs[] | [.id, .run_attempt, .status, (.conclusion // ""), .name, (.started_at // ""), (.completed_at // "")] | @tsv' || bad=1
  ask "job-$WH.json" api "$R/actions/jobs/$WH" --jq "$JOB" || bad=1
  ask "job-$BH.json" api "$R/actions/jobs/$BH" --jq "$JOB" || bad=1
  ask "annotations-$WH.tsv" api "$R/check-runs/$WH/annotations?per_page=100" --jq "$ANN" || bad=1
  ask "annotations-$BH.tsv" api "$R/check-runs/$BH/annotations?per_page=100" --jq "$ANN" || bad=1
  ask pr-head.json pr view 66680 -R tenstorrent/tt-metal --json headRefName,headRefOid,isDraft,reviewRequests,state || bad=1
  return "$bad"
}
TRIES=1 small > /dev/null   # ask them all once, so one batch answers them
sleep 13
bad=0
small || bad=1
# The log tail last, and only once the [wh_n150] job is known to have ended.
if [ -e "$DIR/job-$WH.json" ] && grep -q '"status":"completed"' "$DIR/job-$WH.json"; then
  ask "log-tail-$WH.txt" api -i -H 'Range: bytes=-100000' "$R/actions/jobs/$WH/logs" || bad=1
else
  echo "t1103-fetch: log tail not asked: the [wh_n150] job is not read as completed"; bad=1
fi
if [ -e "$DIR/log-tail-$WH.txt" ]; then
  echo "t1103-fetch: pytest summary and the new tests' lines in the log tail:"
  grep -a -E '=+ .*(passed|failed|error).* in [0-9.]+s|test_minimax_h3_shape_cache' "$DIR/log-tail-$WH.txt" | tail -12
fi
exit "$bad"
