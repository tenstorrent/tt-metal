#!/usr/bin/env bash
# The wake's extra reads (model-free, read-only, each file written once), same route and retry as fetch.sh:
#   checks.tsv              every check run of head a428516beb69: id, name, status, conclusion, url
#   job-<id>.json           runner and steps of each dit-common test job of run 46652176674
#   log-142665439619.txt    the full log of the [wh_n150] job (2 min, small)
#   pr-head.json            the PR's head and draft state
# Exit 0 once every file is there, else 1.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DIR=/home/smarton/fasth3/tt-metal/tt-project/t1097
R=repos/tenstorrent/tt-metal
SHA=a428516beb6914bfc6aa9f8e17bc8457fcc45194
JOB='{id, name, conclusion, runner_name, runner_group_name, labels, started_at, completed_at, steps: [.steps[] | {number, name, conclusion, started_at, completed_at}]}'

ask() {   # ask <file> <gh args...>: 0 once the file is there
  local f=$1 out rc; shift
  [ -e "$DIR/$f" ] && return 0
  out=$("$TTP" gh-queue run -- "$@" </dev/null 2>"$DIR/$f.err"); rc=$?
  if [ "$rc" -eq 0 ]; then
    printf '%s\n' "$out" > "$DIR/$f.tmp" && mv "$DIR/$f.tmp" "$DIR/$f" && rm -f "$DIR/$f.err"
    echo "t1097-fetch2: $f: $(wc -l < "$DIR/$f") lines"; return 0
  fi
  echo "t1097-fetch2: $f: not yet (rc $rc)"; return 1
}

all() {
  local bad=0
  ask checks.tsv api "$R/commits/$SHA/check-runs?per_page=100" --paginate \
    --jq '.check_runs[] | [.id, .name, .status, (.conclusion // ""), .html_url] | @tsv' || bad=1
  ask job-142665439619.json api "$R/actions/jobs/142665439619" --jq "$JOB" || bad=1
  ask job-142665439704.json api "$R/actions/jobs/142665439704" --jq "$JOB" || bad=1
  ask log-142665439619.txt api "$R/actions/jobs/142665439619/logs" || bad=1
  ask pr-head.json pr view 66680 -R tenstorrent/tt-metal --json headRefName,headRefOid,isDraft || bad=1
  return "$bad"
}

for i in 1 2 3 4 5 6; do
  all && exit 0
  [ "$i" -lt 6 ] && sleep 20
done
exit 1
