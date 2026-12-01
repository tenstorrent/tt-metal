#!/usr/bin/env bash
# Wait probe: read jobs and failed check-runs of Tier 1 run 46607724301 (head a428516beb69) into files beside this script.
# Exit 0 once both answers are saved, 1 while one is still queued (an answer is handed out once, so it is saved here).
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
D=$(cd "$(dirname "$0")" && pwd)
SHA=a428516beb6914bfc6aa9f8e17bc8457fcc45194
get() { # name, api path, jq
  [ -s "$D/$1.tsv" ] && return 0
  out=$("$TTP" gh-queue run -- api "$2" --jq "$3" </dev/null 2>&1); rc=$?
  if [ "$rc" -eq 0 ] && ! printf '%s' "$out" | grep -q 'is queued for'; then printf '%s\n' "$out" > "$D/$1.tsv"; [ -s "$D/$1.tsv" ] || echo none > "$D/$1.tsv"; return 0; fi
  return 1
}
a=0
get jobs "repos/tenstorrent/tt-metal/actions/runs/46607724301/jobs?per_page=100" '.jobs[] | [.name, .status, (.conclusion//"")] | @tsv' || a=1
get failed-checks "repos/tenstorrent/tt-metal/commits/$SHA/check-runs?per_page=100" '.check_runs[] | select(.conclusion=="failure" or .conclusion=="cancelled" or .conclusion=="timed_out") | [.name,.conclusion] | @tsv' || a=1
echo "t1005-jobs: $(ls "$D"/jobs.tsv "$D"/failed-checks.tsv 2>/dev/null | wc -l)/2 answers saved"; exit $a
