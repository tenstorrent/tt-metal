#!/usr/bin/env bash
# Save what the wake reads (model-free, read-only, each file written once):
#   jobs.tsv       the jobs of our run 46652176674: id, name, status, conclusion, started, completed, url
#   main-runs.tsv  main's 5 newest scheduled runs of the same workflow: id, status, conclusion, sha, created, url
#   main-jobs.tsv  the 'DiT common' jobs of the newest completed one of those (its id: main-run.id)
# A read goes through the workstation queue; each is asked up to 5 times, 15 s apart. Run it again
# for what is still missing. Exit 0 once all three files are there, else 1.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DIR=${T1097_DIR:-/home/smarton/fasth3/tt-metal/tt-project/t1097}   # T1097_DIR: a test folder
RUN=46652176674
R=repos/tenstorrent/tt-metal/actions
ROW='[.id, .name, .status, (.conclusion // ""), (.started_at // ""), (.completed_at // ""), .html_url] | @tsv'

get() {   # get <file> <gh args...>
  local f=$1 out rc i; shift
  [ -s "$DIR/$f" ] && return 0
  for i in 1 2 3 4 5; do
    out=$("$TTP" gh-queue run -- "$@" </dev/null 2>"$DIR/$f.err"); rc=$?
    [ "$rc" -eq 75 ] || break
    [ "$i" -lt 5 ] && sleep 15
  done
  if [ "$rc" -eq 0 ] && [ -n "$out" ]; then
    printf '%s\n' "$out" > "$DIR/$f.tmp" && mv "$DIR/$f.tmp" "$DIR/$f" && rm -f "$DIR/$f.err"
    echo "t1097-fetch: $f: $(wc -l < "$DIR/$f") rows"; return 0
  fi
  echo "t1097-fetch: $f: not yet (rc $rc)"; return 1
}

ok=0
get jobs.tsv api "$R/runs/$RUN/jobs?per_page=100" --paginate --jq ".jobs[] | $ROW" || ok=1
get main-runs.tsv api "$R/workflows/models-t1-unit-tests.yaml/runs?event=schedule&branch=main&per_page=5" \
  --jq '.workflow_runs[] | [.id, .status, (.conclusion // ""), .head_sha, .created_at, .html_url] | @tsv' || ok=1
if [ -s "$DIR/main-runs.tsv" ]; then
  main=$(awk -F'\t' '$2 == "completed" { print $1; exit }' "$DIR/main-runs.tsv")
  if [ -n "$main" ]; then
    echo "$main" > "$DIR/main-run.id"
    get main-jobs.tsv api "$R/runs/$main/jobs?per_page=100" --paginate \
      --jq ".jobs[] | select(.name | test(\"dit.common\"; \"i\")) | $ROW" || ok=1
  else
    echo "t1097-fetch: no completed scheduled run among main's 5 newest"; ok=1
  fi
else
  ok=1
fi
exit "$ok"
