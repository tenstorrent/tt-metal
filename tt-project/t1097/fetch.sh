#!/usr/bin/env bash
# Save what the wake reads (model-free, read-only, each file written once):
#   jobs.tsv       the jobs of our run 46652176674: id, name, status, conclusion, started, completed, url
#   main-runs.tsv  main's 5 newest scheduled runs of the same workflow: id, status, conclusion, sha, created, url
#   main-jobs.tsv  the 'DiT common' jobs of the newest completed one of those (its id: main-run.id)
#   annotations-<job id>.tsv       each 'DiT common' test job of our run: level, path, message
#   main-annotations-<job id>.tsv  the same for main's 'DiT common' jobs that did not end success
# The annotations name each failed test with its error line. A job's full log is too large for this
# route (main's 117 min job: "gh timed out after 120s on the workstation", 05:09 PST 12-01).
# A read goes through the workstation queue, which answers a batch about every 30-60 s: the reads
# of a step are all asked once, then each is asked again up to 5 times, 15 s apart. About 3 min in
# all. Run it again for what is still missing. Exit 0 once every file is there, else 1.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
DIR=${T1097_DIR:-/home/smarton/fasth3/tt-metal/tt-project/t1097}   # T1097_DIR: a test folder
RUN=46652176674
R=repos/tenstorrent/tt-metal
ROW='[.id, .name, .status, (.conclusion // ""), (.started_at // ""), (.completed_at // ""), .html_url] | @tsv'
ANN='.[] | [.annotation_level, .path, (.message | gsub("[\\n\\t]"; " ") | .[0:700])] | @tsv'

get() {   # get <tries> <file> <gh args...>: 0 once the file is there (it may be empty: no rows)
  local n=$1 f=$2 out rc=75 i; shift 2
  [ -e "$DIR/$f" ] && return 0
  for i in $(seq "$n"); do
    out=$("$TTP" gh-queue run -- "$@" </dev/null 2>"$DIR/$f.err"); rc=$?
    [ "$rc" -eq 75 ] || break
    [ "$i" -lt "$n" ] && sleep 15
  done
  if [ "$rc" -eq 0 ]; then
    printf '%s' "${out:+$out
}" > "$DIR/$f.tmp" && mv "$DIR/$f.tmp" "$DIR/$f" && rm -f "$DIR/$f.err"
    echo "t1097-fetch: $f: $(wc -l < "$DIR/$f") rows"; return 0
  fi
  [ "$n" -gt 1 ] && echo "t1097-fetch: $f: not yet (rc $rc)"
  return 1
}

ids() {   # ids <jobs file> <awk condition>: the ids of its completed 'DiT common' jobs
  [ -s "$DIR/$1" ] && awk -F'\t' "tolower(\$2) ~ /dit.common/ && \$3 == \"completed\" && ($2) { print \$1 }" "$DIR/$1"
}

step1() {
  local bad=0
  get "$1" jobs.tsv api "$R/actions/runs/$RUN/jobs?per_page=100" --paginate --jq ".jobs[] | $ROW" || bad=1
  get "$1" main-runs.tsv api "$R/actions/workflows/models-t1-unit-tests.yaml/runs?event=schedule&branch=main&per_page=5" \
    --jq '.workflow_runs[] | [.id, .status, (.conclusion // ""), .head_sha, .created_at, .html_url] | @tsv' || bad=1
  return "$bad"
}

step2() {
  local bad=0 id main
  main=$(awk -F'\t' '$2 == "completed" { print $1; exit }' "$DIR/main-runs.tsv")
  if [ -z "$main" ]; then echo "t1097-fetch: no completed scheduled run among main's 5 newest"; return 1; fi
  echo "$main" > "$DIR/main-run.id"
  get "$1" main-jobs.tsv api "$R/actions/runs/$main/jobs?per_page=100" --paginate \
    --jq ".jobs[] | select(.name | test(\"dit.common\"; \"i\")) | $ROW" || bad=1
  for id in $(ids jobs.tsv 1); do
    get "$1" "annotations-$id.tsv" api "$R/check-runs/$id/annotations?per_page=100" --jq "$ANN" || bad=1
  done
  return "$bad"
}

step3() {
  local bad=0 id
  for id in $(ids main-jobs.tsv '$4 != "success"'); do
    get "$1" "main-annotations-$id.tsv" api "$R/check-runs/$id/annotations?per_page=100" --jq "$ANN" || bad=1
  done
  return "$bad"
}

for s in step1 step2 step3; do
  "$s" 1 >/dev/null || "$s" 5 || exit 1
done
exit 0
