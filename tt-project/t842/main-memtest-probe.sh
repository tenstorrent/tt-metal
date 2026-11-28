#!/usr/bin/env bash
# Start gate for the Tier 1 rerun on draft PR 66703: does "Minimax H3 Memory Test [wh_llmbox]" pass on
# main again? Model-free; at most one GitHub read per call. It looks at main's latest completed scheduled
# '(Tier 1) Models Unit Tests' run (04:00 and 20:00 UTC). Exit 0 once the job concluded success there,
# 1 while it has not, 75 while a read is queued for the workstation, 2 when the gh route refuses the read.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=tenstorrent/tt-metal
STATE=${T842_MEMTEST_STATE:-/home/smarton/fasth3/tt-metal/tt-project/t842/main-memtest.state}
RECHECK_S=10800   # a judged run is final; look for a newer one every 3 h

ask() {   # ask <gh api args...>: prints the answer; 75 queued, 2 refused, 1 failed
  local out rc
  out=$("$TTP" gh-queue run -- api "$@" 2>&1); rc=$?
  if [ "$rc" -eq 75 ]; then echo "t842-memtest: the read is queued for the workstation" >&2; return 75; fi
  if [ "$rc" -ne 0 ]; then
    echo "t842-memtest: the read failed (rc $rc): $out" >&2
    case "$out" in *refused*) return 2 ;; esac
    return 1
  fi
  printf '%s\n' "$out"
}

# State: "<run id> <epoch of the read> <verdict or ->"
run=; at=0; verdict=-
[ -s "$STATE" ] && read -r run at verdict < "$STATE"
case "$run$at" in *[!0-9]*) run=; at=0; verdict=- ;; esac
now=$(date +%s)

if [ -z "$run" ] || [ $((now - at)) -ge "$RECHECK_S" ]; then
  latest=$(ask "repos/$R/actions/workflows/models-t1-unit-tests.yaml/runs?branch=main&event=schedule&status=completed&per_page=1" \
    --jq '.workflow_runs[0].id') || exit $?
  case "$latest" in ''|*[!0-9]*) echo "t842-memtest: no run id in the answer: $latest"; exit 1 ;; esac
  [ "$latest" = "$run" ] || verdict=-
  run=$latest
  printf '%s %s %s\n' "$run" "$now" "$verdict" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
fi

if [ "$verdict" = - ]; then
  job=$(ask --paginate "repos/$R/actions/runs/$run/jobs?per_page=100" \
    --jq '.jobs[] | select(.name | test("Minimax H3 Memory Test")) | (.conclusion // .status)') || exit $?
  verdict=$(printf '%s\n' "$job" | tr -cd 'a-z_\n' | head -1)
  [ -n "$verdict" ] || verdict=absent
  printf '%s %s %s\n' "$run" "$now" "$verdict" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
fi

echo "t842-memtest: Minimax H3 Memory Test on main's scheduled run $run: $verdict"
[ "$verdict" = success ]
