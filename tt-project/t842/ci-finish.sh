#!/usr/bin/env bash
# Runs model-free once ci-probe.sh passes: reads both runs' jobs and writes the `done` hand-off to
# $TTP_RESULT only when every job passed or was skipped and both minimax-h3 test jobs passed.
# Anything else exits 1 with the job table, which wakes the task to triage. Safe to run twice.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
SHA=1b93111a04179abbcfbd504e91281f224373f7f9
GATE=46093259820
T1=46093269520
URL=https://github.com/tenstorrent/tt-metal/actions/runs

jobs_of() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs/$1/jobs?per_page=100" \
    --jq '.jobs[] | [.name, .status, (.conclusion // "")] | @tsv' 2>&1
}

runs_of() {
  "$TTP" gh-queue run -- api "repos/tenstorrent/tt-metal/actions/runs?head_sha=$SHA&per_page=50" \
    --jq '.workflow_runs[] | [.id, .status, (.conclusion // "")] | @tsv' 2>&1
}

# A read is queued first (exit 75) and answered once: keep each answer as it arrives.
gate=; t1=; runs=; gate_rc=75; t1_rc=75; runs_rc=75
for try in 1 2 3 4 5 6 7 8 9; do
  [ "$runs_rc" -eq 0 ] || { runs=$(runs_of); runs_rc=$?; }
  [ "$gate_rc" -eq 0 ] || { gate=$(jobs_of "$GATE"); gate_rc=$?; }
  [ "$t1_rc" -eq 0 ] || { t1=$(jobs_of "$T1"); t1_rc=$?; }
  [ "$runs_rc" -eq 0 ] && [ "$gate_rc" -eq 0 ] && [ "$t1_rc" -eq 0 ] && break
  sleep 50
done
if [ "$runs_rc" -ne 0 ] || [ "$gate_rc" -ne 0 ] || [ "$t1_rc" -ne 0 ]; then
  echo "t842-ci: the reads did not arrive (runs rc $runs_rc: $runs; PR Gate jobs rc $gate_rc: $gate; Tier 1 jobs rc $t1_rc: $t1)"
  exit 1
fi

echo "Runs on $SHA:"; printf '%s\n' "$runs"
echo "PR Gate jobs ($URL/$GATE):"; printf '%s\n' "$gate"
echo "Tier 1 minimax-h3 jobs ($URL/$T1):"; printf '%s\n' "$t1"

# The run's own conclusion covers jobs past the first 100 of a job list.
runs_passed=$(printf '%s\n' "$runs" | awk -F'\t' -v a="$GATE" -v b="$T1" '($1 == a || $1 == b) && $2 == "completed" && $3 == "success"' | wc -l)
not_green=$(printf '%s\n%s\n' "$gate" "$t1" | awk -F'\t' 'NF && !($2 == "completed" && ($3 == "success" || $3 == "skipped"))' | wc -l)
h3_passed=$(printf '%s\n' "$t1" | awk -F'\t' 'tolower($1) ~ /minimax/ && $3 == "success"' | wc -l)
gate_passed=$(printf '%s\n' "$gate" | awk -F'\t' '$3 == "success"' | wc -l)
echo "t842-ci: $runs_passed of 2 runs concluded success; $not_green jobs not passed or skipped; $h3_passed minimax-h3 test jobs passed; $gate_passed PR Gate jobs passed"
if [ "$runs_passed" -ne 2 ] || [ "$not_green" -ne 0 ] || [ "$h3_passed" -lt 2 ] || [ "$gate_passed" -lt 5 ]; then
  echo "t842-ci: to triage. Runs: $(printf '%s\n' "$runs" | awk -F'\t' -v a="$GATE" -v b="$T1" '$1 == a || $1 == b { printf "%s %s/%s; ", $1, $2, $3 }')"
  echo "Jobs not passed or skipped:"
  printf '%s\n%s\n' "$gate" "$t1" | awk -F'\t' 'NF && !($2 == "completed" && ($3 == "success" || $3 == "skipped"))' | tail -25
  exit 1
fi
[ -n "${TTP_RESULT:-}" ] || { echo "t842-ci: all green, but TTP_RESULT is not set"; exit 1; }

h3_names=$(printf '%s\n' "$t1" | awk -F'\t' 'tolower($1) ~ /minimax/ && $3 == "success" { print $1 }' | tr -cd 'A-Za-z0-9 ._/()\n-' | paste -sd';' -)
H3_NAMES="$h3_names" H3_PASSED="$h3_passed" GATE_PASSED="$gate_passed" python3 -I - "$TTP_RESULT" <<'EOF'
import json, os, sys
gate = "https://github.com/tenstorrent/tt-metal/actions/runs/46093259820"
t1 = "https://github.com/tenstorrent/tt-metal/actions/runs/46093269520"
static = "https://github.com/tenstorrent/tt-metal/actions/runs/46036187224"
pr = "https://github.com/tenstorrent/tt-metal/pull/66703"
h3, n, g = os.environ["H3_NAMES"], os.environ["H3_PASSED"], os.environ["GATE_PASSED"]
json.dump({
    "status": "done",
    "outcome": "kept",
    "pr": pr,
    "summary": (
        "CI passed on draft PR 66703's final head 1b93111a0417, with nothing to triage. "
        f"PR Gate, dispatched by hand because it skips on a draft: success, {g} jobs passed and the rest skipped ({gate}). "
        f"'(Tier 1) Models Unit Tests' with model=minimax-h3: success, {n} minimax-h3 test jobs passed ({h3}) ({t1}). "
        f"Static checks had already passed ({static}). "
        "Nothing was fixed: no commit was added, main added nothing under models/tt_dit so no merge was needed, and "
        "the description is unchanged. Two faults of `ttp ci` on the workstation gh route (it said done while "
        "these runs were in progress; `--run` cannot read a run) are reported upstream, note ad4821cdf5e2e6c2. Left: nothing; the PR stays a draft, and only the user or its maintainers "
        "approve and merge it."),
    "self_check": (
        "Spec steps: 1 no conflict with main, publish skipped (the head was already published). 2 both runs "
        "dispatched once each through the gh route. 3 waited with a model-free probe; this hand-off was written by "
        "tt-project/t842/ci-finish.sh only after it read both runs' job lists and found every job passed or skipped "
        "and both minimax-h3 test jobs passed. 4 description unchanged (no change in the PR). No commit of mine, so "
        "no tests, ttp checks or ponytail lane to run. Not verified: nothing beyond these two runs and static checks."),
    "artifacts": [pr, gate, t1, static, "/home/smarton/fasth3/tt-metal/tt-project/t842/NOTES.md"],
    "metrics": {"pr_head": "1b93111a0417", "ci_runs_dispatched": 2, "ci_pr_gate": "success",
                "ci_tier1_minimax_h3": "success", "minimax_h3_test_jobs_passed": int(n)},
}, open(sys.argv[1], "w"), indent=1)
EOF
echo "t842-ci: all green; hand-off written"
