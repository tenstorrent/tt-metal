#!/bin/bash
# t834 on_pass_cmd. Dispatches the 3 CI runs for draft PR 66680 once each through the GitHub route:
# PR Gate, and (Tier 1) Models Unit Tests with model=minimax-h3 and model=dit-common.
# Safe to run twice: an accepted dispatch is recorded in dispatch.state and never sent again, and
# the route keeps a write's answer for 24 h, so a repeated call does not post twice.
# Exit 0: all three accepted (the next stage waits on `ttp ci`). Non-zero wakes the task.
# Never a perf workflow, never Tier 1 without `model`, never more than these 3 runs.
set -u
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
STATE=$ROOT/tt-project/t834/dispatch.state
B=ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre
R=tenstorrent/tt-metal
T1="(Tier 1) Models Unit Tests"
names="pr-gate t1-minimax-h3 t1-dit-common"

call() {
  case "$1" in
    pr-gate)       "$TTP" gh-queue run -- workflow run "PR Gate" --ref "$B" --repo "$R";;
    t1-minimax-h3) "$TTP" gh-queue run -- workflow run "$T1" --ref "$B" --repo "$R" -f model=minimax-h3;;
    t1-dit-common) "$TTP" gh-queue run -- workflow run "$T1" --ref "$B" --repo "$R" -f model=dit-common;;
  esac
}

touch "$STATE"
deadline=$(( $(date +%s) + 500 ))
retried=" "
while :; do
  pending=0
  for n in $names; do
    grep -q "^$n ok " "$STATE" && continue
    out=$(call "$n" 2>&1); rc=$?
    if [ $rc -eq 0 ]; then
      echo "$n ok $(date +%s) $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M %Z')" >> "$STATE"
      echo "t834 dispatch: $n accepted: $(printf '%s' "$out" | tail -1)"
    elif [ $rc -eq 75 ]; then
      pending=$((pending + 1))
    elif printf '%s' "$out" | grep -q "its bridge runs an older release" && [ "${retried#* $n }" = "$retried" ]; then
      # an old bridge's refusal, made before gh ran, is answered once and dropped: ask again, once per run
      retried="$retried$n "
      pending=$((pending + 1))
    else
      echo "t834 dispatch: $n FAILED (rc $rc): $out"
      echo "t834 dispatch: accepted so far: $(cut -d' ' -f1 "$STATE" | tr '\n' ' ')"
      exit 3
    fi
  done
  [ $pending -eq 0 ] && break
  if [ "$(date +%s)" -ge $deadline ]; then
    echo "t834 dispatch: FAILED: $pending dispatch(es) still queued for the workstation after 500 s; accepted so far: $(cut -d' ' -f1 "$STATE" | tr '\n' ' ')"
    exit 4
  fi
  sleep 50
done
echo "t834 dispatch: all three CI runs accepted ($(cut -d' ' -f1 "$STATE" | tr '\n' ' '))"
exit 0
