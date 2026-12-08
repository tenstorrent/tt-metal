#!/bin/bash
# watch1487.sh <N>: the 3-minute rule of the coordinator's update of 09:54 EST 12-08 for task 1487's own push N,
# without a model run. A push of ours that holds the ltx-rt push lock and stays parked before its checks (blx04's
# load gate, checks.load_guard, with no spill host taking them) for more than 180 s is stopped with `ttp push --stop`
# (our own marker only), the FINDING is noted and push<N>.nospill records it, so the pushes behind it move.
# Started detached by step1487.sh after each push start. The gate itself is never touched.
# Exit 0: the push ended by itself, or it was stopped here (then push<N>.nospill exists). 2: no marker.
N=$1; D=$(cd "$(dirname "$0")" && pwd); TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
LIMIT=${WATCH1487_LIMIT_S:-180}; EVERY=${WATCH1487_EVERY_S:-20}
M=$(cat "$D/push$N.marker" 2>/dev/null); [ -n "$M" ] || { echo "no push$N.marker"; exit 2; }
L=${M%.json}.log; since=0
while :; do
  out=$($TTP push --result "$M" 2>&1)
  case "$out" in *"still running"*) ;; *) echo "push $N ended: $(echo "$out" | tail -1 | cut -c1-200)"; exit 0;; esac
  # these two lines are printed only by a push that has the lock and waits to start its checks
  body=$(grep -v '^[[:space:]]*$' "$L" 2>/dev/null | tail -40)
  parked=0
  case "$(echo "$body" | tail -1)" in *"checks.load_guard"*|*"no spill host could take the checks"*) parked=1;; esac
  now=$(date +%s)
  if [ $parked = 0 ]; then since=0; elif [ $since = 0 ]; then since=$now; fi
  if [ $since != 0 ] && [ $((now - since)) -gt "$LIMIT" ]; then
    lines=$(echo "$body" | grep -E "checks.load_guard|no spill host could take the checks" | tail -2 | cut -c1-300)
    $TTP push --stop "$M" 2>&1 | tail -2
    t=$(TZ=America/Toronto date '+%H:%M EST %m-%d')
    printf '%s\nmarker %s\n%s\n' "$t" "$M" "$lines" > "$D/push$N.nospill.new" && mv "$D/push$N.nospill.new" "$D/push$N.nospill"
    mv "$D/push$N.marker" "$D/push$N.marker.nospill.$now"
    $TTP note "FINDING: fresh push does not spill: push $N of task #1487 held the ltx-rt push lock for over 3 min parked before its checks and was stopped at $t (ttp push --stop, own marker). It starts again when blx04's load is under the gate or yyz2-d26u02 takes checks. Log: $(echo "$lines" | tr '\n' ' ' | cut -c1-560)" 2>&1 | tail -1
    $TTP progress report refusal --key "t1487-push$N" "parked over $LIMIT s at the load gate while holding the push lock" >/dev/null 2>&1
    echo "push $N stopped at $t"; exit 0
  fi
  sleep "$EVERY"
done
