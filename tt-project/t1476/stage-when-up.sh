#!/bin/bash
# stage-when-up.sh <alias>: waits for the ssh route to the spill host (the yyz2 forwards on blx04, which the user's
# Mac bridge opens), then puts the checks runtime there with harness/bin/fasth3-checks-stage; a failed or refused
# stage is tried again (task 1476). The copy goes at 2 MB/s: the route is shared.
#   ttp detach stage1476b --idle-ok "waits on the ssh route, then copies to the spill host" -- tt-project/t1476/stage-when-up.sh yyz2-d26u02
A=${1:?usage: stage-when-up.sh <alias> [once]}
H=$(cd "$(dirname "$(readlink -f "$0")")/../harness" && pwd)
export FASTH3_CHECKS_STAGE_BW=${FASTH3_CHECKS_STAGE_BW:-2m}
stamp() { TZ=America/Los_Angeles date '+%H:%M:%S %Z'; }
up() {  # the coordinator's probe of 20:34 PST 12-07 first (no ssh try while no forward listens), then one ssh
    ss -ltn 2> /dev/null | grep -Eq '127\.0\.0\.1:225[2-4] ' \
        && timeout 25 "$H/bin/ssh" -o BatchMode=yes -o ConnectTimeout=10 "$A" true < /dev/null 2> /dev/null
}
if [ "${2:-}" = once ]; then
    # The daemon's on_pass_cmd (600 s, no run of its own) once the wait's probe sees the route: one stage try,
    # cut at 540 s (the copy resumes on the next try), its last lines on stdout and one note; the wake judges it.
    up || { echo "stage-when-up: no route to $A ($(stamp))"; exit 1; }
    L=$(mktemp "${TMPDIR:-/tmp}/stage1476.XXXXXX") || exit 1
    echo "route to $A is up ($(stamp)), one try"
    timeout 540 "$H/bin/fasth3-checks-stage" "$A" > "$L" 2>&1
    rc=$?
    tail -c 2500 "$L"
    echo "stage-when-up: the try ended with rc $rc ($(stamp))"
    ttp note "t1476 stage of $A (model-free, after the route came back): rc $rc at $(stamp); $(grep -E 'STAGE_|fasth3-checks-stage:|/mnt/raid' "$L" | tail -n 3 | cut -c1-200 | tr '\n' ' ')"
    rm -f "$L"
    exit "$rc"
fi
rc=1
for attempt in 1 2 3 4 5 6; do
    n=0
    until up; do
        n=$((n + 1))
        [ "$n" -le 240 ] || { echo "stage-when-up: no route to $A after 8 h ($(stamp))"; exit 1; }
        sleep 120
    done
    echo "route to $A is up ($(stamp)), attempt $attempt"
    "$H/bin/fasth3-checks-stage" "$A"
    rc=$?
    [ "$rc" = 0 ] && exit 0
    echo "stage-when-up: attempt $attempt ended with rc $rc ($(stamp))"
    sleep 300
done
exit "$rc"
