#!/bin/bash
# Exit 0 when blx01's broker is idle of recovery work and the latest hold has ended,
# or when the deadline passed (so the task wakes to reconsider). 1 = not yet.
deadline=$(( $(date -d '2026-10-07 09:30 UTC' +%s) ))
[ "$(date +%s)" -ge "$deadline" ] && exit 0
s=$(ssh -o ConnectTimeout=15 -o BatchMode=yes blx01 'tt-device-mcp status 2>&1') || exit 1
run=$(printf '%s\n' "$s" | awk '/^RUNNING/{r=1;next} /^QUEUED/{r=0} r')
printf '%s\n' "$run" | grep -qE 'broker|hold|health|reset|power|fabric' && exit 1
printf '%s\n' "$s" | grep -m1 -E '(🔧|) hold ' | grep -q 'ended' || exit 1
exit 0
