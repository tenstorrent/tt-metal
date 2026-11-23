#!/bin/bash
# t740 wait probe, read-only. Exit 0 once production worker logs hold 20 warm fl2va requests from jobs
# that started on a tree whose checked-out head had the 8-thread cap (6d1c5938810), or at the deadline
# (09:00 PST 11-25, so order o80's due time gets what there is). Exit 1: not yet.
set -u
here=$(cd "$(dirname "$0")" && pwd)
pipe=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
capped=()
shopt -s nullglob
for f in /var/log/tt-device-broker/2026-11-2[3-5]_*.log; do # jobs started 11-23 UTC or later
    head -8 "$f" | grep -q '^OWNER: *ltx-host' || continue
    ws=$(head -8 "$f" | sed -n 's/^WORKSPACE: *//p')
    b=$(basename "$f")
    start=$(date -u -d "${b:0:10} ${b:11:2}:${b:13:2}:${b:15:2}" +%s) || continue
    # the tree's head when the job started: the newest reflog entry not after it
    sha=$(git -C "$ws" log -g --format='%H %gd' --date=unix HEAD 2>/dev/null |
        awk -v s="$start" '{t = $2; gsub(/[^0-9]/, "", t); if (t + 0 <= s) {print $1; exit}}')
    [ -n "$sha" ] && git -C "$ws" grep -q 'cap_torch_threads(_CALL_TORCH_THREADS)' "$sha" -- "$pipe" 2>/dev/null &&
        capped+=("$f")
done
n=0
[ ${#capped[@]} -gt 0 ] && n=$(python3 -I "$here/phases740.py" --count fl2va "${capped[@]}")
echo "production worker logs from a capped head: ${#capped[@]} ${capped[*]##*/}; warm fl2va in them: ${n:-0}"
[ "${n:-0}" -ge 20 ] && exit 0
[ "$(date +%s)" -ge "$(date -u -d '2026-11-25 17:00:00' +%s)" ] && { echo "deadline 09:00 PST 11-25 reached"; exit 0; }
exit 1
