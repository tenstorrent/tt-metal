#!/bin/bash
# probe1418.sh: task #1418's hand-off probe (coordinator update of 03:28 PST 12-07). Reads blx04's broker afresh on
# each call and prints the read time. Read-only. Exit 0 once the locked-camera job's rows are measured (post.k.done)
# or its driver ended without them; exit 1 while the job waits or runs.
cd /home/smarton/fasth3/tt-metal || exit 2
T=tt-project/t1418
RUN=tt-project/state/runs/5161
now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
jid() { awk '$2=="job"{id=$3} END{print id}' "$T/$1.state" 2>/dev/null; }
st() { test -n "$1" && timeout 20 tt-device-mcp status -j "$1" 2>/dev/null | awk '/^Status:/{print $2; exit}'; }
k=$(jid k); c=$(jid c); sk=$(st "$k"); sc=$(st "$c")
fuse="not measured yet"; test -e $T/wake.final.done && fuse="measured"
line="job ${k:-none} (locked-camera arms) ${sk:-unread}; job ${c:-none} (fuse 0.75) ${sc:-unread}, rows $fuse; broker read at $now"
if test -e $T/post.k.done; then echo "t1418 locked-camera rows are measured: $line"; exit 0; fi
if test -e $RUN/go1418k.rc; then echo "t1418 chain k ended without rows (rc $(cat $RUN/go1418k.rc)): $line"; exit 0; fi
echo "t1418 waiting on the blx04 broker: $line"; exit 1
