#!/bin/bash
# chains1434.sh: task #1434's two blx04 jobs on the task head 9ef37adb150f, one model load each (the two cells are
# two weights files), the hedgehog prompt as text alone, seed 44, 1344x768, at defaults (no low-res key):
#   hh  file v1t, 10 s, 4 forwards: the cell the head takes out of LOWRES_DEFAULTS; a warm-up clip, then the kept one.
#   oe  old Eros (q7a), 6 s, 4 forwards: the cell the table keeps (first 2 forwards at latent 32x56).
# Once the line is short enough (below) both take their place in it at once (the broker runs one at a time, first in, first out); run1434.sh's
# guard keeps the second from opening the device after a failed test of the first. all.done is written last.
D=$(cd "$(dirname "$0")" && pwd)
rm -f $D/all.done
# The coordinator's order for this task (update of 12-07 04:30 PST): the jobs take their place only when FastH3 has
# fewer than 6 jobs waiting in blx04's line. An unreadable line counts as not yet.
line() {
  timeout 60 /usr/local/bin/tt-device-mcp status 2> /dev/null | awk '
    /^QUEUED/ { q = 1; next } /^RECENT/ { q = 0; ok = 1 }
    q && index($0, "/home/smarton/fasth3/tt-metal/tt-project/") { n++ }
    END { if (ok) print n + 0; else print "?" }'
}
last=
while :; do
  n=$(line)
  [ "$n" = "$last" ] || echo "$(TZ=America/Los_Angeles date '+%F %H:%M %Z') FastH3 jobs waiting on blx04: $n" >> $D/line.log
  last=$n
  case $n in '' | '?') ;; *) [ "$n" -lt 6 ] && break ;; esac
  sleep 120
done
bash $D/chain1434.sh hh hh hht-10-f4-lr-s44-w,hht-10-f4-lr-s44 - 2 & a=$!
sleep 45
bash $D/chain1434.sh oe oe oet-6-f4-lr-s44 - 2 & b=$!
wait $a $b
echo "hh=$(cat $D/hh.done 2>/dev/null) oe=$(cat $D/oe.done 2>/dev/null)" > $D/all.done
