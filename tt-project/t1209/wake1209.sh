#!/bin/bash
# t1209: read-only wait probe (retry_when), run model-free from the project root every few minutes.
# Exit 0 (wake) when one of these holds, 1 while none does:
#   - the urgent order is answered: /home/smarton/fasth3/private/urgent-2698-answered exists
#   - it is 06:00 PST 2026-12-03 or later (epoch 1796306400)
#   - /home has under 372 G free (the room a new 62 G leaf needs before it: 310 G must stay free after)
M=/home/smarton/fasth3/private/urgent-2698-answered
END=1796306400
a=$(df --output=avail -BG /home/smarton/fasth3/data 2>/dev/null | tail -1 | tr -dc 0-9)
now=$(date +%s)
t=$(TZ=America/Los_Angeles date '+%H:%M %Z')
if [ -e "$M" ]; then echo "t1209 $t: urgent order answered (marker exists), /home ${a:-?} G free: end"; exit 0; fi
if [ "$now" -ge "$END" ]; then echo "t1209 $t: 06:00 PST 12-03 reached, /home ${a:-?} G free: end"; exit 0; fi
if [ -z "$a" ]; then echo "t1209 $t: df gave no number for /home; waiting"; exit 1; fi
if [ "$a" -lt 372 ]; then echo "t1209 $t: /home ${a} G free, under 372 G: free room (step 3)"; exit 0; fi
echo "t1209 $t: waiting: /home ${a} G free (wake under 372 G), no marker, ends 06:00 PST 12-03"
exit 1
