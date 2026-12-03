#!/bin/bash
# t1229: read-only wait probe (retry_when), run model-free from the project root every few minutes.
# Exit 0 (wake) when one of these holds, 1 while none does:
#   - it is 12:00 PST 2026-12-03 or later (epoch 1796328000): the watch ends
#   - room is short (/home under 372 G free, or the data folder over 1120 G) and there is something new to
#     look at: a task that is now done or cancelled has a data folder of 200 M or more and is not in
#     seen-ended.txt (the tasks that had already ended at this pass's inventory, 05:05 PST 12-03)
#   - /home has under 330 G free (FastH3's blx04 submits are refused under 300 G; the update of 05:5x PST
#     12-03 asks for one notify under 330 G) and no wake has seen that yet (no file low-seen beside this
#     script; the woken run writes it)
# The 372 G line alone does not wake: /home was already under it at 05:20 PST (357 G) with nothing left to
# delete under the spec's rules (NOTES.md, "Proposal").
T=/home/smarton/fasth3/tt-metal/tt-project/t1229
D=/home/smarton/fasth3/data
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
END=1796328000
a=$(df --output=avail -BG "$D" 2>/dev/null | tail -1 | tr -dc 0-9)
now=$(date +%s)
t=$(TZ=America/Los_Angeles date '+%H:%M %Z')
if [ "$now" -ge "$END" ]; then echo "t1229 $t: 12:00 PST 12-03 reached, /home ${a:-?} G free: end of the watch"; exit 0; fi
if [ -z "$a" ]; then echo "t1229 $t: df gave no number for /home; waiting"; exit 1; fi
if [ "$a" -lt 330 ] && [ ! -e "$T/low-seen" ]; then echo "t1229 $t: /home $a G free, under 330 G (submits are refused under 300 G): look again (step 2) and send the blx04 disk notify"; exit 0; fi
short=""
if [ "$a" -lt 372 ]; then short="/home $a G free (under 372 G)"
else
  g=$(timeout 40 nice -n 19 du -sxBG "$D" 2>/dev/null | cut -f1 | tr -dc 0-9)
  [ -n "$g" ] && [ "$g" -gt 1120 ] && short="data folder $g G (over 1120 G)"
fi
if [ -z "$short" ]; then echo "t1229 $t: waiting: /home $a G free, data folder ${g:-?} G; room is not short; ends 12:00 PST 12-03"; exit 1; fi
ended=$("$TTP" task FastH3 list --all 2>/dev/null | awk -F'\t' '($2=="done"||$2=="cancelled"){sub(/^#/,"",$1);print $1}')
if [ -z "$ended" ]; then echo "t1229 $t: waiting: $short, but the task list gave nothing; ends 12:00 PST 12-03"; exit 1; fi
new=""
for d in "$D"/t[0-9]*; do
  id=${d##*/t}; case "$id" in *[!0-9]*) continue;; esac
  grep -qx "$id" "$T/seen-ended.txt" 2>/dev/null && continue
  printf '%s\n' "$ended" | grep -qx "$id" || continue
  m=$(timeout 15 nice -n 19 du -sxBM "$d" 2>/dev/null | cut -f1 | tr -dc 0-9)
  [ -n "$m" ] && [ "$m" -lt 200 ] && continue
  new="$new t$id(${m:-?}M)"
done
if [ -n "$new" ]; then echo "t1229 $t: $short and tasks ended since the inventory hold data:$new: repeat step 2"; exit 0; fi
echo "t1229 $t: waiting: $short, no newly ended task holds data; ends 12:00 PST 12-03"
exit 1
