#!/bin/bash
# t1440 wait probe: probe1440.sh <chain name>...   (read-only, run from /home/smarton/fasth3/tt-metal, under a minute)
# Reads blx04's broker afresh on every call and prints the read time with each chain's job (running, place in line or
# ended). Exit 0 when every named chain ended (its .done file exists) or its driver is gone without one; else exit 1.
D=tt-project/t1440; left=0; line=
Q=$(timeout 30 tt-device-mcp status 2>/dev/null | head -c 20000)
at=$(TZ=America/Los_Angeles date '+%H:%M:%S PST')
[ -n "$Q" ] || at="$at (broker unreadable)"
for N in "$@"; do
  id=$(awk -F'\t' '$2 == "job" { j = $3 } END { print j }' $D/$N.state 2>/dev/null | tr -cd 0-9)
  if [ -e $D/$N.done ]; then line="$line $N ended rc $(head -c 8 $D/$N.done | tr -d '\n');"; continue; fi
  pid=$(head -c 12 $D/$N.pid 2>/dev/null | tr -cd 0-9)
  if [ -z "$pid" ] || ! tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | grep -q "chain1440.sh $N "; then
    line="$line $N driver gone without a result;"; continue; fi
  left=1
  [ -n "$id" ] || { line="$line $N no job submitted yet;"; continue; }
  w=$(printf '%s\n' "$Q" | awk -v id="$id" '/^RUNNING/ { s = "r"; next } /^QUEUED/ { s = "q"; next } /^RECENT/ { s = "" }
    s == "r" && $1 == id { print "running " $4; f = 1; exit } s == "q" && $2 == id { print "place " $1 " in line"; f = 1; exit }
    END { if (!f) print "between jobs or not in line" }')
  line="$line $N job ${id:-none} $w;"
done
if [ $left = 0 ]; then echo "ended (broker read $at):$line"; exit 0; fi
echo "broker read $at:$line" > /home/smarton/fasth3/data/t1440/tmp/probe.last 2>/dev/null; echo "waiting: task 1440 chains $* on the blx04 broker (detail: /home/smarton/fasth3/data/t1440/tmp/probe.last)"; exit 1
