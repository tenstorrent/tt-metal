#!/bin/bash
# probe1239b.sh [<run folder of the detached step c1239a2>]: retry_when of task #1239 from run 4558 on. Read-only.
# Exit 0 once arm A's second chain ended (c1239a2.done), its detached step is gone, or it is 15:00 PST of 12-03
# (the order is due 18:00 PST: the wake then reports what is in); 1 while arm A's job waits on disk room, in line or runs.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=${1:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/4558}; D=/home/smarton/fasth3/tt-metal/tt-project/t1239
jobs() { cat $D/*.ran 2>/dev/null | sort -u | grep -c '^[0-9]' || true; }
if [ -s $D/c1239a2.done ]; then
  echo "t1239: arm A's chain c1239a2 ended (rc $(cat $D/c1239a2.done)), jobs so far $(jobs); arm M: $(tail -1 $D/c1239m.results 2>/dev/null | cut -c1-90)"; exit 0; fi
$T detach --check $R/c1239a2.rc > /dev/null 2>&1; m=$?
if [ $m != 1 ]; then echo "t1239: the step c1239a2 ended (check rc $m) without its done file, jobs so far $(jobs)"; exit 0; fi
if [ "$(date +%s)" -ge 1796338800 ]; then
  echo "t1239: 15:00 PST reached with arm A not in, jobs so far $(jobs): report what is in; $(tail -1 $D/c1239a2.log 2>/dev/null | cut -c1-120)"; exit 0; fi
echo "t1239: waiting on arm A (step c1239a2): $(tail -1 $D/c1239a2.log 2>/dev/null | cut -c1-170)"; exit 1
