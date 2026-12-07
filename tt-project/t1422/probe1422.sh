#!/bin/bash
# t1422 wait probe (read-only, model-free): exit 0 when a stage's clips are measured and not yet judged
# (log/post-<stage>.done without log/judged-<stage>), or when the post watch ended; exit 1 while not.
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/private/fast-vs-full
for st in ${T1422_STAGES:-srv v1n all}; do
  if [ -e "$R/log/post-$st.done" ] && [ ! -e "$R/log/judged-$st" ] && [ ! -e "$R/log/judged-all" ]; then echo "t1422: stage $st is measured and waits for its look"; exit 0; fi
done
# the ladder arms of the 02:45 PST update (chain lad, ladwatch1422.sh): their own marker, not covered by judged-all
if [ -e "$R/log/post-lad.done" ] && [ ! -e "$R/log/judged-lad" ]; then echo "t1422: the ladder clips are measured and wait for their look"; exit 0; fi
# the one-switch arms of the bisect (bisect1422.sh): bv and bs first, then ba and bf
for st in bis1 bis2; do
  if [ -e "$R/log/post-$st.done" ] && [ ! -e "$R/log/judged-$st" ]; then echo "t1422: the one-switch clips of $st are measured and wait for their look"; exit 0; fi
done
if [ -e "$R/log/judged-all" ] && [ -e "$R/vb/scored-all" ] && [ ! -e "$R/log/judged-vb" ]; then echo "t1422: VBench is scored and waits for its read"; exit 0; fi
if [ -e "$R/log/judged-all" ] && [ ! -e "$R/vb/scored-all" ]; then echo "t1422: waiting on the VBench scoring of the clips"; exit 1; fi
for rc in $T/state/runs/*/postwatch1422.rc; do
  if [ -e "$rc" ] && [ ! -e "$R/log/judged-all" ]; then echo "t1422: the post watch ended (rc $(cat "$rc"))"; exit 0; fi
done
# a check-in time (epoch in log/wake-by, rewritten by each wake) so a stalled queue still gets a look
if [ -s "$R/log/wake-by" ] && [ "$(date +%s)" -ge "$(cat "$R/log/wake-by")" ]; then echo "t1422: check-in time reached"; exit 0; fi
echo "t1422: waiting on chain1422's blx04 broker jobs and their CPU post step"
exit 1
