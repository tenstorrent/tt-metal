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
# (run 5191) the wake waits for the judging material too (tmp/matwatch1422.sh: thin-line rows and crop sheets,
# log/mat-<stage>.done); the check-in time below covers a material job that died
for st in bis1 bis2; do
  if [ -e "$R/log/mat-$st.done" ] && [ ! -e "$R/log/judged-$st" ]; then echo "t1422: the one-switch clips of $st are measured and wait for their look"; exit 0; fi
done
# (run 5218) the bisect's pick on the motion scene (motion1422.sh): its clips, bgstab rows and crops
if [ -e "$R/log/mat-mot.done" ] && [ ! -e "$R/log/judged-mot" ]; then echo "t1422: the motion-scene clips of the pick are measured and wait for their look"; exit 0; fi
if [ -e "$R/log/mat-tp.done" ] && [ ! -e "$R/log/judged-tp" ]; then echo "t1422: the two-pass clips of the pick are measured and wait for their look"; exit 0; fi
# the VBench rows of arm O (vb/scored-all, judged-vb) wake nothing on their own: they are read at the next wake
for rc in $T/state/runs/*/postwatch1422.rc; do
  if [ -e "$rc" ] && [ ! -e "$R/log/judged-all" ]; then echo "t1422: the post watch ended (rc $(cat "$rc"))"; exit 0; fi
done
# (run 5255) an ended or failed job is named, never read as running: a chain result with a failed job nobody has
# looked at yet (log/seen-fail-<chain> marks the look), and a job the broker says has ended while its chain
# recorded no end (the chain died); a chain with <chain>.done is over
D=$T/t1422
for s in "$D"/*.state; do
  [ -e "$s" ] || continue; lab=$(basename "$s" .state)
  bad=$(grep -E 'status=(failed|killed|timeout)|exit=[1-9]' "$D/$lab.results" 2>/dev/null | tail -1 | cut -c1-120)
  if [ -n "$bad" ] && [ ! -e "$R/log/seen-fail-$lab" ]; then echo "t1422: chain $lab has a failed job: $bad"; exit 0; fi
  [ -e "$D/$lab.done" ] && continue
  for j in $(awk -F'\t' '$2=="job"{o[$3]=1} $2=="end"{delete o[$3]} END{for(k in o)print k}' "$s"); do
    st=$(timeout 20 tt-device-mcp status -j "$j" 2>/dev/null | awk '/^Status:/{print $2; exit}')
    case "$st" in running|queued|pending|"") ;; *) echo "t1422: job $j of chain $lab ended ($st) and its chain recorded no result"; exit 0;; esac
  done
done
# every stage judged: nothing of this task is in line, so the wait is over
all=1; for st in all lad bis1 bis2 mot tp; do [ -e "$R/log/judged-$st" ] || all=0; done
if [ "$all" = 1 ]; then echo "t1422: every stage is judged and no job of this task is in line"; exit 0; fi
# a check-in time (epoch in log/wake-by, rewritten by each wake) so a stalled queue still gets a look
if [ -s "$R/log/wake-by" ] && [ "$(date +%s)" -ge "$(cat "$R/log/wake-by")" ]; then echo "t1422: check-in time reached"; exit 0; fi
echo "t1422: waiting on chain1422's blx04 broker jobs and their CPU post step"
exit 1
