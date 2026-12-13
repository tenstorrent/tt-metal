#!/bin/bash
# FastH3 task 1731, blx04 side, read only, model-free: is the wait for Quad on yyz2-d35u02 over?
# It opens no ssh to the box and reads no chip. Exit 0 (wake a model run) when one of these holds:
#   Quad replied to one of our notes in the thread (stop request 854020dca4372eff, shared lock 46d72fda78c058d6);
#   Quad's box-status row for d35u02 is no longer busy;
#   the set-up chain of run 6792 ended with a failure;
#   it is past the end Quad's row gives for the soak (09:39 PST 12-13; bound 09:50 PST), so a run can read the box's state.
# Exit 1: not yet (one constant line; the last reads are in $D/probe.last).
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1731; TTP=$P/harness/bin/ttp
QS=/home/smarton/quad/results/yyz2-803/box-status.tsv; RC=$P/state/runs/6792/setup1731.rc; BOUND=1797184200
mkdir -p $D; why=""
for n in 854020dca4372eff 46d72fda78c058d6; do
  timeout 20 $TTP ack-wait probe --from Quad --hash $n > /dev/null 2>&1 && why="$why quad-reply($n)"
done
R=$(awk -F'\t' '$1 == "d35u02" { print $2 " " $3 " " $5 }' $QS 2> /dev/null | head -n 1 | cut -c1-90)
case $R in busy* | "") ;; *) why="$why quad-row($R)" ;; esac
if [ -s $RC ]; then
  rc=$(head -c 8 $RC | tr -dc '0-9'); [ "${rc:-0}" = 0 ] || why="$why setup-failed(rc $rc)"
fi
[ "$(date +%s)" -ge $BOUND ] && why="$why past-quad-check"
echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') row: ${R:-none}; setup rc: $(head -c 8 $RC 2> /dev/null | tr -dc '0-9'); pass:${why:- no}" > $D/probe.last
if [ -n "$why" ]; then echo "probe1731: the wait is over:$why"; exit 0; fi
echo "probe1731: waiting for Quad's note that soak 15777 on yyz2-d35u02 has stopped (last reads in $D/probe.last)"; exit 1
