#!/bin/bash
# task 1302: once chain m10 (the one blx04 job of the Mystic 10 s pair) has ended 0, exports and measures the pair
# (measure1302.py: exports, rows, crops, the side-by-side pair), runs first.py on the two exports and scores them with
# VBench through fasth3-score (RULE-MYSTIC10.txt, line M10-VB). The warm-up renders' lossless frames are removed after
# the measure (never measured). Starts no device job. $1: the latest time (epoch) to wait for the chain.
# Exit: 0 all steps ran, 4 the chain had not ended by $1, 5 the chain ended other than 0, 6 a record is missing,
# 7 the measure failed.
T=/home/smarton/fasth3/tt-metal/tt-project/t1302
O=/home/smarton/fasth3/data/t1302/out
V=$O/v1tm025
C=/home/smarton/fasth3/private/two-pass-shapes/clips
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
SCORE=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score
UNTIL=${1:?epoch}
ONE=mystic-10s-1344x768-one-pass-f8-s44.mp4
TWO=mystic-10s-1344x768-two-pass-f8-s44.mp4
while [ ! -e "$T/m10.done" ]; do
  [ "$(date +%s)" -ge "$UNTIL" ] && { echo "post1302: chain m10 had not ended by the limit"; exit 4; }
  sleep 20
done
rc=$(cat "$T/m10.done")
echo "post1302: chain m10 ended $rc at $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
[ "$rc" = 0 ] || exit 5
for a in eu 2p; do
  for e in json yuv aud.npy; do
    [ -s "$V/v1tm025-ex4s-10-1344x768-f8-$a-s44.$e" ] || { echo "post1302: missing v1tm025-ex4s-10-1344x768-f8-$a-s44.$e"; exit 6; }
  done
done
(cd "$T" && "$CPU" "$PY" -I measure1302.py stage-m10.json "$O/m10-rows.json" > "$O/m10-block.tmp" 2> "$O/m10-measure.err")
rc=$?
echo "post1302: measure rc $rc"
[ "$rc" = 0 ] || { tail -n 5 "$O/m10-measure.err"; exit 7; }
mv "$O/m10-block.tmp" "$O/m10-block.txt"
rm -f "$V/v1tm025-ex4s-10-1344x768-f8-eu-s44-w.yuv" "$V/v1tm025-ex4s-10-1344x768-f8-2p-s44-w.yuv"
"$CPU" "$PY" -I /home/smarton/chat-run/first.py "$C/$ONE" "$C/$TWO" > "$O/m10-first.txt" 2> "$O/m10-first.err"
echo "post1302: first.py rc $?"
D=subject_consistency,background_consistency,imaging_quality,motion_smoothness
printf '%s\n' "$C/$ONE m10-one $D $O/m10-vb-one.log" "$C/$TWO m10-two $D $O/m10-vb-two.log" > "$O/m10-vb.list"
"$SCORE" --local --list "$O/m10-vb.list"
echo "post1302: fasth3-score rc $? at $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
grep -h '^VB ' "$O/m10-vb-one.log" "$O/m10-vb-two.log" | cut -c1-400
exit 0
