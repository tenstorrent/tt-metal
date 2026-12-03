#!/bin/bash
# t1188: the mechanical steps after the two waits, model-free, so the wake that follows only reads and judges.
# Usage: after1188.sh <run dir of the reference job>
# Launch: ttp detach after1188 --idle-ok "waits on the CPU reference and the blx04 broker" -- bash after1188.sh <run dir>
# 1. waits (a check a minute, 8 h at most) until the reference's rc file and the twin chain's done file exist;
# 2. when the reference ended clean (rc 0 and its end marker): post1188.py through fasth3-cpu (exports, measures,
#    crops, TABLE.txt, numbers.json, sheet) in the output folder; a missing twin is named there, not an error;
# 3. when both exports exist: VBench's three fast dimensions on them, on blx04's scoring places, one after another
#    (fasth3-score --local --list; reported, never deciding, by the rule).
# It starts and stops no other process. Exit 0: post ran (see its log for what is missing). 3: the reference did not
# end clean. 4: the 8 h ran out. 5: post1188.py failed.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1188
RUN=${1:?run dir}
DATA=/home/smarton/fasth3/data/t1188; OUT=/home/smarton/fasth3/private/sulphur3/cpu-full
TOKEN=ex4r-r-f49-t-s44
end=$(( $(date +%s) + 8 * 3600 ))
until [ -e "$RUN/ref1188.rc" ] && [ -e "$D/twin.done" ]; do
  [ "$(date +%s)" -lt "$end" ] || { echo "after1188: 8 h without both ends (reference rc: $(ls "$RUN/ref1188.rc" 2>&1), twin: $(ls "$D/twin.done" 2>&1))"; exit 4; }
  sleep 60
done
echo "after1188: $(date '+%F %T %Z') reference rc $(cat "$RUN/ref1188.rc"), twin chain exit $(cat "$D/twin.done")"
if [ "$(cat "$RUN/ref1188.rc")" != 0 ] || ! grep -aq 'REF1188 ok' "$RUN/ref1188.log"; then
  echo "after1188: the reference did not end clean; its last lines:"; tail -5 "$RUN/ref1188.log"
  exit 3
fi
mkdir -p "$DATA/tmp/post" "$DATA/vb"
cd "$DATA/tmp/post" || exit 2
"$P/harness/bin/fasth3-cpu" /home/smarton/fasth3/tt-metal/python_env/bin/python -I "$D/post1188.py" > "$DATA/tmp/post/post1188.log" 2>&1
rc=$?
tail -3 "$DATA/tmp/post/post1188.log"
[ "$rc" = 0 ] || { echo "after1188: post1188.py failed, rc $rc"; exit 5; }
R=$OUT/clips/R-comfyui-s3-$TOKEN.mp4; T=$OUT/clips/T-device-s3.d-$TOKEN.mp4
if [ -e "$R" ] && [ -e "$T" ]; then
  DIMS=subject_consistency,background_consistency,imaging_quality
  printf '%s %s %s %s\n' "$R" t1188-R-comfyui-s3 "$DIMS" "$DATA/vb/R.log" "$T" t1188-T-device-s3d "$DIMS" "$DATA/vb/T.log" > "$DATA/vb/list.txt"
  "$P/harness/bin/fasth3-score" --local --list "$DATA/vb/list.txt" > "$DATA/vb/list.log" 2>&1
  echo "after1188: scoring list ended, rc $?; VB lines: R $(grep -ac '^VB ' "$DATA/vb/R.log" 2>/dev/null), T $(grep -ac '^VB ' "$DATA/vb/T.log" 2>/dev/null)"
else
  echo "after1188: no pair of exports, no scoring"
fi
echo "after1188: done $(date '+%F %T %Z')"
exit 0
