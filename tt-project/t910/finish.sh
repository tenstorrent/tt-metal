#!/bin/bash
# Task 910: the wait's on_pass_cmd, run once the detached driver (run910.sh) has ended. Commits the state files
# and writes the final hand-off (done) to $TTP_RESULT, so no model run is needed for it. A model run is needed
# (exit 3, nothing written) when a node passed (it judges the added node) or a target was not removed.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t910
NODES="bh-glx-120-b04u08 bh-glx-110-a08u14 bh-glx-110-c04u02"
TARGETS="tree:t772b src:t417 src:t482 src:t496 jit:t772b jit:t769b jit:t789 jit:t789b jit:t791 jit:t793 jit:t794 jit:t806"
[ -n "$TTP_RESULT" ] || { echo "finish.sh: TTP_RESULT is not set" >&2; exit 2; }
for n in $NODES; do
  [ -s $T/stage-$n.verdict ] || { echo "finish.sh: no verdict for $n: a model run relaunches run910.sh" >&2; exit 3; }
  if grep -q '^PASS' $T/stage-$n.verdict; then echo "finish.sh: $n passed: a model run judges the added node" >&2; exit 3; fi
  if [ -e $T/check-$n.fit ] && ! grep -q '^FAIL' $T/stage-$n.verdict; then echo "finish.sh: $n passed its pre-check, no stage verdict" >&2; exit 3; fi
done
for kn in $TARGETS; do
  grep -qE "rc=0 GONE ${kn%%:*} ${kn#*:} " $T/removed.txt 2>/dev/null || { echo "finish.sh: $kn is not removed: a model run decides" >&2; exit 3; }
done
paths=
for f in $T/stage-*.verdict $T/check-*.run $T/check-*.fit $T/warm-*.run $T/stage-*.run $T/removed.txt $T/rm910.done $T/ledger.log; do
  [ -e "$f" ] || continue
  if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1 || ! git diff --quiet -- "$f"; then paths="$paths $f"; fi
done
committed=committed
if [ -n "$paths" ]; then
  tt-project/harness/bin/tp-commit $'tt-project: t910 pre-check verdicts and removal record\n\nCo-Authored-By: Claude <noreply@anthropic.com>' $paths >&2 \
    || { committed=uncommitted; echo "finish.sh: tp-commit failed" >&2; }
fi
json=$(/usr/bin/python3 $T/final910.py $committed $NODES) && [ -n "$json" ] \
  || { echo "finish.sh: final910.py failed" >&2; exit 2; }
printf '%s\n' "$json" > "$TTP_RESULT"
