#!/bin/bash
# Task 878: the wait's on_pass_cmd, run once the second pre-check round (stage878b, stage.sh) has ended. Commits
# the round's state files and writes the final hand-off (done) to $TTP_RESULT, so no model run is needed for it.
# A node that passed needs a model run (the job moves of the spec): exit 3 then, nothing written.
cd /home/smarton/fasth3/tt-metal || exit 1
T=tt-project/t878
NODES="bh-glx-120-b05u02 bh-glx-120-a09u08 bh-glx-120-b09u02 bh-glx-120-b09u08 bh-glx-110-c01u08 bh-glx-110-c09u20 bh-glx-110-c10u20"
[ -n "$TTP_RESULT" ] || { echo "finish2.sh: TTP_RESULT is not set" >&2; exit 2; }
for n in $NODES; do
  if grep -q '^PASS' $T/stage-$n.verdict 2>/dev/null; then echo "finish2.sh: $n passed: the job moves need a model run" >&2; exit 3; fi
done
for n in $NODES; do [ -s $T/stage-$n.verdict ] || { echo "finish2.sh: no verdict for $n" >&2; exit 2; }; done
paths=
for f in $T/stage-*.verdict* $T/check-*.run* $T/ledger.log; do
  [ -e "$f" ] || continue
  if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1 || ! git diff --quiet -- "$f"; then paths="$paths $f"; fi
done
committed=committed
if [ -n "$paths" ]; then
  tt-project/harness/bin/tp-commit $'tt-project: t878 second pre-check round: state files\n\nCo-Authored-By: Claude <noreply@anthropic.com>' $paths >&2 \
    || { committed=uncommitted; echo "finish2.sh: tp-commit failed" >&2; }
fi
json=$(/usr/bin/python3 $T/final878b.py $committed $NODES) && [ -n "$json" ] \
  || { echo "finish2.sh: final878b.py failed" >&2; exit 2; }
printf '%s\n' "$json" > "$TTP_RESULT"
