#!/bin/bash
# t1066: once the scoring pass (after1066) has made the sheets, make the per-arm montages for the look
# (score1066.py looks) and judge what is measured. It does not wait for VBench: with the exabox route down the
# VBench list runs one clip at a time on blx04 for hours, and after1066 judges again when that ends.
# Run detached: ttp detach looks1066b --idle-ok "waits on the scoring pass" -- bash tt-project/t1066/looks1066.sh
RUN=${1:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/3876}
cd /home/smarton/fasth3/tt-metal || exit 2
now() { TZ=America/Los_Angeles date +"%H:%M PST"; }
until grep -q "^== sheets rc=" "$RUN/after1066.log" 2>/dev/null || [ -e "$RUN/after1066.rc" ]; do sleep 30; done
echo "sheets made: $(grep "^== .* rc=" "$RUN/after1066.log" | tr '\n' ';') $(now)"
FAIL=0
for s in looks judge; do
  rc=0
  tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1066/score1066.py $s || rc=$?
  echo "== $s rc=$rc $(now)"
  [ $rc = 0 ] || FAIL=1
done
echo "VBench logs so far: $(grep -l '^VB ' /home/smarton/fasth3/data/t1066/vb/*.log 2>/dev/null | wc -l) of $(wc -l < /home/smarton/fasth3/data/t1066/vbench.list) $(now)"
exit $FAIL
