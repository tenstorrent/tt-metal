#!/bin/bash
# t1105 CPU step after a device job (chain1105.sh calls it; safe to run again by hand): the reference check first
# (hedgehog seed 42, alley seed 6: export, shimmer, time by stage, the choice) and its report to the user the moment
# it is measured, then every other clip and the side measures (first pass, sound, stills, pairs, background).
# All of it through fasth3-cpu (one process, 4 threads, nice 19, CPUs 16-23). VBench is its own step (fasth3-score).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1105
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
rc=0
echo "cpu step starts $(now)"
$P/harness/bin/fasth3-cpu $PY $D/m1105.py ref || rc=$?
for w in 1344 1024; do
  if [ -e $R/measures/ref-$w.done ] && [ -s $D/report-ref-$w.txt ] && [ ! -e $D/report-ref-$w.posted ]; then
    if ttp notify --severity normal "$(cat $D/report-ref-$w.txt)"; then
      now > $D/report-ref-$w.posted
      ttp obligation progress o379 "task #1105: the ${w}x768 reference pair (short two-pass as one request with the device upscaler, beside dddd) is measured and reported $(now): $D/report-ref-$w.txt" || true
    else
      echo "notify of report-ref-$w.txt failed $(now)"; rc=22
    fi
  fi
done
$P/harness/bin/fasth3-cpu $PY $D/m1105.py rest || rc=$?
echo "cpu step ends $(now) rc=$rc"
exit $rc
