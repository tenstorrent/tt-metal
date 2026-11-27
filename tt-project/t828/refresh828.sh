#!/bin/bash
# t828: rebuild the sheet for cells whose clips are new (sheet828.py skips what is built) and then the page.
# One CPU job at a time per task through fasth3-cpu (a second call waits for the first).
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t828; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
rc=0
$P/harness/bin/fasth3-cpu $PY -I $D/sheet828.py || rc=$?
[ ! -f $D/look828.py ] || $PY -I $D/look828.py || rc=$?
[ ! -f $D/page828.py ] || $P/harness/bin/fasth3-cpu $PY -I $D/page828.py || rc=$?
echo "[refresh828] rc=$rc $(TZ=America/Los_Angeles date '+%H:%M PST')"; exit $rc
