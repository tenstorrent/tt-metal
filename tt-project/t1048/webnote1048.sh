#!/bin/bash
# t1048, update of message id 1875: the chat agent's web-export clips beside its /v1 clips of the same cases and
# seeds, scoring only (CPU through fasth3-cpu: nice 19, at most 4 threads; no device job, no re-encode), posted as
# one note. These rows are kept out of the switch verdict. `numbers` skips every clip already measured, so a
# rerun only rewrites the page.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1048
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
DEST=/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches
$P/harness/bin/fasth3-cpu $PY -I $D/post1048.py numbers turbo || { echo "numbers failed"; exit 1; }
line=$(nice -n 19 $PY -I $D/post1048.py web | sed -n 's/^WEB: //p' | tail -1)
[ -n "$line" ] || { echo "no web line"; exit 1; }
echo "WEB: $line"
ttp note "result: web export against /v1 export (scoring only, the chat agent's own clips; not part of the switch verdict; update of message id 1875): $line. Table so far: $DEST/SWITCH.txt"
