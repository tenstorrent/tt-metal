#!/bin/bash
# post1161.sh: after the fix chain fx (blx04 job 301) has ended: the split table with the fix arm (split-fix.txt) and
# the reading of both fix clips against the authors' clips with the method forms (post1161.py). CPU only, one process
# at a time through fasth3-cpu. Launch: ttp detach post1161 --step none --idle-ok "waits on the blx04 broker" -- bash post1161.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1161
OUT=/home/smarton/fasth3/private/lightx2v-text-fwd1
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
while [ ! -e $T/t1161/fx.done ]; do sleep 60; done
echo "post1161 $(now): chain fx ended with rc $(cat $T/t1161/fx.done); $(tail -1 $T/t1161/fx.state)"
ls -la $R/out/lx.d/ | grep -E 'fix|embedder' || echo "post1161: no fix output in $R/out/lx.d"
cd $R/work || exit 2
rc=0
HF_HUB_OFFLINE=1 $T/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I $T/t1161/split1161.py $R/split-fix.json > $R/split-fix.txt 2>&1 || rc=1
echo "post1161 $(now): split rc $rc: $R/split-fix.txt"
$T/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $T/t1161/post1161.py $OUT/fix || rc=1
echo "post1161 $(now): ended rc $rc: $OUT/fix/FIX.txt"
exit $rc
