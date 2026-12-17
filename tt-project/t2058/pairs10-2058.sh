#!/bin/bash
# Task 2058: the 10 s pair folders of seed 42, both stacks' arms beside the proxy's dense clip (host CPUs only, one at a time).
H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
D=/home/smarton/fasth3/tt-metal/tt-project/t2058
Q=/home/smarton/fasth3/data/t2058
P=/home/smarton/fasth3/private/t2058/pairs
for tok in st1-n243-t-s42 ex4-n243-e-s42; do
  [ -e $P/hyperflow-$tok/manifest.json ] || $H/fasth3-cpu $PY $D/pair2058.py $tok --arms hhd,hhs,ohd,ohc,ohk --base hhd --out $P/hyperflow-$tok >> $Q/pair.log 2>&1
  [ -e $P/flash-$tok/manifest.json ] || $H/fasth3-cpu $PY $D/pair2058.py $tok --arms hfd,hfs,ofd,ofc --base hfd --out $P/flash-$tok >> $Q/pair.log 2>&1
done
ls -d $P/hyperflow-* $P/flash-* 2>/dev/null
