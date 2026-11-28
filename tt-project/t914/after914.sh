#!/bin/bash
# t914: what follows the device chain, with no model run in between: waits for chain914.done, then the offline
# steps (post914.py through fasth3-cpu: first pass, mp4s, crops, VBench list, sheet) and the VBench list through
# fasth3-score (more than 4 clips go to exabox by itself). Launched detached with --idle-ok.
# Exit 0: all ran. 3: the vae line left no finished decode set. 4: the chain never ended. 5: post914 failed.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t914; R=/home/smarton/fasth3/data/t914
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
n=0; until [ -e $D/chain914.done ]; do
  n=$((n + 1)); [ $n -le 480 ] || { echo "chain914 not done after 8 h"; exit 4; }
  sleep 60; done
echo "chain rc=$(cat $D/chain914.done) $(now)"; cat $D/chain914.results
[ -e $R/out/done ] || [ -e $R/out/done.eros ] || { echo "the vae line did not finish: nothing to post-process"; exit 3; }
$P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $D/post914.py first mp4 vblist sheet \
  || { echo "post914 failed rc=$? $(now)"; exit 5; }
echo "post914 done $(now)"
$P/harness/bin/fasth3-score --list $D/vb914.list; rc=$?
echo "fasth3-score rc=$rc $(now)"; exit $rc
