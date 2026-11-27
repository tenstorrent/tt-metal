#!/bin/bash
# Runs chain792.sh on plan $2 once plan $1's chain has ended (its .done file), so two t792 chains never interleave.
# Then, on the host only, the seam check of the real-latent arms (seam792.py r64 r32) when both are done.
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t792
while [ ! -s $D/$1.done ]; do sleep 60; done
bash $D/chain792.sh $D/$2.plan; rc=$?
if [ -e $R/out/r64/done ] && [ -e $R/out/r32/done ] && [ ! -e $R/out/seam/seam.json ]; then
  mkdir -p $R/out/seam
  nice /home/smarton/fasth3/tt-metal/python_env/bin/python3 $D/seam792.py $R/out/r64 $R/out/r32 $R/out/seam > $R/out/seam/seam.log 2>&1 || echo "seam792 rc=$?" >> $R/out/seam/seam.log
fi
exit $rc
