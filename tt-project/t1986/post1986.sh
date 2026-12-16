#!/bin/bash
# Task 1986: after the chain ends, the mechanical part: latents beside the authors', then the read and the pair copy. Writes post.log.
Q=/home/smarton/fasth3/data/t1986; T=/home/smarton/fasth3/tt-metal/tt-project
{ date +"%H:%M:%S %Z"; cat $Q/chain-steps.log 2>/dev/null
  if [ -s $Q/out/v1t/audio-p31-s42.npy ]; then
    $T/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python $T/t1986/cmp1986.py $Q/out/v1t /home/smarton/fasth3/data/t1940/rec/s42
    bash $T/t1986/read1986.sh
  else echo "post1986: no raw sound file: the job did not finish"; tail -n 20 $(ls -t $Q/out/v1t/run-*.log 2>/dev/null | head -1) 2>/dev/null | cut -c1-300; fi
} > $Q/post.log 2>&1
echo "post1986 rc=$?" >> $Q/post.log; exit 0
