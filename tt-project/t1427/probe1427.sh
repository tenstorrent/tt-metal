#!/bin/bash
# t1427 wait probe (read-only, model-free): exit 0 when a scene's chain ended (measured or failed) and is not yet
# judged (judged-<scene>), or when both chains ended; exit 1 while not.
D=/home/smarton/fasth3/tt-metal/tt-project/t1427
for s in hh mo; do
  [ ! -e $D/judged-$s ] || continue
  if [ -e $D/post-$s.done ]; then echo "t1427: scene $s is measured and waits for its look"; exit 0; fi
  if [ -e $D/$s.done ] && [ "$(cat $D/$s.done)" != 0 ]; then echo "t1427: the chain of scene $s ended with a failure"; exit 0; fi
done
if [ -e $D/all.done ] && [ ! -e $D/judged-all ]; then echo "t1427: both chains ended"; exit 0; fi
# a check-in time (epoch in wake-by, rewritten by each wake) so a stalled queue still gets a look
if [ -s $D/wake-by ] && [ "$(date +%s)" -ge "$(cat $D/wake-by)" ]; then echo "t1427: check-in time reached"; exit 0; fi
echo "t1427: waiting on the blx04 broker jobs of the two scenes and their CPU post step"
exit 1
