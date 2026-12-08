#!/bin/bash
# FastH3 task 1528: the wait on the owners' answers for the yyz2-d26u02 picture lane (model-free, read only, from the
# project root). Exit 0 once sulphur and tt-buddy have both answered the asks (notes 91420af0bab637eb and
# 778a17a0af77b28b), or after 15:10 EST 12-08 (then the wake reads the inbox itself: an answer may not name the hash);
# exit 1 until then, with one fixed line.
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin
if [ "$(date +%s)" -ge 1796760600 ]; then echo "wait1528: time cap reached; read the answers by hand"; exit 0; fi
if $P/ttp ack-wait --from sulphur --hash 91420af0bab637eb probe > /dev/null 2>&1 &&
   $P/ttp ack-wait --from tt-buddy --hash 778a17a0af77b28b probe > /dev/null 2>&1; then
  echo "wait1528: both owners have answered"; exit 0
fi
echo "wait1528: waiting for the answers of sulphur and tt-buddy on device jobs on yyz2-d26u02"; exit 1
