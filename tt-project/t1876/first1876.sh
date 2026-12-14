#!/bin/bash
# first1876.sh: once the fed arm's rows and the device rows of blocks 6-19 (hopmid) are on yyz2-d26u08, make the
# table over blocks 0-19 as far as the authors' fp32 run has them, and apply the rule.
end=$(( $(date +%s) + 3600 ))
until [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/hopmid.rc ] && [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/fedchain.rc ]; do
  [ "$(date +%s)" -ge $end ] && { echo "first1876: copies not done after 60 min"; exit 3; }
  sleep 15
done
echo "first1876: hopmid rc $(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/hopmid.rc), fedchain rc $(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/fedchain.rc)"
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1876/final1876.sh T-blocks-first out-fp32/blocks-f1/block16.pt
