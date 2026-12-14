#!/bin/bash
# early1876.sh: once both copy chains of run 7342 ended (device rows of job 152 and of the fed arm are on
# yyz2-d26u08), make the table over the blocks the authors' fp32 run has so far and apply the rule.
end=$(( $(date +%s) + 3600 ))
until [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/hop-ptext.rc ] && [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/fedchain.rc ]; do
  [ "$(date +%s)" -ge $end ] && { echo "early1876: copies not done after 60 min"; exit 3; }
  sleep 20
done
echo "early1876: hop-ptext rc $(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/hop-ptext.rc), fedchain rc $(cat /home/smarton/fasth3/tt-metal/tt-project/state/runs/7342/fedchain.rc)"
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1876/final1876.sh T-blocks-early out-fp32/blocks-f1/block16.pt
