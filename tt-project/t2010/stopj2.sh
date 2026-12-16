#!/bin/bash
# Task 2010: once job J1 of chain2010 is over (an exit other than 7, or its second try), stop the chain so that J2 is not sent
# (the order covers one same-box timing job). Stops only this task's own detached chain, through ttp detach --stop.
Q=/home/smarton/fasth3/data/t2010; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; S=$Q/chain-steps.log
END=$(( $(date +%s) + 5400 ))
while [ "$(date +%s)" -lt $END ]; do
  n=$(grep -c ' J1 try ' $S 2>/dev/null); last=$(grep ' J1 try ' $S 2>/dev/null | tail -n 1)
  if [ "${n:-0}" -ge 2 ] || { [ "${n:-0}" -ge 1 ] && ! echo "$last" | grep -q 'exit 7$'; }; then
    $TTP detach --stop chain2010 --why "t2010: J1 is over ($last); J2 would be a second blx04 job beyond the one same-box job the order covers" 2>&1 | tail -n 3
    echo "$(TZ=America/Los_Angeles date +%H:%M:%S) PST stopped the chain after: $last" | tee $Q/j1.over
    exit 0
  fi
  [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/8086/chain2010.rc ] && { echo "chain ended by itself" | tee $Q/j1.over; exit 0; }
  sleep 3
done
echo "no J1 end in 90 min"; exit 1
