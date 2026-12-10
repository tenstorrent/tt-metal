#!/bin/bash
# look924.sh: FastH3 task 924, the look of both seeds (44, then 42), one CPU process at a time through fasth3-cpu.
# Output: /home/smarton/fasth3/data/t924/look/s<seed>/out and /home/smarton/fasth3/private/sol-vae-1210/s<seed>-*.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
rc=0
for seed in ${*:-44 42}; do
    "$T/harness/bin/fasth3-cpu" "$PY" "$T/t924/look924.py" "$seed" || { rc=$?; echo "seed $seed: look924.py exit $rc"; }
done
echo "look924 end rc=$rc"
exit $rc
