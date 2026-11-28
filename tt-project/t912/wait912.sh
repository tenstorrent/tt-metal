#!/bin/bash
# wait912.sh <run>: wait for the exabox run to end (one status read a minute, at most 25), then finish912.sh.
# Run detached: ttp detach --step none --idle-ok "waits on an exabox Slurm job" wait912 -- tt-project/t912/wait912.sh <run>
RUN=${1:?usage: wait912.sh <run>}
cd /home/smarton/fasth3/tt-metal || exit 2
for _ in $(seq 25); do
  timeout 100 tt-project/exabox/submit.sh status "$RUN" > /dev/null 2>&1 && exec tt-project/t912/finish912.sh "$RUN"
  sleep 60
done
echo "[wait912] $RUN not ended after 25 status reads"; exit 1
