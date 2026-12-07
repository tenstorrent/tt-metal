#!/bin/bash
# t1424 (runs on the exabox login node, once): one pending CPU-only batch on bh_wan_machines with plain sbatch, no node
# named, bh-glx-120-b03u02 excluded, 5 minutes, no qos, priority or preempt option. Prints "SUBMITTED <job>" or Slurm's refusal.
set -u; F=/data/smarton/fasth3; T=$F/t1424
old=$(squeue -h -u "$USER" -n smarton-fasth3-t1424-precheck -o %i 2>/dev/null | head -1)
[ -z "$old" ] || { echo "ALREADY $old"; squeue -h -j $old -o '%i %T %N %R'; exit 0; }
j=$(sbatch --parsable -p bh_wan_machines -N 1 --exclusive --exclude=bh-glx-120-b03u02 --time=5 -J smarton-fasth3-t1424-precheck \
  --comment "t1424 CPU-only pre-check and tree staging, no device use" -o $T/slurm-%j.out $T/exa-pre1424.sbatch 2>&1 | grep -vi topology | tail -1)
case $j in ''|*[!0-9]*) echo "REFUSED: $j"; exit 2;; esac
echo "$(date -u +%FT%TZ) submit job=$j part=bh_wan_machines node=any(-b03u02) min=5 mode=cpu name=t1424-precheck purpose=t1424 pre-check and tree staging" >> $F/alloc.log
echo "SUBMITTED $j"; squeue -h -j $j -o '%i %T %N %R'
