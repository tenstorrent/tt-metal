#!/bin/bash
# t1424 (blx04, detached, once): copies the two packed trees and the batch scripts to exabox over FastH3's one shared
# connection (one rsync, resumable with --partial; no retry loop), then submits the one pending pre-check batch
# (exa-sub1424.sh on the login node). Writes exa.sub (the submit's lines) and exa.job (the Slurm job id) beside it.
set -u; R=/home/smarton/fasth3/tt-metal; D=$R/tt-project/t1424; X=/home/smarton/fasth3/data/t1424/tmp/exa
C=$R/tt-project/harness/bin/fasth3-exabox-conn
$C up || { echo "exabox connection down"; exit 75; }
timeout 1400 rsync -a --partial --inplace --info=stats1 -e "ssh $($C opts)" $X/root/ exabox-login:/data/smarton/fasth3/t1424/
rc=$?; [ $rc = 0 ] || { echo "rsync rc=$rc (a rerun resumes)"; exit 1; }
out=$(timeout 120 $C ssh bash /data/smarton/fasth3/t1424/exa-sub1424.sh 2>&1 | tail -3); echo "$out"
echo "$out" > $D/exa.sub.tmp && mv $D/exa.sub.tmp $D/exa.sub
j=$(sed -n 's/^\(SUBMITTED\|ALREADY\) \([0-9][0-9]*\).*/\2/p' <<<"$out" | head -1)
if [ -n "$j" ]; then
  echo "$j" > $D/exa.job
  ttp note "t1424 exabox: Slurm job $j (smarton-fasth3-t1424-precheck) pending on bh_wan_machines since $(TZ=America/Los_Angeles date +%H:%M) PST, plain sbatch, no node named, bh-glx-120-b03u02 excluded, 5 min, CPU-only: hugepage pre-check, then the trees 74d30a3909cd and 6796f8d2b3e8 unpacked under /data/smarton/fasth3/t1424. No render is submitted before it ends clean." || true
else
  ttp note "t1424 exabox: Slurm did not take the pre-check batch on bh_wan_machines ($(head -c 200 <<<"$out")); no job of this task is on exabox; the wait probe watches the partition instead." || true
  exit 2
fi
