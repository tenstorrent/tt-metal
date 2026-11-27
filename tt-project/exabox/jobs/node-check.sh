#!/bin/bash
# node-check.sh: seconds-long pre-check of a node before FastH3's first device job there, with no device use.
# A node without free hugepages uploads weights on the slow per-tensor path (bh-glx-120-a09u02, job 240694:
# "pin staging: no free hugepages for a 1024 MiB ring", transformer load 262 s) and is not used. Submit:
#   tt-project/exabox/submit.sh <worktree> tt-project/exabox/jobs/node-check.sh --node <node> --time 2 --name stage-check-<node>
# Exit 0 = fit: writes nodes/<node>.fit, which lets our stage job onto the node (fh-submit.sh).
# Exit 33 = not fit: removes that file and adds a line to nodes/<node>.bad (the wrapper skips the node for 12 h).
n=$(hostname -s); grep -i huge /proc/meminfo; free -g | sed -n 1,2p; uptime
mib=$(awk '/^HugePages_Free/ {f = $2} /^Hugepagesize/ {s = $2} END {print int(f * s / 1024)}' /proc/meminfo)
echo "[node-check] $n: $mib MiB of hugepages free, $(ls /dev/tenstorrent 2>/dev/null | wc -l) chips"
N=${FH_BIN%/bin}/nodes
[ "$mib" -lt 1024 ] || { echo "$(date -u +%FT%TZ) job=$SLURM_JOB_ID $mib MiB of hugepages free" > $N/$n.fit; echo "NODE_CHECK=fit"; exit 0; }
rm -f $N/$n.fit
echo "$(date -u +%FT%TZ) job=$SLURM_JOB_ID only $mib MiB of hugepages free (the weights' pin ring needs 1024)" >> $N/$n.bad
echo "NODE_CHECK=unfit"; exit 33
