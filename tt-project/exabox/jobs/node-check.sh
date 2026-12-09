#!/bin/bash
# node-check.sh: seconds-long pre-check of a node before FastH3's first device job there, with no device use.
# The wrapper (fh-job.sbatch, device mode) reads every chip and the host memory before this script runs: under 32
# chips, a chip that reads 0xffffffff or a chip whose clock does not read ends the job with exit 30, too little host memory with exit 32, each with a
# line in nodes/<node>.bad (fh-submit.sh then skips the node for 12 h). So reaching this script in device mode is the pass.
# Free hugepages are no longer a condition (coordinator, 17:40 PST 12-07, task 1451): a node without them uploads
# weights on the slow per-tensor path (bh-glx-120-a09u02, job 240694: "pin staging: no free hugepages for a 1024 MiB
# ring", transformer load 262 s), so seconds measured there are told as that node's. The count is kept in the .fit line.
# Submit:
#   tt-project/exabox/submit.sh <worktree> tt-project/exabox/jobs/node-check.sh --node <node> --time 2 --name stage-check-<node>
# Exit 0 = fit: writes nodes/<node>.fit, which lets our stage job onto the node (fh-submit.sh).
# Exit 34 = not run in device mode (the chips were not read): no file is written.
n=$(hostname -s); grep -i huge /proc/meminfo; free -g | sed -n 1,2p; uptime
mib=$(awk '/^HugePages_Free/ {f = $2} /^Hugepagesize/ {s = $2} END {print int(f * s / 1024)}' /proc/meminfo)
chips=$(ls /dev/tenstorrent 2>/dev/null | wc -l); memg=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
echo "[node-check] $n: $mib MiB of hugepages free, $chips chips, $memg G of host memory available"
[ "$FH_MODE" = device ] || { echo "NODE_CHECK=not-run (mode '$FH_MODE': the wrapper reads the chips in device mode only)"; exit 34; }
N=${FH_BIN%/bin}/nodes
# the wrapper's own count again, so the .fit line says how many chips answered (never written with under 32)
reads=$(. $FH_BIN/fh-lib.sh 2>/dev/null; fh_reads 2>/dev/null)
[ "${reads:-0}" -ge 32 ] || { echo "NODE_CHECK=unfit (only ${reads:-0} of $chips chips answer a clock read)"; exit 30; }
echo "$(date -u +%FT%TZ) job=$SLURM_JOB_ID chips=$chips, $reads answer a clock read, none reads 0xffffffff, mem_available_g=$memg hugepages_free_mib=$mib" > $N/$n.fit
echo "NODE_CHECK=fit"; exit 0
