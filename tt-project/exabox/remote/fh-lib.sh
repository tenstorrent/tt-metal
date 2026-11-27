# fh-lib.sh: shared settings of FastH3's exabox toolkit (sourced; lives in /data/smarton/fasth3/bin).
# Everything of ours on exabox is under $F. Slurm commands here print a "topology" banner: filter it.
F=/data/smarton/fasth3
FH_PART=bh_wan_machines                      # the user's partition; others only through FH_FALLBACK, never bh_sc36_2
# our nodes (EXABOX.md node table), at most FH_MAX_JOBS (4) at a time: the two original ones, then the staged ones
# (charter Resources, 05:04 PST 11-27), added one at a time. A staged node is part of "auto" only once
# $F/nodes/<node>.ok exists: first the seconds-long pre-check without device use (jobs/node-check.sh, a job named
# stage-check*) writes $F/nodes/<node>.fit when the node has free hugepages, then t800's stage job writes .ok
# after it ended rc 0 there with the node still healthy. A node that fails either stays out until a later
# pre-check passes: bh-glx-120-a09u02 had no free hugepages at 04:59 PST 11-27 (jobs 240694, 240759, 240766).
# Take a node out again (it drained, or a job hung on it): rm $F/nodes/<node>.ok
FH_NODES="bh-glx-120-a07u08 bh-glx-120-a07u02"
FH_STAGED="bh-glx-120-a09u08 bh-glx-120-a06u08 bh-glx-120-a09u02"
# spare: taken like a fallback node, only as our first or second node (none now: bh-glx-120-a06u08 is staged)
FH_SPARE=""
# fallback candidates in other partitions, "node:partition", after the nodes above and, like the spare, only as
# our first or second node (bh_wan_machines first; user msg #1027: no idle-time condition, an idle candidate is
# taken first, else the job queues on the least busy one).
# bh_110a_quad9: last cluster health check 32/32 PASS (11-07/08); bh_110a_sc16: health check PASS 32/32 at
# 22:30 PST 11-26. Not bh-glx-110-a01u14 (bh_sc36_6): another user's bring-up jobs run on it every few hours.
# Not bh-glx-110-a06u08 (bh_sc36_6) since 23:42 PST 11-26: our job 239948 hung in the weight upload and was
# killed by its time limit; chip 18 then failed to start (job 239960: "failed to initialize FW! Try resetting
# the board"). It needs a board reset, which only the cluster's admins do. Never bh_sc36_2.
FH_FALLBACK="bh-glx-110-a10u02:bh_110a_quad9 bh-glx-110-a10u08:bh_110a_quad9 bh-glx-110-a10u14:bh_110a_quad9 bh-glx-110-a10u20:bh_110a_quad9 bh-glx-110-a09u08:bh_110a_sc16 bh-glx-110-a09u20:bh_110a_sc16"
# fh_part <node> [<default>]: the partition a node is taken through
# never picked by "auto"; may be named with --node, "node:partition" (our repair job: jobs/repair-node.sh)
FH_NAMED="bh-glx-110-a06u08:bh_sc36_6"
fh_part() { local e; for e in $FH_FALLBACK $FH_NAMED; do [ "${e%%:*}" != "$1" ] || { echo "${e#*:}"; return; }; done; echo "${2:-$FH_PART}"; }
fh_cands() {  # what "auto" means
  echo $FH_NODES; local e; for e in $FH_STAGED; do [ ! -e $F/nodes/$e.ok ] || echo $e; done
  echo $FH_SPARE; for e in $FH_FALLBACK; do echo "${e%%:*}"; done
}
fh_main() { case " $FH_NODES $FH_STAGED " in *" $1 "*) return 0;; esac; return 1; }  # one of our own nodes
# keep every job off these until the data centre repairs them (tray power faults; coordinator update 22:35 PST 11-26)
FH_KEEP_OFF="bh-glx-120-a08u02:DIIM-909 bh-glx-120-b02u02:DIIM-913 bh-glx-120-b02u08:DIIM-963 bh-glx-120-b03u02:DIIM-912"
# held for others (project Quad's note, coordinator update 23:25 PST 11-26): never ours, whatever Slurm shows
FH_HELD="bh-glx-120-a06u02:lent_to_another_person_for_reboot_tests bh-glx-120-a08u08:another_user's_hold"
FH_MIN_FREE_G=64                             # host memory a job needs available at its start (fh-job.sbatch)
FH_HC_LOGS=/data/ci-provisioner/workflows/hc_dispatch   # the cluster's fabric health logs (read-only for us)
FH_MAX_JOBS=4                                # at most 4 nodes for all of FastH3 (2 until 04:15 PST 11-27)
fh_alloc() { echo "$(date -u +%FT%TZ) $*" >> $F/alloc.log; }
fh_slurm() { "$@" 2>/dev/null | grep -vi topology; }
# chip clocks as found, read-only from the driver's sysfs files: "<count>x<MHz> ..."
fh_aiclk() { cat /sys/class/tenstorrent/tenstorrent\!*/tt_aiclk 2>/dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
# the state of a tree that a build depends on (index entries of built sources; python, docs and models/ left out)
fh_build_key() { git -C "$1" ls-files -s | grep -vE '\.(py|md|ipynb|rst|png|jpg)$' | grep -vE "	(tt-project|models|docs|\.github)/" | sha1sum | cut -d' ' -f1; }
