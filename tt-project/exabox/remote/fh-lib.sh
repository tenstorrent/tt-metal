# fh-lib.sh: shared settings of FastH3's exabox toolkit (sourced; lives in /data/smarton/fasth3/bin).
# Everything of ours on exabox is under $F. Slurm commands here print a "topology" banner: filter it.
F=${FH_ROOT:-/data/smarton/fasth3}            # FH_ROOT: only for harness/bin/tests/test_fh_yield.py
FH_PART=bh_wan_machines                      # the user's partition; others only through FH_FALLBACK, never bh_sc36_2
# our nodes (EXABOX.md node table), at most FH_MAX_JOBS (4) at a time: the two original ones, then the staged ones
# (charter Resources, 05:04 PST 11-27), added one at a time. A staged node is part of "auto" only once
# $F/nodes/<node>.ok exists: first the seconds-long pre-check without device use (jobs/node-check.sh, a job named
# stage-check*) writes $F/nodes/<node>.fit when the node has free hugepages, then t800's stage job writes .ok
# after it ended rc 0 there with the node still healthy. A node that fails either stays out until a later
# pre-check passes: bh-glx-120-a09u02 had no free hugepages at 04:59 PST 11-27 (jobs 240694, 240759, 240766).
# Take a node out again (it drained, or a job hung on it): rm $F/nodes/<node>.ok
FH_NODES="bh-glx-120-a07u08 bh-glx-120-a07u02"
# bh-glx-120-b05u08 and bh-glx-120-b04u08 (bh_wan_machines, idle at 09:42 PST 11-27): listed by task #849, each used
# only once tt-project/t849/stage.sh cleared it (.ok), like the others.
# 09:49 PST: both had no free hugepages (jobs 241723, 241727: HugePages_Total 1412, Free 0, two hours after a
# reboot; bh-glx-120-a06u08 has 4236 with 2824 free), so they stay out until a later pre-check passes.
# Staged nodes of other partitions come last (charter: the user's bh_wan_machines nodes first, then Blackhole
# galaxies in other partitions, never bh_sc36_2); FH_STAGED_PART names the partition of each, "node:partition".
# 09:56 PST: bh-glx-110-a08u14 and bh-glx-110-c04u02 failed the pre-check the same way (jobs 241746, 241747). 1412
# hugepages with none free is what the cluster sets up on a node; only root changes it. All four stay out.
# 16:30 PST 11-27, task #878: the idle Blackhole galaxy nodes of other partitions that #849 did not test are listed
# below (bh_110a_sc16, bh_sc36_6, bh_sc5_B2B9_D12, bh_sc36_5; never bh_sc36_2), so that tt-project/t878/stage.sh can run
# the pre-check on each, one at a time. Listing changes no job: a staged node takes the pre-check only, then its stage
# job once the pre-check passed (.fit), and everything else only once cleared (.ok). bh-glx-110-a09u08 is also a
# fallback node (below): it now takes our jobs only once cleared, like every node beyond the first two.
# 18:25 PST 11-27, task #878: five more nodes idle now and not tested before (bh-glx-120-b05u02 is in bh_wan_machines).
# 13:45 PST 12-07, task #1451: bh-glx-110-a09u20 (bh_110a_sc16, also a fallback node below) is staged like
# bh-glx-110-a09u08: no job of ours ran on it before, so it takes a stage job once its pre-check passed and
# everything else once cleared (charter: a node beyond the first two is added one at a time).
FH_STAGED="bh-glx-120-a09u08 bh-glx-120-a06u08 bh-glx-120-a09u02 bh-glx-120-b05u08 bh-glx-120-b04u08 bh-glx-110-a08u14 bh-glx-110-c04u02 bh-glx-110-a09u08 bh-glx-110-a08u20 bh-glx-110-a07u08 bh-glx-110-a02u14 bh-glx-120-b09u08 bh-glx-110-c02u08 bh-glx-110-c03u02 bh-glx-110-c03u08 bh-glx-110-c02u02 bh-glx-110-c04u08 bh-glx-110-c05u02 bh-glx-110-c05u08 bh-glx-110-c07u02 bh-glx-110-c09u08 bh-glx-110-c01u20 bh-glx-110-c07u08 bh-glx-110-c07u14 bh-glx-110-c07u20 bh-glx-120-b05u02 bh-glx-120-b09u02 bh-glx-110-c01u08 bh-glx-110-c09u20 bh-glx-110-c10u20 bh-glx-110-a09u20"
FH_STAGED_PART="bh-glx-110-a08u14:bh_110a_sc16 bh-glx-110-c04u02:bh_sc36_5 bh-glx-110-a09u08:bh_110a_sc16 bh-glx-110-a08u20:bh_110a_sc16 bh-glx-110-a07u08:bh_110a_sc16 bh-glx-110-a02u14:bh_sc36_6 bh-glx-120-b09u08:bh_sc5_B2B9_D12 bh-glx-110-c02u08:bh_sc36_5 bh-glx-110-c03u02:bh_sc36_5 bh-glx-110-c03u08:bh_sc36_5 bh-glx-110-c02u02:bh_sc36_5 bh-glx-110-c04u08:bh_sc36_5 bh-glx-110-c05u02:bh_sc36_5 bh-glx-110-c05u08:bh_sc36_5 bh-glx-110-c07u02:bh_sc36_5 bh-glx-110-c09u08:bh_sc36_5 bh-glx-110-c01u20:bh_sc36_5 bh-glx-110-c07u08:bh_sc36_5 bh-glx-110-c07u14:bh_sc36_5 bh-glx-110-c07u20:bh_sc36_5 bh-glx-120-b09u02:bh_sc5_B2B9_D12 bh-glx-110-c01u08:bh_sc36_5 bh-glx-110-c09u20:bh_sc36_5 bh-glx-110-c10u20:bh_sc36_5 bh-glx-110-a09u20:bh_110a_sc16"
# keep-off nodes that the pre-check alone (a job named stage-check*: seconds, no device use) may still run on, so
# that "out until a later pre-check passes" can be tested: fh-job.sbatch counts the chips that read all ones at the
# start of every job. A pass changes nothing by itself: the node leaves FH_KEEP_OFF by an edit here.
FH_RECHECK="bh-glx-120-a07u08"
# nodes that take our CPU-only jobs (scoring: --mode cpu) and no device or build job of ours: a keep-off node whose
# host is fine (coordinator, 10:05 PST 11-27: scoring may run on bh-glx-120-a07u08 while Slurm shows it idle and
# not drained or reserved; job 241787 loaded the scoring environment there at 10:35 PST). A cpu job takes such a
# node first when it is idle or runs a job of ours, so it does not queue behind our device jobs; it counts in
# FH_MAX_JOBS, not in FH_SCORE_NODES. Off again: empty this list, sync, and `submit.sh move` what still pends there.
FH_CPU_ONLY="bh-glx-120-a07u08"
fh_cpu_only() { case " $FH_CPU_ONLY " in *" $1 "*) return 0;; esac; return 1; }
# staged nodes cleared for our CPU-only scoring jobs only (coordinator, 03:30 PST 11-29, task #1016): a scoring job
# opens no device and uses no hugepages, so such a node takes --mode cpu jobs once a seconds-long CPU-only pre-check
# of ours (a job named stage-check*: the scoring environment loads from $F, CPUs, memory) ended clean on it with the
# node healthy after. Device and build jobs still need its stage job's nodes/<node>.ok (free hugepages). Unlike an
# FH_CPU_ONLY node it counts in FH_SCORE_NODES, and every other refusal holds (keep-off, held, drained, fabric
# health). Each node here has a line in harness/bin/fasth3-score-nodes.txt. Off again: take it off this list, sync.
# 11-29 03:40-03:42 PST, task #1016: pre-check jobs 244050, 244051, 244052 (tt-project/t1016/precheck.sh) ended rc 0, each
# node idle after. Left out: bh-glx-120-a09u02 (its last fabric health check 243736 failed).
FH_SCORE_OK="bh-glx-120-a09u08 bh-glx-110-a08u14 bh-glx-110-a02u14"
fh_score_ok() { case " $FH_SCORE_OK " in *" $1 "*) return 0;; esac; return 1; }
# spare: taken like a fallback node, only as our first or second node (none now: bh-glx-120-a06u08 is staged)
FH_SPARE=""
# fallback candidates in other partitions, "node:partition", after the nodes above; one that is not staged is
# taken as our first, second or third node (the third by the coordinator's decision of 13:25 PST 12-07, task
# #1451; the spare stays first or second; the limit of FH_MAX_JOBS nodes stays) (bh_wan_machines first; user msg #1027: no idle-time condition, an idle candidate is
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
fh_part() { local e; for e in $FH_FALLBACK $FH_NAMED $FH_STAGED_PART; do [ "${e%%:*}" != "$1" ] || { echo "${e#*:}"; return; }; done; echo "${2:-$FH_PART}"; }
fh_cands() {  # what "auto" means
  echo $FH_NODES; local e; for e in $FH_STAGED; do [ ! -e $F/nodes/$e.ok ] || echo $e; done
  echo $FH_SPARE; for e in $FH_FALLBACK; do echo "${e%%:*}"; done
}
# A job script with its own root-disk limit (`df --output=pcent / ... -le NN ... exit`) ends in seconds on a node whose
# / is fuller: job 240877 (task 767, limit 88) died rc=5 after 8 s on bh-glx-120-a06u08 (/ at 91%) after a move
# (task #800, 2026-11-27). fh_root_unfit <job.sh> <node> prints why such a job does not fit the node; the node's use
# is the last root_pct= that fh-job.sbatch recorded in $F/nodes/<node>.txt (none recorded: no evidence against it).
fh_root_limit() { [ -f "$1" ] || return 0; sed -n 's/.*df --output=pcent \/ .*-le \([0-9][0-9]*\).*exit.*/\1/p' "$1" | sort -n | head -1; }
fh_root_unfit() {
  local lim pct; lim=$(fh_root_limit "$1"); [ -n "$lim" ] || return 0
  pct=$(grep -o 'root_pct=[0-9][0-9]*' $F/nodes/$2.txt 2>/dev/null | tail -1 | cut -d= -f2)
  [ -z "$pct" ] || [ "$pct" -le "$lim" ] || echo "its / is at ${pct}% and this run's job.sh stops over ${lim}% (drop that check: the wrapper checks disk)"
}
fh_fallback() { local e; for e in $FH_FALLBACK; do [ "${e%%:*}" != "$1" ] || return 0; done; return 1; }  # a fallback candidate
fh_main() { case " $FH_NODES $FH_STAGED " in *" $1 "*) return 0;; esac; return 1; }  # one of our own nodes
# keep every job off these until the data centre repairs them (tray power faults; coordinator update 22:35 PST 11-26)
FH_KEEP_OFF="bh-glx-120-a08u02:DIIM-909 bh-glx-120-b02u02:DIIM-913 bh-glx-120-b02u08:DIIM-963 bh-glx-120-b03u02:DIIM-912 bh-glx-120-a07u08:8of32_chips_read_0xffffffff_no_ticket"
# bh-glx-120-a07u08: 8 of 32 chips read 0xffffffff since 06:34 PST 11-27 (jobs 241308 and 241402 died at device
# open; healthy at 05:19 PST); out until a CPU-only pre-check passes; only the cluster's admins reset its boards
# (coordinator update 07:58 PST 11-27)
# held for others (project Quad's note, coordinator update 23:25 PST 11-26): never ours, whatever Slurm shows
FH_HELD="bh-glx-120-a06u02:lent_to_another_person_for_reboot_tests bh-glx-120-a08u08:another_user's_hold"
FH_MIN_FREE_G=64                             # host memory a job needs available at its start (fh-job.sbatch)
FH_HC_LOGS=/data/ci-provisioner/workflows/hc_dispatch   # the cluster's fabric health logs (read-only for us)
FH_MAX_JOBS=4                                # at most 4 nodes for all of FastH3 (2 until 04:15 PST 11-27)
fh_alloc() { echo "$(date -u +%FT%TZ) $*" >> $F/alloc.log; }
fh_slurm() { "$@" 2>/dev/null | grep -vi topology; }
# Our own jobs in order (task #849): device and build jobs of ordered work first, scoring (cpu jobs, comment
# trees=none) in the gaps. This cluster has no priority to set: every PriorityWeight is 0, so --nice changes
# nothing and jobs asking for one node start in the order of their ids. Instead a pending scoring job is made to
# wait for our pending device and build jobs that ask for the same node, with a Slurm job dependency (afterany:
# it is met however those jobs end, cancelled too). Only our own pending jobs are changed: never another user's
# job, never a running job, and nothing is preempted. A running scoring job still holds its node until it ends (at
# most 30 min), so our scoring jobs use at most FH_SCORE_NODES nodes at a time, and one while a device or build
# job of ours is pending (fh-submit.sh: a further scoring job queues on a node that already has one).
# 03:30 PST 11-29, task #1016 (coordinator): scoring may run on up to 4 nodes at once (2 before), still one while a
# device or build job of this toolkit is pending, and always inside FH_MAX_JOBS.
FH_SCORE_NODES=4
fh_sq() { fh_slurm squeue -h -a -o '%i|%u|%T|%N|%n|%k|%E'; }  # id|user|state|nodes|asked node|comment|dependency
# fh_devpend <node> <queue>: our pending device and build jobs that ask for the node, as "id:id"
fh_devpend() { awk -F'|' -v u="$USER" -v n="$1" '$2 == u && $3 == "PENDING" && $5 == n && $6 != "trees=none" { print $1 }' <<<"$2" | sort -n | paste -sd:; }
# fh_cpu_nodes <queue>: the nodes our scoring jobs run on or ask for
fh_cpu_nodes() { awk -F'|' -v u="$USER" '$2 == u && $6 == "trees=none" { print ($4 != "" ? $4 : $5) }' <<<"$1" | grep . | sort -u | paste -sd' '; }
# fh_cpu_free <node> <queue>: an FH_CPU_ONLY node takes a cpu job only while it is idle or runs a job of ours
# (never behind another user's job there); prints why not
fh_cpu_free() {
  local st; st=$(fh_slurm scontrol show node -o "$1" | grep -oP 'State=\K\S+')
  case $st in ''|*DRAIN*|*DOWN*|*RESERVED*|*MAINT*|*FAIL*|*NOT_RESPONDING*|*FUTURE*|*POWER*|*REBOOT*|*INVAL*|*UNKNOWN*|*BLOCKED*) echo "state ${st:-unknown}"; return;; esac
  [ "${st%%+*}" != IDLE ] || return 0
  awk -F'|' -v u="$USER" -v n="$1" '$2 == u && $3 == "RUNNING" && $4 == n { f = 1 } END { exit !f }' <<<"$2" || echo "a CPU-only node that is not idle (state ${st:-unknown}) and runs no job of ours"
}
# fh_unexclude <jobid> <node>: the cluster's submit filter gives every job an exclude list (some of the partition's
# nodes, less the one the job named). A pending job of ours re-pointed to such a node keeps "BadConstraints" until
# the node is off its own exclude list (job 241787, 10:34 PST 11-27): take it off, as a submit naming it would.
fh_unexclude() {
  local ex new; ex=$(fh_slurm scontrol show job "$1" | grep -oP 'ExcNodeList=\K\S+')
  case ",$(fh_slurm scontrol show hostnames "${ex:-none}" | paste -sd,)," in *",$2,"*) ;; *) return 0;; esac
  new=$(fh_slurm scontrol show hostnames "$ex" | grep -vx "$2" | paste -sd,)
  scontrol update JobId=$1 ExcNodeList=$new 2>&1 | grep -vi topology
}
# fh_yield <node>: every pending scoring job of ours on the node waits for exactly our pending device and build
# jobs there (none left, or they moved away: the dependency is dropped). Run after each submit and move.
fh_yield() {
  local q want id dep have; q=$(fh_sq); want=$(fh_devpend "$1" "$q")
  while IFS='|' read -r id dep; do
    [ -n "$id" ] || continue
    have=$(grep -oE 'after[a-z]*(:[0-9]+)+' <<<"$dep" | grep -oE '[0-9]+' | sort -n | paste -sd:)
    [ "$have" != "$want" ] || continue
    scontrol update JobId=$id Dependency=${want:+afterany:$want} 2>&1 | grep -vi topology
    fh_alloc "yield job=$id node=$1 after=${want:-none} reason=our_scoring_job_waits_for_our_pending_device_jobs_on_its_node"
  done < <(awk -F'|' -v u="$USER" -v n="$1" '$2 == u && $3 == "PENDING" && $5 == n && $6 == "trees=none" { print $1 "|" $7 }' <<<"$q")
}
FH_SYSFS=${FH_SYSFS:-/sys/class/tenstorrent}  # the driver's per-chip files (exabox/test_allones.sh points it at a copy)
# chip clocks as found, read-only from the driver's sysfs files: "<count>x<MHz> ..."
fh_aiclk() { cat $FH_SYSFS/tenstorrent\!*/tt_aiclk 2>/dev/null | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'; }
# how many chips read all ones (0xffffffff) as their clock, id or firmware version. Such a chip is still in
# /dev/tenstorrent and on the bus, so the 32-chip checks pass, but a device job dies at device open ("Read
# 0xffffffff over PCIe ID <n>: the board should be reset"). Only the cluster's admins reset a board.
fh_allones() {
  grep -lixE '(0x)?(4294967295|f{8}|f{16}|255\.255\.255\.255)' $FH_SYSFS/tenstorrent\!*/tt_aiclk $FH_SYSFS/tenstorrent\!*/tt_asic_id \
    $FH_SYSFS/tenstorrent\!*/tt_fw_bundle_ver 2>/dev/null | sed 's|/[^/]*$||' | sort -u | grep -c .
}
# the state of a tree that a build depends on (index entries of built sources; python, docs and models/ left out)
fh_build_key() { git -C "$1" ls-files -s | grep -vE '\.(py|md|ipynb|rst|png|jpg)$' | grep -vE "	(tt-project|models|docs|\.github)/" | sha1sum | cut -d' ' -f1; }
