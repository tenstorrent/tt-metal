# fh-lib.sh: shared settings of FastH3's exabox toolkit (sourced; lives in /data/smarton/fasth3/bin).
# Everything of ours on exabox is under $F. Slurm commands here print a "topology" banner: filter it.
F=${FH_ROOT:-/data/smarton/fasth3}            # FH_ROOT: only for harness/bin/tests/test_fh_yield.py
FH_PART=bh_wan_machines                      # the user's partition: the only one FastH3 submits to (fh_guard below)
# FastH3 uses exabox only through bh_wan_machines (coordinator decision 06:18 PST 12-08, task #1516, after jobs 263449
# and 263726 of task #1451 ran on bh-glx-110-a09u20 in bh_110a_sc16; the user's rule, ttproject message 5742 of
# 2026-12-07: "Exabox: only our DiT nodes, never other partitions or other teams' idle nodes."). The fallback, staged
# and scoring nodes of other partitions that this file listed from 11-26 to 12-07 are withdrawn; no row from them counts.
# FH_OURS: the only nodes FastH3 may use: the eight b-row nodes of bh_wan_machines. The a-hosts
# bh-glx-120-a0{6,7,8,9}u{02,08} are in bh_rev_c_sp4_A2A9 since 12-08 (all drained): only the coordinator adds them here.
FH_OURS="bh-glx-120-b02u02 bh-glx-120-b02u08 bh-glx-120-b03u02 bh-glx-120-b03u08 bh-glx-120-b04u02 bh-glx-120-b04u08 bh-glx-120-b05u02 bh-glx-120-b05u08"
# the partition's node list as sinfo gives it now (fh-submit.sh reads it once into FH_WAN_LIST)
fh_wan_nodes() { fh_slurm sinfo -h -p $FH_PART -N -o %N | sort -u; }
# fh_guard <partition> [<node>]: one line and return 75 unless the partition is bh_wan_machines and the node, if one
# is given, is one of FH_OURS and in that partition's sinfo node list. fh-submit.sh calls it before every sbatch,
# fh-move.sh before every `scontrol update`; the local submit.sh and fasth3-score-exabox refuse the same before any ssh.
fh_guard() {
  [ "$1" = "$FH_PART" ] || { echo "[fh-guard] refused: partition $1: FastH3 uses exabox only through $FH_PART (task #1516)"; return 75; }
  [ -n "${2:-}" ] || return 0
  case " $FH_OURS " in *" $2 "*) ;; *) echo "[fh-guard] refused: node $2 is not one of FastH3's nodes of $FH_PART ($FH_OURS) (task #1516)"; return 75;; esac
  local l=${FH_WAN_LIST:-}; [ -n "$l" ] || l=$(fh_wan_nodes)
  [ -n "$l" ] || { echo "[fh-guard] refused: sinfo gave no node list for $FH_PART, so node $2 cannot be checked"; return 75; }
  grep -qx "$2" <<<"$l" || { echo "[fh-guard] refused: node $2 is not in partition $FH_PART now (sinfo lists: $(paste -sd' ' <<<"$l"))"; return 75; }
}
# our nodes (EXABOX.md node table), at most FH_MAX_JOBS (4) at a time. FH_NODES are part of "auto" as they are (none
# now: bh-glx-120-a07u08 and bh-glx-120-a07u02 left the partition); a staged node (FH_STAGED) is part of "auto" only
# once $F/nodes/<node>.ok exists: first the seconds-long pre-check without device use (jobs/node-check.sh, a job named
# stage-check*) writes $F/nodes/<node>.fit when every chip reads and the host memory is fine, then a stage job writes
# .ok after it ended rc 0 there with the node still healthy (charter Resources: a node is added one at a time). A node
# that fails either stays out until a later pre-check passes.
# Take a node out again (it drained, or a job hung on it): rm $F/nodes/<node>.ok
# 12-07 evening, task #1451: the pre-checks on bh-glx-120-b05u08 (job 263043) and bh-glx-120-b04u08 (job 263087) each
# found 8 of 33 chips reading 0xffffffff, so neither has a .fit.
FH_NODES=""
FH_STAGED="$FH_OURS"
FH_STAGED_PART=""                            # was: the partition of each staged node of another partition; none now
# keep-off nodes that the pre-check alone (a job named stage-check*: seconds, no device use) may still run on, so
# that "out until a later pre-check passes" can be tested: fh-job.sbatch counts the chips that read all ones at the
# start of every job. A pass changes nothing by itself: the node leaves FH_KEEP_OFF by an edit here.
FH_RECHECK=""
# nodes that take our CPU-only jobs (scoring: --mode cpu) and no device or build job of ours: a keep-off node whose
# host is fine. A cpu job takes such a node first when it is idle or runs a job of ours, so it does not queue behind
# our device jobs; it counts in FH_MAX_JOBS, not in FH_SCORE_NODES. None now (it was bh-glx-120-a07u08, which left
# the partition). Only a node of FH_OURS may be listed.
FH_CPU_ONLY=""
fh_cpu_only() { case " $FH_CPU_ONLY " in *" $1 "*) return 0;; esac; return 1; }
# staged nodes cleared for our CPU-only scoring jobs only (coordinator, 03:30 PST 11-29, task #1016): such a node
# takes --mode cpu jobs once a seconds-long CPU-only pre-check of ours ended clean on it with the node healthy after.
# Device and build jobs still need its stage job's nodes/<node>.ok. Unlike an FH_CPU_ONLY node it counts in
# FH_SCORE_NODES, and every other refusal holds (keep-off, held, drained, fabric health). Each node here has a line
# in harness/bin/fasth3-score-nodes.txt. None now: all three were nodes of other partitions. Only a node of FH_OURS
# may be listed.
FH_SCORE_OK=""
fh_score_ok() { case " $FH_SCORE_OK " in *" $1 "*) return 0;; esac; return 1; }
# spare, fallback and named nodes: none. They were nodes of other partitions ("node:partition"), which FastH3 no
# longer uses; the names stay so that fh-submit.sh and fh-move.sh read empty lists.
FH_SPARE=""
FH_FALLBACK=""
FH_NAMED=""
# fh_part <node>: the partition a node is taken through: always bh_wan_machines
fh_part() { echo $FH_PART; }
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
# Never preempt (charter's exabox rule; task #1516, coordinator's update of 12-08): bh_wan_machines outranks other
# partitions on its nodes, so a plain submit of ours can cancel another user's running job there (12-08:
# `sbatch --test-only` answered "Preempts: 263967" for a one-node request). So before every sbatch of ours, and before
# a pending job of ours is re-pointed, Slurm is asked with `sbatch --test-only` for the same request.
# fh_preempts: reads that answer on stdin and prints one line: "ok" when Slurm names a start time and no job it
# would preempt; "preempts <id> <id>..." when it names some; else "error <the answer>" (also for a Preempts line
# with no job id in it: an answer that cannot be read counts as not safe).
fh_preempts() {
  local a ids; a=$(grep -vi topology)
  if grep -qi 'preempt' <<<"$a"; then
    ids=$(grep -i 'preempt' <<<"$a" | sed 's/^.*[Pp][Rr][Ee][Ee][Mm][Pp][Tt][A-Za-z]*[: ]*//' | grep -oE '[0-9]+(_[0-9]+)?' | awk '!s[$0]++' | paste -sd' ')
    [ -n "$ids" ] && echo "preempts $ids" || echo "error $(tr -s ' \n\t' ' ' <<<"$a" | cut -c1-300)"
  elif grep -qE 'Job [0-9]+ to start at ' <<<"$a"; then echo ok
  else echo "error $(tr -s ' \n\t' ' ' <<<"${a:-no answer}" | cut -c1-300)"; fi
}
# fh_no_preempt <what> <the sbatch options and script of the request>: 0 when the answer is "ok". Else one
# "[fh-guard] refused" line and return 75: it names the job ids the request would preempt, or says that Slurm gave
# no start time. No option, setting or variable turns this check off.
fh_no_preempt() {
  local what=$1 v; shift
  v=$(sbatch --test-only "$@" 2>&1 | fh_preempts)
  case $v in ok) return 0;;
    "preempts "*) echo "[fh-guard] refused: $what would preempt job(s) ${v#preempts } (the answer of sbatch --test-only): FastH3 never preempts (task #1516)"; return 75;;
    *) echo "[fh-guard] refused: $what: sbatch --test-only named no start time, so it is not known to preempt nobody (${v#error })"; return 75;; esac
}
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
# how many chips answer: the clock file reads as a positive number that is not all ones. A chip whose file is
# missing, empty or unreadable does not count: on bh-glx-120-b05u08 (12-09, jobs 266829 and 266835) all 33 entries
# were in /dev/tenstorrent, every clock and firmware read came back empty, so fh_allones counted none and the
# pre-check passed, and the device job died at device open ("Query mappings failed on device 0: No such device").
fh_reads() {
  local f v n=0
  for f in $FH_SYSFS/tenstorrent\!*/tt_aiclk; do
    v=$(cat "$f" 2>/dev/null | tr -d '[:space:]')
    case $v in ''|*[!0-9]*|4294967295) continue ;; esac
    [ "$v" -gt 0 ] 2>/dev/null && n=$((n + 1))
  done
  echo $n
}
# the state of a tree that a build depends on (index entries of built sources; python, docs and models/ left out)
fh_build_key() { git -C "$1" ls-files -s | grep -vE '\.(py|md|ipynb|rst|png|jpg)$' | grep -vE "	(tt-project|models|docs|\.github)/" | sha1sum | cut -d' ' -f1; }
