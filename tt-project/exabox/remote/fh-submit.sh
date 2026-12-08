#!/bin/bash
# fh-submit.sh (exabox login node): the only way FastH3 takes an exabox node. One self-ending sbatch job on one
# whole node, queued at once with plain sbatch: Slurm decides when it starts. There is no idle-time condition
# (user msg #1027: "don't ever wait. queue tests right away"). The rules re-checked right before the submit:
#   - our queued and running jobs use at most FH_MAX_JOBS (4) different nodes, counted for the whole account:
#     a fifth node is never asked for; a further job queues on one already in use. The third and fourth are
#     the staged nodes (FH_STAGED), each only once cleared ($F/nodes/<node>.ok, written after its stage job, a
#     job named stage*, ended rc 0)
#   - "auto" sends a job to whichever of these nodes is free: an idle node first, else the one with the fewest
#     jobs on it. One job runs on one node (both arms of an A/B go in one batched job), and a repeat after exit
#     75 goes back to the node its run started on (FH_STICK) while that node takes jobs
#   - only partition bh_wan_machines, and only a node that is one of FH_OURS and in that partition's sinfo node
#     list (fh_guard in fh-lib.sh; task #1516): anything else ends with one "[fh-guard] refused" line and exit 75,
#     before any sbatch. --part exists only to be refused; --guard runs this check alone
#   - the node takes jobs: not drained, down, reserved, in maintenance or failing. A node that runs another
#     user's job of this partition is fine: our job waits in Slurm's queue behind it (no qos or priority option).
#   - never preempt (charter; task #1516): bh_wan_machines outranks other partitions on its nodes, so right before
#     the sbatch Slurm is asked with `sbatch --test-only` for the same request (fh_no_preempt in fh-lib.sh). An
#     answer that names jobs it would preempt, or no start time, ends the call with one "[fh-guard] refused" line
#     (the job ids in it) and exit 75; nothing is submitted. No option overrides it.
#   - among our own jobs scoring yields (fh-lib.sh, fh_yield): a pending cpu job waits for our pending device and
#     build jobs on its node by a job dependency, and our cpu jobs use at most FH_SCORE_NODES (4) nodes, one while
#     a device or build job of ours is pending. Only our own pending jobs are ever changed.
#   - a device job gets 10 min unless asked and at most 30, a build job (no device use) at most 30 min; never 20 min
#   - the cluster's last fabric health check of the node (ci-provisioner's fabric-health-<node> job) passed
#     and its log shows 32 chips on the bus and 32 bound; the node is not on the keep-off list (FH_KEEP_OFF)
#     and not held for others (FH_HELD); no job of ours found it unfit (under 32 chips, a chip reading 0xffffffff, too little memory:
#     $F/nodes/<node>.bad) in the last 12 h; an idle node no job of ours has run on has FH_MIN_FREE_G free
# A node that fails the cluster's own prolog health check is drained by the cluster when our job starts on it
# (job 239740 on bh-glx-120-a08u02, 2026-11-27) and the job goes back to pending: the run's driver (fh-run.sh)
# then cancels our job and writes the node to $F/bad-nodes.log. Only the cluster's admins resume such a node.
#   - a cpu job (scoring: harness/bin/fasth3-score --exabox) runs $DIR/job.sh on the node's CPUs: no device use,
#     no tree, 10 min unless asked and at most 30. It takes the whole node like every job here (--exclusive), so it
#     never runs beside a timed device job. No --cpus-per-task or --mem: this cluster's nodes are configured as
#     cpu=1,mem=1M and it refuses both ("Requested node configuration is not available", sbatch --test-only 11-27)
# usage: fh-submit.sh --mode build|device|cpu --dir <job dir> --trees A[,B] [--node N|auto] [--time MIN] [--name S]
#                     [--part P] [--prewarm] [--purpose "text"] [--ref-render]     (--trees: not for a cpu job)
#        fh-submit.sh --check --mode device [--node N,N|auto]     read-only: which candidates take a job now
#        fh-submit.sh --guard [--node N,N|auto] [--part P]        read-only: the partition and node rule alone
# prints "job=<id> node=<node>" as soon as the job is queued; exit 3 = our jobs already use 4 other nodes,
# 4 = no usable node, 5 = bad call, 2 = sbatch failed, 75 = a partition or node that is not ours, or the job would preempt (one line). Every submit, cancel and end is a line in $F/alloc.log.
set -o pipefail
. "$(dirname "$(readlink -f "$0")")/fh-lib.sh"
CHECK=0; MODE=; DIR=; TREES=; NODE=auto; MIN=; NAME=job; PART=$FH_PART; PREWARM=0; PURPOSE=; REF=0; GUARD=0
while [ $# -gt 0 ]; do case $1 in
  --mode) MODE=$2; shift 2;; --dir) DIR=$2; shift 2;; --trees) TREES=$2; shift 2;; --node) NODE=$2; shift 2;;
  --time) MIN=$2; shift 2;; --name) NAME=$2; shift 2;; --part) PART=$2; shift 2;; --prewarm) PREWARM=1; shift;;
  --purpose) PURPOSE=$2; shift 2;; --check) CHECK=1; shift;; --ref-render) REF=1; shift;; --guard) GUARD=1; shift;;
  *) echo "[fh-submit] unknown option $1"; exit 5;; esac; done
# FastH3 uses exabox only through bh_wan_machines (task #1516): any other partition, and any named node that is not
# one of FH_OURS and in that partition's sinfo node list, ends here with one line and exit 75, before any sbatch
FH_WAN_LIST=$(fh_wan_nodes)
fh_guard "$PART" || exit 75
for n in ${NODE//,/ }; do [ "$n" = auto ] || fh_guard "$PART" "$n" || exit 75; done
[ $GUARD = 0 ] || { echo "[fh-guard] ok: partition $PART, node(s) $NODE"; exit 0; }
# device jobs: 10 min unless asked, at most 30 (coordinator decision 04:55 PST 11-27, charter Resources); never 20
# for any job (R-378b, user msg #945: no 1200 s setting); builds at most 30
case $MODE in device) MAX=30; MIN=${MIN:-10};; build) MAX=30; MIN=${MIN:-30};; cpu) MAX=30; MIN=${MIN:-10}; TREES=${TREES:-none};;
  *) echo "[fh-submit] --mode build|device|cpu"; exit 5;; esac
# --ref-render (cpu jobs only): a CPU-only reference render of the authors' code may last up to 480 min per clip, its
# state saved after each forward, on at most 2 of the nodes (charter Resources, FastH3's own setting of 23:35 PST
# 12-06, tasks #1417 and #1420); its job name starts with ref-, which is how the 2 nodes are counted
if [ $REF = 1 ]; then [ "$MODE" = cpu ] || { echo "[fh-submit] --ref-render is for a cpu job"; exit 5; }; MAX=480; NAME=ref-${NAME#ref-}; fi
case $MIN in ''|*[!0-9]*) echo "[fh-submit] --time takes whole minutes"; exit 5;; esac
[ "$MIN" -ge 1 ] && [ "$MIN" -le $MAX ] && [ "$MIN" != 20 ] || { echo "[fh-submit] refused: --time $MIN (a $MODE job gets 1-$MAX min, never 20; split a longer run into jobs)"; exit 5; }
[ $CHECK = 1 ] || { [ -d "$DIR" ] && [ -n "$TREES" ]; } || { echo "[fh-submit] need --dir (existing) and --trees"; exit 5; }
case $NAME in *[!A-Za-z0-9._-]*) echo "[fh-submit] bad --name"; exit 5;; esac
[ $CHECK = 1 ] || [ "$MODE" = build ] || [ -f "$DIR/job.sh" ] || { echo "[fh-submit] no $DIR/job.sh"; exit 5; }
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "${avail:-0}" -ge 300 ] || { echo "[fh-submit] /data has only ${avail}G free"; exit 4; }

usable() {  # prints the reason a node cannot take our job; empty = usable (idle, or busy: the job queues)
  local n=$1 info state ours fhc k bus free bad part cpuonly scoreok
  bad=$(fh_guard "$PART" "$n") || { echo "${bad#\[fh-guard\] refused: }"; return; }; bad=
  part=$(fh_part $n $PART)
  if [ $MODE = cpu ] && fh_cpu_only $n; then cpuonly=1; else cpuonly=; fi  # a cpu job on an FH_CPU_ONLY node: no device use
  if [ $MODE = cpu ] && fh_score_ok $n; then scoreok=1; else scoreok=; fi  # a cpu job on a staged node cleared for scoring only
  for k in $FH_KEEP_OFF; do [ "${k%%:*}" != "$n" ] || {
    case "$NAME: $FH_RECHECK " in stage-check*" $n "*) continue;; esac  # the pre-check alone may run on an FH_RECHECK node
    [ -z "$cpuonly" ] || continue
    echo "on the keep-off list (${k#*:}, until the data centre repairs it)"; return; }; done
  for k in $FH_HELD; do [ "${k%%:*}" != "$n" ] || { k=${k#*:}; echo "held for others (${k//_/ })"; return; }; done
  k=$(fh_root_unfit "$DIR/job.sh" $n); [ -z "$k" ] || { echo "$k"; return; }
  case " $FH_STAGED " in *" $n "*)  # a node beyond the first two: the pre-check, then the stage job, then everyone
    [ -e $F/nodes/$n.ok ] || [ -n "$scoreok" ] || case $NAME in
      stage-check*) ;;  # jobs/node-check.sh: seconds, no device use
      stage*) [ -e $F/nodes/$n.fit ] || { echo "staged: no pre-check passed here (no $F/nodes/$n.fit: run jobs/node-check.sh as stage-check-<node> first)"; return; };;
      *) echo "staged: not cleared yet (no $F/nodes/$n.ok: its stage job has not ended rc 0)"; return;;
    esac;;
  esac
  info=$(fh_slurm scontrol show node -o "$n") || true
  [ -n "$info" ] || { echo "unknown to Slurm"; return; }
  state=$(grep -oP 'State=\K\S+' <<<"$info")
  case $state in *DRAIN*|*DOWN*|*RESERVED*|*MAINT*|*FAIL*|*NOT_RESPONDING*|*FUTURE*|*POWER*|*REBOOT*|*INVAL*|*UNKNOWN*|*BLOCKED*) echo "state $state"; return;; esac
  case ${state%%+*} in IDLE|ALLOCATED|MIXED|COMPLETING) ;; *) echo "state $state"; return;; esac
  [ -z "$cpuonly" ] || { k=$(fh_cpu_free $n "$SQ"); [ -z "$k" ] || { echo "$k"; return; }; }
  grep -oP 'Partitions=\K\S+' <<<"$info" | tr , '\n' | grep -qx "$part" || { echo "not in partition $part"; return; }
  case ",$part,$(grep -oP 'Partitions=\K\S+' <<<"$info")" in *,bh_sc36_2*) echo "a bh_sc36_2 node: not ours to use"; return;; esac
  fhc=$(fh_slurm sacct -a -N "$n" -S now-3days -X -n -P -o JobID,JobName,State | awk -F'|' '$2 ~ /^fabric-health/ && $3 != "PENDING"' | tail -1)
  case $fhc in ''|*'|COMPLETED') ;; *) echo "the cluster's last fabric health check of it did not pass ($fhc)"; return;; esac
  bus=$(grep -ohE '[0-9]+ chip\(s\) on the bus, [0-9]+ bound' $FH_HC_LOGS/$n-slurm-${fhc%%|*}.log 2>/dev/null | tail -1)
  case $bus in ''|'32 chip(s) on the bus, 32 bound') ;; *) echo "under 32/32 chips in the cluster's last fabric health check ($bus, job ${fhc%%|*})"; return;; esac
  bad=$(find $F/nodes/$n.bad -mmin -720 2>/dev/null | head -1)
  # a repair job of ours (jobs/repair-node.sh) and the pre-check (stage-check*) may run on a node we found unfit; a
  # pre-check that passed after the last unfit record (.fit newer than .bad) ends the 12 h skip for every job
  case $NAME in repair*|stage-check*) bad=;; esac; [ ! $F/nodes/$n.fit -nt $F/nodes/$n.bad ] || bad=
  [ -z "$cpuonly$scoreok" ] || bad=  # unfit for device jobs only (chips): fh-job.sbatch still checks the host's memory
  [ -z "$bad" ] || { echo "our own job found it unfit in the last 12 h ($(tail -1 $bad))"; return; }
  [ "$state" = IDLE ] || return 0  # free memory is judged on an idle node only (a busy one shows its job's use)
  # FreeMem (MB) counts page cache as used, so it is judged only on a node no job of ours has run on (and not for
  # a stage job): every job checks MemAvailable itself at its start (fh-job.sbatch: exit 32, next candidate)
  ours=$(ls $F/nodes/$n.txt 2>/dev/null); case $NAME in stage*) ours=stage;; esac
  free=$(grep -oP 'FreeMem=\K[0-9]+' <<<"$info")
  [ -n "$ours" ] || [ -z "$free" ] || [ "$free" -ge $((FH_MIN_FREE_G * 1024)) ] || { echo "only $((free / 1024)) G of free host memory (need $FH_MIN_FREE_G G)"; return; }
}
# the queue as Slurm shows it now: "id|user|state|nodes|requested node|comment|dependency"
SQ=$(fh_sq)
# The nodes our jobs use, for the FH_MAX_JOBS limit. A device or build job counts every job of the account, pending
# too. A cpu job (scoring; coordinator 03:30 PST 11-29, task #1016: "the charter's limit of 4 nodes counts all our
# running jobs") counts the nodes the account's jobs run on and the nodes this toolkit's own pending jobs ask for
# (comment trees=...): another project's pending job, e.g. one that asks for a drained node, holds no node.
our_nodes() { awk -F'|' -v u="$USER" -v m="$MODE" '$2 == u && (m != "cpu" || $3 != "PENDING" || $6 ~ /^trees=/) { print ($4 != "" ? $4 : ($5 != "" ? $5 : "unknown-" $1)) }' <<<"$SQ" | sort -u | paste -sd' '; }
depth() {  # jobs running or queued on a node (a busy node whose job names a node range counts as 1); for a device
  # or build job our pending scoring jobs there do not count: they will wait for it (fh_yield)
  local d st; d=$(awk -F'|' -v n="$1" -v u="$USER" -v m="$MODE" '($4 == n || $5 == n) && !(m != "cpu" && $2 == u && $3 == "PENDING" && $6 == "trees=none")' <<<"$SQ" | grep -c .)
  [ "$d" -gt 0 ] || { st=$(fh_slurm scontrol show node -o "$1" | grep -oP 'State=\K[A-Z]+'); [ "$st" = IDLE ] || d=1; }
  echo $d
}

if [ $CHECK = 1 ]; then  # read-only: say for each candidate whether it takes a job now
  mine=$(our_nodes)
  echo "[fh-submit] our jobs now: $(awk -F'|' -v u="$USER" '$2 == u { printf "%s/%s/%s ", $1, $3, ($4 != "" ? $4 : $5) }' <<<"$SQ")on $(wc -w <<<"$mine") node(s) (limit $FH_MAX_JOBS nodes)"
  for n in $(for x in ${NODE//,/ }; do [ "$x" = auto ] && fh_cands || echo $x; done | tr " " "\n" | awk '!s[$0]++'); do
    why=$(usable $n); d=0; [ -n "$why" ] || d=$(depth $n)
    if [ -n "$why" ]; then echo "$n: $why"; elif [ "$d" = 0 ]; then echo "$n: usable now"; else echo "$n: usable (busy: our job would queue behind $d job(s))"; fi
  done; exit 0
fi
exec 8> $F/.submit.lock; flock -w 120 8 || { echo "[fh-submit] submit lock busy"; exit 4; }
SQ=$(fh_sq); mine=$(our_nodes); nmine=$(wc -w <<<"$mine")
cands=$(for n in ${NODE//,/ }; do [ "$n" = auto ] && fh_cands || echo $n; done | tr " " "\n" | awk '!s[$0]++')
if [ $MODE = cpu ]; then  # scoring yields: at most FH_SCORE_NODES nodes, one while a device or build job of ours is pending
  # an FH_CPU_ONLY node comes first for "auto" and stays a candidate beside that limit: no device job of ours waits there
  case ",$NODE," in *,auto,*) cands=$(echo $FH_CPU_ONLY $cands | tr " " "\n" | awk '!s[$0]++');; esac
  cpuc=$(for n in $cands; do ! fh_cpu_only $n || echo $n; done)
  cpun=$(for n in $(fh_cpu_nodes "$SQ"); do fh_cpu_only $n || echo $n; done | paste -sd' '); devp=$(awk -F'|' -v u="$USER" '$2 == u && $3 == "PENDING" && $6 ~ /^trees=/ && $6 != "trees=none"' <<<"$SQ" | grep -c .)  # this toolkit's jobs only
  cap=$FH_SCORE_NODES; [ "$devp" = 0 ] || cap=1
  if [ "$(wc -w <<<"$cpun")" -ge "$cap" ]; then
    echo "[fh-submit] our scoring jobs already use $(wc -w <<<"$cpun") node(s) ($cpun; at most $cap now, $devp device or build job(s) of ours pending): this one queues there"
    cands="$cpuc $cpun"
  fi
fi
pick=; pickd=; third=0
for n in $cands; do
  case " $mine " in *" $n "*) ;; *)  # a node our jobs do not use yet: within the limit; a spare only as node 1 or 2, a fallback also as node 3
    [ "$nmine" -lt $FH_MAX_JOBS ] || { third=1; continue; }
    fh_main $n || [ "$nmine" -lt 2 ] || { fh_fallback $n && [ "$nmine" -lt 3 ]; } || { third=1; continue; };; esac
  why=$(usable $n); [ -z "$why" ] || { echo "[fh-submit] $n: $why"; continue; }
  d=$(depth $n); if [ -z "$pick" ] || [ "$d" -lt "$pickd" ]; then pick=$n; pickd=$d; fi
  [ "$d" != 0 ] && [ "$n" != "${FH_STICK:-}" ] || break  # idle, or the node this run started on: take it
done
if [ -z "$pick" ]; then
  [ $third = 0 ] || { echo "[fh-submit] refused: our jobs already use $nmine nodes ($mine; limit $FH_MAX_JOBS, a spare only as the first or second, a fallback node also as the third) and none of them is asked for or usable"; exit 3; }
  echo "[fh-submit] no usable node now"; exit 4
fi
[ "$pickd" = 0 ] || echo "[fh-submit] $pick is busy: the job queues behind $pickd job(s)"
PART=$(fh_part $pick $PART)
# a repeat of a run whose last job was cut by its limit (job script exit 75) gets 30 min, so a batch that needs
# more than 10 ends in one more job instead of several (coordinator, 04:55 PST 11-27). On for every run while
# $F/long-repeat.on exists (off again: rm it), or for one run that brings a file long-repeat.on (--with).
if [ $MODE = device ] && [ "$MIN" -lt 30 ] && { [ -e $F/long-repeat.on ] || [ -e $DIR/long-repeat.on ]; }; then
  last=$(ls -t $DIR/job-*.rc 2>/dev/null | head -1)
  if [ -n "$last" ] && grep -q '^JOB_RC=75 ' $last && [ -e ${last%.rc}.out ]; then
    echo "[fh-submit] this run's last job was cut by its $MIN min limit (exit 75): this one gets 30 min"; MIN=30
  fi
fi
if [ $REF = 1 ]; then  # reference renders of ours on other nodes, running (%N) or pending (%n, the node asked for)
  refn=$(squeue -h -u $USER -o '%j|%N|%n' | awk -F'|' -v p="$pick" '$1 ~ /^smarton-fasth3-ref-/ { n = ($2 != "" ? $2 : $3); if (n != p) print n }' | sort -u | grep -c .)
  [ "$refn" -lt 2 ] || { echo "[fh-submit] refused: our reference renders already use 2 other nodes (at most 2, charter Resources)"; exit 3; }
fi
export FH_MODE=$MODE FH_JOBDIR=$DIR FH_TREES=$TREES FH_MINUTES=$MIN FH_NAME=$NAME FH_PREWARM=$PREWARM
# no --propagate=NONE here: this cluster refuses such a submit ("Unspecified error"); fh-job.sbatch raises its own limits
# a scoring job waits for our pending device and build jobs on its node from the start; after a device or build
# submit the pending scoring jobs there are made to wait for it (fh_yield in fh-lib.sh)
dep=; [ $MODE != cpu ] || dep=$(fh_devpend $pick "$SQ")
[ -z "$dep" ] || echo "[fh-submit] scoring yields: this job starts after our pending device job(s) ${dep//:/, } on $pick"
fh_guard "$PART" "$pick" || exit 75
req=(-p $PART -w $pick -N 1 --exclusive --time=$MIN -J smarton-fasth3-$NAME --comment "trees=$TREES" -o $DIR/slurm-%j.out
  ${dep:+--dependency=afterany:$dep} --export=ALL $F/bin/fh-job.sbatch)
# never preempt: the same request is first put to Slurm with --test-only (fh_no_preempt in fh-lib.sh)
fh_no_preempt "this $MODE job ($NAME, $MIN min) on $pick" "${req[@]}" || exit 75
j=$(sbatch --parsable "${req[@]}" 2>&1 | grep -vi topology | tail -1)
case $j in ''|*[!0-9]*) echo "[fh-submit] sbatch failed: $j"; exit 2;; esac
fh_alloc "submit job=$j node=$pick part=$PART mode=$MODE min=$MIN name=$NAME trees=$TREES${dep:+ after=$dep} asked=$NODE purpose=${PURPOSE// /_}"
[ $MODE = cpu ] || fh_yield $pick
flock -u 8
# the driver (chain_job) reads the job's state from sacct right after this line: wait until sacct knows the job
# (run smoke6s-1127T083132: sacct had no record 1 s after sbatch, and the driver took job 240036 for lost)
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do [ -z "$(fh_slurm sacct -n -X -P -j $j -o State)" ] || break; sleep 3; done
echo "job=$j node=$pick"
