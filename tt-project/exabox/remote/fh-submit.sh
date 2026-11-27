#!/bin/bash
# fh-submit.sh (exabox login node): the only way FastH3 takes an exabox node. One self-ending sbatch job on one
# whole node, queued at once with plain sbatch: Slurm decides when it starts. There is no idle-time condition
# (user msg #1027: "don't ever wait. queue tests right away"). The rules re-checked right before the submit:
#   - our queued and running jobs use at most FH_MAX_JOBS (2) different nodes, counted for the whole account:
#     a third node is never asked for; a further job queues on one of the two already in use
#   - the node is in its partition (bh_wan_machines, or the one FH_FALLBACK names for it; never a bh_sc36_2
#     node) and takes jobs: not drained, down, reserved, in maintenance or failing. A node that runs another
#     user's job is fine: our job waits in Slurm's queue behind it (no qos or priority option: we never
#     preempt). An idle node is picked first, then the node with the fewest jobs on it.
#   - a device job gets at most 10 min, a build job (no device use) at most 45 min; never 20 min
#   - the cluster's last fabric health check of the node (ci-provisioner's fabric-health-<node> job) passed
#     and its log shows 32 chips on the bus and 32 bound; the node is not on the keep-off list (FH_KEEP_OFF)
#     and not held for others (FH_HELD); an idle node has FH_MIN_FREE_G of free host memory; no job of ours
#     found it unfit (under 32 chips, too little memory: $F/nodes/<node>.bad) in the last 12 h
# A node that fails the cluster's own prolog health check is drained by the cluster when our job starts on it
# (job 239740 on bh-glx-120-a08u02, 2026-11-27) and the job goes back to pending: the run's driver (fh-run.sh)
# then cancels our job and writes the node to $F/bad-nodes.log. Only the cluster's admins resume such a node.
# usage: fh-submit.sh --mode build|device --dir <job dir> --trees A[,B] [--node N|auto] [--time MIN] [--name S]
#                     [--part P] [--prewarm] [--purpose "text"]
#        fh-submit.sh --check --mode device [--node N,N|auto]     read-only: which candidates take a job now
# prints "job=<id> node=<node>" as soon as the job is queued; exit 3 = our jobs already use 2 other nodes,
# 4 = no usable node, 5 = bad call, 2 = sbatch failed. Every submit, cancel and end is a line in $F/alloc.log.
set -o pipefail
. "$(dirname "$(readlink -f "$0")")/fh-lib.sh"
CHECK=0; MODE=; DIR=; TREES=; NODE=auto; MIN=; NAME=job; PART=$FH_PART; PREWARM=0; PURPOSE=
while [ $# -gt 0 ]; do case $1 in
  --mode) MODE=$2; shift 2;; --dir) DIR=$2; shift 2;; --trees) TREES=$2; shift 2;; --node) NODE=$2; shift 2;;
  --time) MIN=$2; shift 2;; --name) NAME=$2; shift 2;; --part) PART=$2; shift 2;; --prewarm) PREWARM=1; shift;;
  --purpose) PURPOSE=$2; shift 2;; --check) CHECK=1; shift;; *) echo "[fh-submit] unknown option $1"; exit 5;; esac; done
case $MODE in device) MAX=10; MIN=${MIN:-10};; build) MAX=45; MIN=${MIN:-40};; *) echo "[fh-submit] --mode build|device"; exit 5;; esac
case $MIN in ''|*[!0-9]*) echo "[fh-submit] --time takes whole minutes"; exit 5;; esac
[ "$MIN" -ge 1 ] && [ "$MIN" -le $MAX ] && [ "$MIN" != 20 ] || { echo "[fh-submit] refused: --time $MIN (a $MODE job gets 1-$MAX min, never 20; split a longer run into jobs)"; exit 5; }
[ "$PART" != bh_sc36_2 ] || { echo "[fh-submit] refused: bh_sc36_2 is not ours to use"; exit 5; }
[ $CHECK = 1 ] || { [ -d "$DIR" ] && [ -n "$TREES" ]; } || { echo "[fh-submit] need --dir (existing) and --trees"; exit 5; }
case $NAME in *[!A-Za-z0-9._-]*) echo "[fh-submit] bad --name"; exit 5;; esac
[ $CHECK = 1 ] || [ "$MODE" = build ] || [ -f "$DIR/job.sh" ] || { echo "[fh-submit] no $DIR/job.sh"; exit 5; }
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "${avail:-0}" -ge 300 ] || { echo "[fh-submit] /data has only ${avail}G free"; exit 4; }

usable() {  # prints the reason a node cannot take our job; empty = usable (idle, or busy: the job queues)
  local n=$1 info state ours fhc k bus free bad part
  part=$(fh_part $n $PART)
  for k in $FH_KEEP_OFF; do [ "${k%%:*}" != "$n" ] || { echo "on the keep-off list (${k#*:}, until the data centre repairs it)"; return; }; done
  for k in $FH_HELD; do [ "${k%%:*}" != "$n" ] || { k=${k#*:}; echo "held for others (${k//_/ })"; return; }; done
  info=$(fh_slurm scontrol show node -o "$n") || true
  [ -n "$info" ] || { echo "unknown to Slurm"; return; }
  state=$(grep -oP 'State=\K\S+' <<<"$info")
  case $state in *DRAIN*|*DOWN*|*RESERVED*|*MAINT*|*FAIL*|*NOT_RESPONDING*|*FUTURE*|*POWER*|*REBOOT*|*INVAL*|*UNKNOWN*|*BLOCKED*) echo "state $state"; return;; esac
  case ${state%%+*} in IDLE|ALLOCATED|MIXED|COMPLETING) ;; *) echo "state $state"; return;; esac
  grep -oP 'Partitions=\K\S+' <<<"$info" | tr , '\n' | grep -qx "$part" || { echo "not in partition $part"; return; }
  case ",$part,$(grep -oP 'Partitions=\K\S+' <<<"$info")" in *,bh_sc36_2*) echo "a bh_sc36_2 node: not ours to use"; return;; esac
  fhc=$(fh_slurm sacct -a -N "$n" -S now-3days -X -n -P -o JobID,JobName,State | awk -F'|' '$2 ~ /^fabric-health/ && $3 != "PENDING"' | tail -1)
  case $fhc in ''|*'|COMPLETED') ;; *) echo "the cluster's last fabric health check of it did not pass ($fhc)"; return;; esac
  bus=$(grep -ohE '[0-9]+ chip\(s\) on the bus, [0-9]+ bound' $FH_HC_LOGS/$n-slurm-${fhc%%|*}.log 2>/dev/null | tail -1)
  case $bus in ''|'32 chip(s) on the bus, 32 bound') ;; *) echo "under 32/32 chips in the cluster's last fabric health check ($bus, job ${fhc%%|*})"; return;; esac
  bad=$(find $F/nodes/$n.bad -mmin -720 2>/dev/null | head -1)
  case $NAME in repair*) bad=;; esac  # a repair job of ours (jobs/repair-node.sh) may run on a node we found unfit
  [ -z "$bad" ] || { echo "our own job found it unfit in the last 12 h ($(tail -1 $bad))"; return; }
  [ "$state" = IDLE ] || return 0  # free memory is judged on an idle node only (a busy one shows its job's use)
  ours=$(fh_slurm sacct -a -N "$n" -S now-2hours -X -n -P -o JobID,User | awk -F'|' -v u="$USER" '$2 == u' | head -1)
  free=$(grep -oP 'FreeMem=\K[0-9]+' <<<"$info")  # MB, page cache counts as used: not judged right after our own job
  [ -n "$ours" ] || [ -z "$free" ] || [ "$free" -ge $((FH_MIN_FREE_G * 1024)) ] || { echo "only $((free / 1024)) G of free host memory (need $FH_MIN_FREE_G G)"; return; }
}
# the queue as Slurm shows it now: "id|user|state|nodes|requested node"
SQ=$(fh_slurm squeue -h -a -o '%i|%u|%T|%N|%n')
our_nodes() { awk -F'|' -v u="$USER" '$2 == u { print ($4 != "" ? $4 : ($5 != "" ? $5 : "unknown-" $1)) }' <<<"$SQ" | sort -u | paste -sd' '; }
depth() {  # jobs running or queued on a node (a busy node whose job names a node range counts as 1)
  local d st; d=$(awk -F'|' -v n="$1" '$4 == n || $5 == n' <<<"$SQ" | grep -c .)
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
SQ=$(fh_slurm squeue -h -a -o '%i|%u|%T|%N|%n'); mine=$(our_nodes); nmine=$(wc -w <<<"$mine")
cands=$(for n in ${NODE//,/ }; do [ "$n" = auto ] && fh_cands || echo $n; done | tr " " "\n" | awk '!s[$0]++')
pick=; pickd=; third=0
for n in $cands; do
  if [ "$nmine" -ge $FH_MAX_JOBS ]; then case " $mine " in *" $n "*) ;; *) third=1; continue;; esac; fi
  why=$(usable $n); [ -z "$why" ] || { echo "[fh-submit] $n: $why"; continue; }
  d=$(depth $n); if [ -z "$pick" ] || [ "$d" -lt "$pickd" ]; then pick=$n; pickd=$d; fi
  [ "$d" != 0 ] || break
done
if [ -z "$pick" ]; then
  [ $third = 0 ] || { echo "[fh-submit] refused: our jobs already use $nmine nodes ($mine; limit $FH_MAX_JOBS) and none of them is asked for or usable"; exit 3; }
  echo "[fh-submit] no usable node now"; exit 4
fi
[ "$pickd" = 0 ] || echo "[fh-submit] $pick is busy: the job queues behind $pickd job(s)"
PART=$(fh_part $pick $PART)
export FH_MODE=$MODE FH_JOBDIR=$DIR FH_TREES=$TREES FH_MINUTES=$MIN FH_NAME=$NAME FH_PREWARM=$PREWARM
# no --propagate=NONE here: this cluster refuses such a submit ("Unspecified error"); fh-job.sbatch raises its own limits
j=$(sbatch --parsable -p $PART -w $pick -N 1 --exclusive --time=$MIN -J smarton-fasth3-$NAME --comment "trees=$TREES" -o $DIR/slurm-%j.out \
  --export=ALL $F/bin/fh-job.sbatch 2>&1 | grep -vi topology | tail -1)
case $j in ''|*[!0-9]*) echo "[fh-submit] sbatch failed: $j"; exit 2;; esac
fh_alloc "submit job=$j node=$pick part=$PART mode=$MODE min=$MIN name=$NAME trees=$TREES purpose=${PURPOSE// /_}"
flock -u 8
# the driver (chain_job) reads the job's state from sacct right after this line: wait until sacct knows the job
# (run smoke6s-1127T083132: sacct had no record 1 s after sbatch, and the driver took job 240036 for lost)
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do [ -z "$(fh_slurm sacct -n -X -P -j $j -o State)" ] || break; sleep 3; done
echo "job=$j node=$pick"
