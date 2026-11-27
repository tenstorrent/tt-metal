#!/bin/bash
# fh-submit.sh (exabox login node): the only way FastH3 takes an exabox node. One self-ending sbatch job on one
# whole node, after re-checking the rules right before the submit:
#   - at most FH_MAX_JOBS (2) of our jobs queued or running, counted for the whole account
#   - the node is in its partition (bh_wan_machines, or the one FH_FALLBACK names for it; never a bh_sc36_2
#     node), its state is plain IDLE (not allocated, drained, down, reserved, mixed), and
#     it has been idle for 2 h, or the only jobs on it in the last 2 h were ours (sacct)
#   - a device job gets at most 10 min, a build job (no device use) at most 45 min; never 20 min
#   - the cluster's last fabric health check of the node (ci-provisioner's fabric-health-<node> job) passed
#     and its log shows 32 chips on the bus and 32 bound; the node is not on the keep-off list (FH_KEEP_OFF);
#     it has FH_MIN_FREE_G of free host memory; no job is queued on it; no job of ours found it unfit
#     (under 32 chips, too little memory: $F/nodes/<node>.bad) in the last 12 h
#   - our job is cancelled if it is still PENDING after 60 s (we never queue behind or ahead of others)
# A node that fails the cluster's own prolog health check is drained by the cluster when our job starts on it
# (job 239740 on bh-glx-120-a08u02, 2026-11-27): the job is then cancelled at once (exit 7) and the node is
# written to $F/bad-nodes.log. Only the cluster's admins resume such a node; we never do.
# usage: fh-submit.sh --mode build|device --dir <job dir> --trees A[,B] [--node N|auto] [--time MIN] [--name S]
#                     [--part P] [--prewarm] [--purpose "text"]
#        fh-submit.sh --check --mode device [--node N,N|auto]     read-only: which candidates could be taken now
# prints "job=<id> node=<node>"; exit 3 = job limit, 4 = no usable node, 5 = bad call, 2 = sbatch failed,
# 6 = cancelled (still pending), 7 = cancelled (the node failed the cluster's health check and was drained).
# Every submit, start, cancel and end is a line in $F/alloc.log.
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

usable() {  # prints the reason a node cannot be taken now; empty = usable
  local n=$1 info state lb now others ours fhc k bus free bad part
  part=$(fh_part $n $PART)
  for k in $FH_KEEP_OFF; do [ "${k%%:*}" != "$n" ] || { echo "on the keep-off list (${k#*:}, until the data centre repairs it)"; return; }; done
  for k in $FH_HELD; do [ "${k%%:*}" != "$n" ] || { k=${k#*:}; echo "held for others (${k//_/ })"; return; }; done
  info=$(fh_slurm scontrol show node -o "$n") || true
  [ -n "$info" ] || { echo "unknown to Slurm"; return; }
  state=$(grep -oP 'State=\K\S+' <<<"$info"); [ "$state" = IDLE ] || { echo "state $state"; return; }
  grep -oP 'Partitions=\K\S+' <<<"$info" | tr , '\n' | grep -qx "$part" || { echo "not in partition $part"; return; }
  case ",$part,$(grep -oP 'Partitions=\K\S+' <<<"$info")" in *,bh_sc36_2*) echo "a bh_sc36_2 node: not ours to use"; return;; esac
  others=$(fh_slurm sacct -a -N "$n" -S now-2hours -X -n -P -o JobID,User,State | awk -F'|' -v u="$USER" '$2 != u' | head -1)
  [ -z "$others" ] || { echo "another user's job in the last 2 h ($others)"; return; }
  fhc=$(fh_slurm sacct -a -N "$n" -S now-3days -X -n -P -o JobID,JobName,State | awk -F'|' '$2 ~ /^fabric-health/ && $3 != "PENDING"' | tail -1)
  case $fhc in ''|*'|COMPLETED') ;; *) echo "the cluster's last fabric health check of it did not pass ($fhc)"; return;; esac
  bus=$(grep -ohE '[0-9]+ chip\(s\) on the bus, [0-9]+ bound' $FH_HC_LOGS/$n-slurm-${fhc%%|*}.log 2>/dev/null | tail -1)
  case $bus in ''|'32 chip(s) on the bus, 32 bound') ;; *) echo "under 32/32 chips in the cluster's last fabric health check ($bus, job ${fhc%%|*})"; return;; esac
  bad=$(find $F/nodes/$n.bad -mmin -720 2>/dev/null | head -1)
  [ -z "$bad" ] || { echo "our own job found it unfit in the last 12 h ($(tail -1 $bad))"; return; }
  [ -z "$(fh_slurm squeue -h -w "$n" -o %i | head -1)" ] || { echo "a job is queued or running on it"; return; }
  ours=$(fh_slurm sacct -a -N "$n" -S now-2hours -X -n -P -o JobID,User | awk -F'|' -v u="$USER" '$2 == u' | head -1)
  free=$(grep -oP 'FreeMem=\K[0-9]+' <<<"$info")  # MB, page cache counts as used: not judged right after our own job
  [ -n "$ours" ] || [ -z "$free" ] || [ "$free" -ge $((FH_MIN_FREE_G * 1024)) ] || { echo "only $((free / 1024)) G of free host memory (need $FH_MIN_FREE_G G)"; return; }
  lb=$(date -u -d "$(grep -oP 'LastBusyTime=\K\S+' <<<"$info")" +%s 2>/dev/null); now=$(date +%s)
  [ -n "$ours" ] || { [ -n "$lb" ] && [ $((now - lb)) -ge 7200 ]; } || { echo "idle for only $(( (now - ${lb:-now}) / 60 )) min"; return; }
}

if [ $CHECK = 1 ]; then  # read-only: say for each candidate whether it could be taken now
  echo "[fh-submit] our jobs now: $(fh_slurm squeue -h -u $USER -o '%i/%T/%N' | tr '\n' ' ')(limit $FH_MAX_JOBS)"
  for n in $(for x in ${NODE//,/ }; do [ "$x" = auto ] && fh_cands || echo $x; done | tr " " "\n" | awk '!s[$0]++'); do why=$(usable $n); echo "$n: ${why:-usable now}"; done; exit 0
fi
exec 8> $F/.submit.lock; flock -w 120 8 || { echo "[fh-submit] submit lock busy"; exit 4; }
n_ours=$(fh_slurm squeue -h -u $USER -o %i | wc -l)
[ "$n_ours" -lt $FH_MAX_JOBS ] || { echo "[fh-submit] refused: $n_ours of our jobs already hold or wait for nodes (limit $FH_MAX_JOBS)"; exit 3; }
cands=$(for n in ${NODE//,/ }; do [ "$n" = auto ] && fh_cands || echo $n; done | tr " " "\n" | awk '!s[$0]++')
pick=; for n in $cands; do why=$(usable $n); if [ -z "$why" ]; then pick=$n; break; fi; echo "[fh-submit] $n: $why"; done
[ -n "$pick" ] || { echo "[fh-submit] no usable node now"; exit 4; }
PART=$(fh_part $pick $PART)
export FH_MODE=$MODE FH_JOBDIR=$DIR FH_TREES=$TREES FH_MINUTES=$MIN FH_NAME=$NAME FH_PREWARM=$PREWARM
# no --propagate=NONE here: this cluster refuses such a submit ("Unspecified error"); fh-job.sbatch raises its own limits
j=$(sbatch --parsable -p $PART -w $pick -N 1 --exclusive --time=$MIN -J smarton-fasth3-$NAME --comment "trees=$TREES" -o $DIR/slurm-%j.out \
  --export=ALL $F/bin/fh-job.sbatch 2>&1 | grep -vi topology | tail -1)
case $j in ''|*[!0-9]*) echo "[fh-submit] sbatch failed: $j"; exit 2;; esac
fh_alloc "submit job=$j node=$pick part=$PART mode=$MODE min=$MIN name=$NAME trees=$TREES purpose=${PURPOSE// /_}"
flock -u 8
drained=
for i in $(seq 12); do
  s=$(fh_slurm squeue -h -j $j -o '%T|%r'); st=${s%%|*}; [ "$st" = PENDING ] || break
  nr=$(fh_slurm scontrol show node -o $pick | grep -oP 'Reason=\K\S+')
  case $nr in *":$j:"*) drained=$nr; break;; esac
  sleep 5
done
if [ "$st" = PENDING ]; then
  scancel $j
  if [ -n "$drained" ]; then
    fh_alloc "cancel job=$j node=$pick reason=node_failed_cluster_health_check:$drained"; echo "$(date -u +%FT%TZ) $pick $drained" >> $F/bad-nodes.log
    echo "[fh-submit] node $pick failed the cluster's health check when job $j started ($drained): the cluster drained it; job cancelled"; exit 7
  fi
  r=${s#*|}; fh_alloc "cancel job=$j node=$pick reason=still_pending_after_60s:${r// /_}"; echo "[fh-submit] job $j still pending after 60 s ($r): cancelled"; exit 6
fi
echo "job=$j node=$pick"
