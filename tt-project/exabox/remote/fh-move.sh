#!/bin/bash
# fh-move.sh [--dry] [--by <who>] <jobid>...: re-point pending jobs of ours to another of our cleared nodes when that
# shortens their wait (coordinator, 04:42 PST 11-27). Run through `tt-project/exabox/submit.sh move`. The job id
# stays, so the owner's driver keeps tracking it (fh-run.sh reads the job's node from squeue and sacct). A job is
# left where it is when: it is not pending; its run sets FH_SHARE_KERNELS (kernel cache per node); its run already
# has timed rows from an earlier job (rows of one batch stay on one node); no cleared node has fewer of our jobs
# than are ahead of it now; and it never goes to a node its own job script would refuse (fh_root_unfit in fh-lib.sh:
# job 240877 died that way). Trees, run folders, weights and the kernel cache are on /data, the same on every node.
# A scoring job (--mode cpu, comment trees=none) may also go to an FH_CPU_ONLY node (fh-lib.sh) while that node is
# idle or runs a job of ours; for it, our pending device and build jobs on its node count as ahead whatever their
# id (it waits for them: fh_yield). A device or build job never goes to such a node, nor to a keep-off node.
# Give the ids oldest wait first. Only jobs whose arms are compared inside one job
# belong here: a job whose numbers are compared with an earlier job on its node stays there.
. "$(dirname "$(readlink -f "$0")")/fh-lib.sh"
dry=; by=manual
while :; do case ${1:-} in --dry) dry=1; shift;; --by) by=$2; shift 2;; *) break;; esac; done
q() { fh_slurm squeue -h -u "$USER" -o '%i|%T|%n|%N|%j|%Z|%k'; }
ok=; okc=
for n in $FH_CPU_ONLY; do
  case " $FH_HELD" in *" $n:"*) echo "node $n: held for others"; continue;; esac
  why=$(fh_cpu_free $n "$(fh_sq)"); [ -n "$why" ] && echo "node $n: $why" || okc="$okc $n"
done
for n in $FH_NODES $FH_STAGED; do
  ! fh_cpu_only $n || continue
  case " $FH_KEEP_OFF" in *" $n:"*) echo "node $n: on the keep-off list"; continue;; esac
  case " $FH_STAGED " in *" $n "*) [ -e $F/nodes/$n.ok ] || { echo "node $n: not cleared (no .ok)"; continue; };; esac
  [ -z "$(find $F/nodes/$n.bad -mmin -720 2>/dev/null)" ] || { echo "node $n: marked unfit in the last 12 h"; continue; }
  st=$(fh_slurm sinfo -h -N -n $n -o %T | sort -u | paste -sd,)
  case $st in idle|allocated|mixed|completing) ok="$ok $n";; *) echo "node $n: state [$st]";; esac
done
on() { awk -F'|' -v n=$1 '($2 == "RUNNING" && $4 == n) || ($2 == "PENDING" && $3 == n)'; }
for id in "$@"; do
  snap=$(q); IFS='|' read -r _ st cur _ name jd cm <<<"$(grep "^$id|" <<<"$snap")"
  [ "$st" = PENDING ] || { echo "job $id: ${st:-not in the queue}: left alone"; continue; }
  case $name in smarton-fasth3-*) ;; *) echo "job $id: not a FastH3 job ($name)"; continue;; esac
  [ -d "$jd" ] || { echo "job $id ($name): no run folder: left alone"; continue; }
  ! grep -q FH_SHARE_KERNELS $jd/job.env 2>/dev/null || { echo "job $id ($name): its kernel cache is per node: stays on $cur"; continue; }
  [ ! -s $jd/batch-rows.jsonl ] || { echo "job $id ($name): its run has timed rows from an earlier job: stays on $cur"; continue; }
  cpu=; [ "$cm" != trees=none ] || cpu=1
  a=$(on $cur <<<"$snap" | awk -F'|' -v id=$id -v c=$cpu '$1 < id || (c && $7 != "trees=none")' | wc -l); best=; bl=999
  for n in ${cpu:+$okc} $ok; do [ $n != "$cur" ] || continue; why=$(fh_root_unfit $jd/job.sh $n); [ -z "$why" ] || { echo "job $id ($name): not to $n: $why"; continue; }; l=$(on $n <<<"$snap" | wc -l); [ $l -ge $bl ] || { best=$n; bl=$l; }; done
  # a tie goes to an FH_CPU_ONLY node: no device job of ours gets ahead there later
  [ -n "$best" ] && { [ $bl -lt $a ] || { [ $bl -eq $a ] && fh_cpu_only $best; }; } || { echo "job $id ($name): stays on $cur ($a of our jobs ahead; best other node ${best:-none} has $bl)"; continue; }
  [ -z "$dry" ] || { echo "job $id ($name): would move $cur -> $best ($a ahead on $cur, $bl on $best)"; continue; }
  fh_unexclude $id $best; out=$(scontrol update JobId=$id ReqNodeList=$best 2>&1 | grep -vi topology)
  if [ "$(fh_slurm squeue -h -j $id -o %n)" = $best ]; then
    fh_alloc "move job=$id from=$cur to=$best by=$by reason=shorter_wait:_${a}_of_our_jobs_ahead_on_${cur},_${bl}_on_${best}"
    echo "MOVED job $id ($name) $cur -> $best ($a ahead on $cur, $bl on $best)"
    fh_yield $cur; fh_yield $best  # our pending scoring jobs wait for our pending device jobs on their own node only
  else echo "REFUSED job $id ($name) $cur -> $best: ${out:-no message}: its owner resubmits through the wrapper"; fi
done
