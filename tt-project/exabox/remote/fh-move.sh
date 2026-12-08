#!/bin/bash
# fh-move.sh [--dry] [--by <who>] <jobid>... | --auto [--dry]: re-point pending jobs of ours to another of our cleared nodes when that
# shortens their wait (coordinator, 04:42 PST 11-27). Run through `tt-project/exabox/submit.sh move`. The job id
# stays, so the owner's driver keeps tracking it (fh-run.sh reads the job's node from squeue and sacct). A job is
# left where it is when: it is not pending; its run sets FH_SHARE_KERNELS (kernel cache per node); its run already
# has timed rows from an earlier job (rows of one batch stay on one node); no cleared node has fewer of our jobs
# than are ahead of it now; and it never goes to a node its own job script would refuse (fh_root_unfit in fh-lib.sh:
# job 240877 died that way). Trees, run folders, weights and the kernel cache are on /data, the same on every node.
# Exit 75 with one "[fh-guard] refused" line: the job is not in bh_wan_machines, the target is not one of our nodes of it,
# or Slurm's answer to `sbatch --test-only` for the job's request on the target says it would preempt (fh_no_preempt).
# A pending job goes only to a node whose sinfo state is exactly "idle" (task #1516: `sinfo -t idle` lists drained
# nodes too, and a busy node may run a job ours would preempt): the state is read for the candidate list and again
# right before the move; any other state leaves the job where it is.
# A scoring job (--mode cpu, comment trees=none) may also go to an FH_CPU_ONLY node (fh-lib.sh) while that node is
# idle or runs a job of ours; for it, our pending device and build jobs on its node count as ahead whatever their
# id (it waits for them: fh_yield). A device or build job never goes to such a node, nor to a keep-off node.
# Give the ids oldest wait first. Only jobs whose arms are compared inside one job
# belong here: a job whose numbers are compared with an earlier job on its node stays there.
# --auto (task 877; `submit.sh automove`, from a schedule): no ids. Every pending job of ours that was submitted for
# node "auto" (asked= in its submit line of alloc.log, else NODE in its run.env; a scoring job with neither counts as auto, as
# fasth3-score names no node; a job pinned with --node, or a device or build job with neither record, stays) goes to a node of ours that takes it now: one that `fh-submit.sh --check` calls "usable
# now" (idle, no job of any user running or queued there, healthy, not kept off or held), in the partition of its
# present node (a move changes the asked node only) and within fh-submit.sh's limits (FH_MAX_JOBS nodes; scoring
# on FH_SCORE_NODES device nodes). Device and build jobs first, oldest first; the queue is read again for each
# job, so one free node gets one job. A job that is next on an idle node stays. A node Slurm refused for a job is
# not tried again for it (automove.refused in its run folder). The rules above hold as well.
# Another user's running job on a node counts as ahead of our pending job there, and as a job on a candidate node
# (correction #1295: at 17:00 PST 11-27 job 242186 stayed on bh-glx-120-a07u02 with "0 of our jobs ahead" while
# nwoodall's 242183 ran there). Never another user's job is changed.
HERE=$(dirname "$(readlink -f "$0")"); . "$HERE/fh-lib.sh"
dry=; by=manual; auto=
while :; do case ${1:-} in --dry) dry=1; shift;; --by) by=$2; shift 2;; --auto) auto=1; by=auto; shift;; *) break;; esac; done
q() { fh_slurm squeue -h -u "$USER" -o '%i|%T|%n|%N|%j|%Z|%k'; }
ok=; okc=
for n in $FH_CPU_ONLY; do
  case " $FH_HELD" in *" $n:"*) echo "node $n: held for others"; continue;; esac
  why=$(fh_cpu_free $n "$(fh_sq)"); [ -n "$why" ] && echo "node $n: $why" || okc="$okc $n"
done
for n in $FH_NODES $FH_STAGED; do
  ! fh_cpu_only $n || continue
  case " $FH_HELD" in *" $n:"*) echo "node $n: held for others"; continue;; esac
  case " $FH_KEEP_OFF" in *" $n:"*) echo "node $n: on the keep-off list"; continue;; esac
  case " $FH_STAGED " in *" $n "*) [ -e $F/nodes/$n.ok ] || { echo "node $n: not cleared (no .ok)"; continue; };; esac
  [ -z "$(find $F/nodes/$n.bad -mmin -720 2>/dev/null)" ] || { echo "node $n: marked unfit in the last 12 h"; continue; }
  st=$(fh_slurm sinfo -h -N -n $n -o %T | sort -u | paste -sd,)
  case $st in idle) ok="$ok $n";; *) echo "node $n: state [$st]: a pending job goes only to an idle node";; esac
done
on() { awk -F'|' -v n=$1 '($2 == "RUNNING" && $4 == n) || ($2 == "PENDING" && $3 == n)'; }
state() { fh_slurm sinfo -h -N -n $1 -o %T | sort -u | paste -sd,; }
theirs() { fh_sq | awk -F'|' -v u="$USER" -v n="$1" '$2 != u && $3 == "RUNNING" && $4 == n' | wc -l; }  # other users' running jobs on a node
at() { awk -F'|' '{ print ($2 == "RUNNING" ? $4 : $3) }' | sort -u | paste -sd' '; }  # the nodes of queue rows
[ -z "$auto" ] || set -- $(q | awk -F'|' '$2 == "PENDING" && $5 ~ /^smarton-fasth3-/ { print ($7 == "trees=none") + 0, $1 }' | sort -n -k1,1 -k2,2 | cut -d' ' -f2)
for id in "$@"; do
  snap=$(q); IFS='|' read -r _ st cur _ name jd cm <<<"$(grep "^$id|" <<<"$snap")"
  [ "$st" = PENDING ] || { echo "job $id: ${st:-not in the queue}: left alone"; continue; }
  case $name in smarton-fasth3-*) ;; *) echo "job $id: not a FastH3 job ($name)"; continue;; esac
  [ -d "$jd" ] || { echo "job $id ($name): no run folder: left alone"; continue; }
  ! grep -q FH_SHARE_KERNELS $jd/job.env 2>/dev/null || { echo "job $id ($name): its kernel cache is per node: stays on $cur"; continue; }
  [ ! -s $jd/batch-rows.jsonl ] || { echo "job $id ($name): its run has timed rows from an earlier job: stays on $cur"; continue; }
  cpu=; [ "$cm" != trees=none ] || cpu=1
  a=$(on $cur <<<"$snap" | awk -F'|' -v id=$id -v c=$cpu '$1 < id || (c && $7 != "trees=none")' | wc -l); a=$((a + $(theirs $cur))); best=; bl=999
  if [ -n "$auto" ]; then
    asked=$(grep " submit job=$id " $F/alloc.log 2>/dev/null | grep -o ' asked=[^ ]*' | tail -1); asked=${asked# asked=}
    [ -n "$asked" ] || asked=$(sed -n 's/^NODE=//p' $jd/run.env 2>/dev/null)
    [ -n "$asked" ] || [ -z "$cpu" ] || asked=auto
    case ",$asked," in *,auto,*) ;; *) echo "job $id ($name): submitted for ${asked:-a node list that is not on record}, not auto: left alone"; continue;; esac
    cst=$(state $cur); [ "$a" != 0 ] || [ "$cst" != idle ] || { echo "job $id ($name): next on $cur, which is idle: left alone"; continue; }
    rest=$(grep -v "^$id|" <<<"$snap"); used=$(at <<<"$rest"); mode=device; cap=$FH_SCORE_NODES
    if [ -n "$cpu" ]; then  # fh-submit.sh's limit for scoring: FH_SCORE_NODES device nodes, one while a device or build job of ours is pending
      mode=cpu; sused=$(for n in $(awk -F'|' '$7 == "trees=none"' <<<"$rest" | at); do fh_cpu_only $n || echo $n; done | paste -sd' ')
      [ -z "$(awk -F'|' '$2 == "PENDING" && $7 != "trees=none"' <<<"$snap")" ] || cap=1
    fi
    tg=
    for n in ${cpu:+$okc} $ok; do
      [ $n != "$cur" ] && [ "$(fh_part $n)" = "$(fh_part $cur)" ] && ! grep -qsx $n $jd/automove.refused || continue
      case " $used " in *" $n "*) ;; *) [ $(wc -w <<<"$used") -lt $FH_MAX_JOBS ] || continue;; esac
      [ -z "$cpu" ] || fh_cpu_only $n || case " $sused " in *" $n "*) ;; *) [ $(wc -w <<<"$sused") -lt $cap ] || continue;; esac
      tg="$tg,$n"
    done
    [ -z "$tg" ] || best=$(bash "$HERE/fh-submit.sh" --check --mode $mode --dir $jd --node ${tg#,} 2>/dev/null | sed -n 's/: usable now$//p' | head -1)
    [ -n "$best" ] || { echo "job $id ($name): no node of ours takes it now: stays on $cur"; continue; }
    note="$best is idle; $cur is ${cst:-in an unknown state} with $a jobs ahead"; why=idle_node:_${cur}_is_${cst:-unknown}_with_${a}_jobs_ahead
  else
    for n in ${cpu:+$okc} $ok; do [ $n != "$cur" ] || continue; why=$(fh_root_unfit $jd/job.sh $n); [ -z "$why" ] || { echo "job $id ($name): not to $n: $why"; continue; }; l=$(( $(on $n <<<"$snap" | wc -l) + $(theirs $n) )); [ $l -ge $bl ] || { best=$n; bl=$l; }; done
    # a tie goes to an FH_CPU_ONLY node: no device job of ours gets ahead there later
    [ -n "$best" ] && { [ $bl -lt $a ] || { [ $bl -eq $a ] && fh_cpu_only $best; }; } || { echo "job $id ($name): stays on $cur ($a jobs ahead; best other node ${best:-none} has $bl)"; continue; }
    note="$a ahead on $cur, $bl on $best"; why=shorter_wait:_${a}_jobs_ahead_on_${cur},_${bl}_on_${best}
  fi
  # only within bh_wan_machines and only to one of our nodes of it (fh_guard in fh-lib.sh, task #1516): one line, exit 75
  jp=$(fh_slurm squeue -h -j $id -o %P | head -1)
  [ "$jp" = "$FH_PART" ] || { echo "[fh-guard] refused: job $id ($name) is in partition ${jp:-unknown}: FastH3 moves jobs only within $FH_PART (task #1516)"; exit 75; }
  fh_guard "$FH_PART" "$best" || exit 75
  # never preempt (task #1516): the target is exactly idle now, and Slurm's --test-only answer for the job's request
  # there (partition, node, whole node, the job's time limit) names no job it would preempt
  tst=$(state $best)
  [ "$tst" = idle ] || { echo "job $id ($name): stays on $cur: $best is in state [${tst:-unknown}], and a pending job goes only to an idle node"; continue; }
  lim=$(fh_slurm squeue -h -j $id -o %l | head -1)
  case $lim in ''|*[!0-9:-]*) echo "job $id ($name): stays on $cur: its time limit could not be read (${lim:-no answer}), so the move cannot be tested"; continue;; esac
  fh_no_preempt "moving job $id ($name) to $best" -p $FH_PART -w $best -N 1 --exclusive --time=$lim "$HERE/fh-job.sbatch" || exit 75
  [ -z "$dry" ] || { echo "job $id ($name): would move $cur -> $best ($note)"; continue; }
  fh_unexclude $id $best; out=$(scontrol update JobId=$id ReqNodeList=$best 2>&1 | grep -vi topology)
  if [ "$(fh_slurm squeue -h -j $id -o %n)" = $best ]; then
    fh_alloc "move job=$id from=$cur to=$best by=$by reason=$why"
    echo "MOVED job $id ($name) $cur -> $best ($note)"
    fh_yield $cur; fh_yield $best  # our pending scoring jobs wait for our pending device jobs on their own node only
  elif [ -n "$auto" ]; then echo $best >> $jd/automove.refused; echo "REFUSED job $id ($name) $cur -> $best: ${out:-no message}: not tried again for this node"
  else echo "REFUSED job $id ($name) $cur -> $best: ${out:-no message}: its owner resubmits through the wrapper"; fi
done
