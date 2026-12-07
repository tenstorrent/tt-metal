#!/bin/bash
# task 1420: submits one exabox cpu job through the project's toolkit (fh-submit.sh) over the shared connection, under the
# exabox lock; prints the toolkit's job=<id> line. Called by chain_job in exa1420.sh.
#   sub1420.sh seccheck | precheck | render SEED
# seccheck: the charter's seconds-long CPU-only pre-check (seccheck-job.sh). precheck: the short staging batch that reads
# the staged files and the venv (precheck-job.sh). render: one piece of a seed's render, at most 480 min or the partition's
# own limit if that is shorter (exabox/minutes lowers it), a reference render in the toolkit's sense (--ref-render).
# Node: the first line of <data>/exabox-state/node (written by pick1420.sh), else exabox/node; it must be a line of
# exabox/nodes-allowed (the nodes the coordinator gave this task) and, at the submit, in the partition (exabox/part, else
# bh_wan_machines) in state idle, mixed or allocated: never a drained, reserved, held or down node. Plain sbatch: a busy
# node queues the job, nothing is preempted. No pending-job test here: a job that waits for the node is older than ours
# and Slurm orders the queue; while ours runs, yield1420.sh steps aside for one between two forwards.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420/exabox; X=$R/tt-project/harness/bin/fasth3-exabox-conn; T=/data/smarton/fasth3/t1420
ST=/home/smarton/fasth3/data/t1420/exabox-state
NODE=$(head -1 "$ST/node" 2> /dev/null || head -1 "$E/node" 2> /dev/null)
[ -n "$NODE" ] && grep -qx "$NODE" "$E/nodes-allowed" 2> /dev/null || { echo "refused: the node ('$NODE') is not a line of exabox/nodes-allowed" >&2; exit 5; }
PART=$(cat "$E/part" 2> /dev/null); PART=${PART:-bh_wan_machines}
[ "$PART" != bh_sc36_2 ] || { echo "refused: bh_sc36_2 is not ours to use" >&2; exit 5; }
kind=${1:-}; shift
case $kind in
  seccheck)
    dir=$T/jobs/seccheck-$NODE; name=t1420-seccheck; MIN=3; ref=
    purpose="task 1420 seconds-long CPU-only pre-check: the node answers, CPUs, memory, hugepages"
    pre="mkdir -p $dir && cp $T/bin/seccheck-job.sh $dir/job.sh && chmod +x $dir/job.sh" ;;
  precheck)
    dir=$T/jobs/precheck-$NODE; name=t1420-precheck; MIN=15; ref=
    purpose="task 1420 staging batch: python, weights sha256, a dry run of the runner, the queue read"
    pre="mkdir -p $dir && cp $T/bin/precheck-job.sh $dir/job.sh && chmod +x $dir/job.sh" ;;
  render)
    seed=$1; dir=$T/jobs/s$seed; name=t1420-s$seed; MIN=$(cat "$E/minutes" 2> /dev/null || echo 480); ref=--ref-render
    purpose="task 1420 CPU reference render of the authors' HyperFlow code, seed $seed, resumed per forward"
    pre="mkdir -p $dir && cp $T/bin/render-job.sh $dir/job.sh && chmod +x $dir/job.sh && echo SEED=$seed > $dir/job.env" ;;
  *) echo "usage: sub1420.sh seccheck | precheck | render SEED" >&2; exit 5 ;;
esac
exec timeout 900 "$R/tt-project/harness/bin/ttp" lock exabox -- "$X" ssh 'bash -s' <<S
set -e
st=\$(sinfo -h -N -n $NODE -p $PART -o %T | head -1)
case "\$st" in idle | mixed | allocated) ;; *) echo "refused: node $NODE is '\$st' in partition $PART"; exit 4 ;; esac
min=$MIN; lim=\$(sinfo -h -p $PART -o %l | head -1)   # the partition's limit: infinite, M:S, H:M:S or D-H:M:S
case "\$lim" in '' | infinite | UNLIMITED) ;; *) l=\$(echo "\$lim" | awk -F'[-:]' '{ if (\$0 ~ /-/) print \$1 * 1440 + \$2 * 60 + \$3; else if (NF == 3) print \$1 * 60 + \$2; else print \$1 + 0 }'); [ "\$l" -ge "\$min" ] || min=\$l ;; esac
[ "\$min" != 20 ] || min=19
[ "\$min" = $MIN ] || echo "time: \$min min (partition $PART allows \$lim)"
$pre
bash /data/smarton/fasth3/bin/fh-submit.sh --mode cpu $ref --dir $dir --node $NODE --part $PART --time \$min --name $name --purpose "$purpose"
S
