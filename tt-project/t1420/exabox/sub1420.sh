#!/bin/bash
# task 1420: submits one exabox cpu job through the project's toolkit (fh-submit.sh) over the shared connection, under the
# exabox lock; prints the toolkit's job=<id> line. Called by chain_job in exa1420.sh.   sub1420.sh precheck | render SEED
# exabox/node names the node; it must be a line of exabox/nodes-allowed (the nodes the coordinator gave this task).
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1420/exabox; X=$R/tt-project/harness/bin/fasth3-exabox-conn; T=/data/smarton/fasth3/t1420
NODE=$(cat "$E/node" 2> /dev/null)
[ -n "$NODE" ] && grep -qx "$NODE" "$E/nodes-allowed" 2> /dev/null || { echo "refused: exabox/node ('$NODE') is not a line of exabox/nodes-allowed" >&2; exit 5; }
PART=$(cat "$E/part" 2> /dev/null); [ -z "$PART" ] || PART="--part $PART"
kind=${1:-}; shift
case $kind in
  precheck)
    dir=$T/jobs/precheck-$NODE; name=t1420-precheck; MIN=15; ref=
    purpose="task 1420 pre-check: CPUs, memory, python, weights sha256, a dry run of the runner"
    pre="mkdir -p $dir && cp $T/bin/precheck-job.sh $dir/job.sh && chmod +x $dir/job.sh" ;;
  render)
    seed=$1; dir=$T/jobs/s$seed; name=t1420-s$seed; MIN=$(cat "$E/minutes" 2> /dev/null || echo 300); ref=--ref-render
    purpose="task 1420 CPU reference render of the authors' HyperFlow code, seed $seed, resumed per forward"
    pre="mkdir -p $dir && cp $T/bin/render-job.sh $dir/job.sh && chmod +x $dir/job.sh && echo SEED=$seed > $dir/job.env" ;;
  *) echo "usage: sub1420.sh precheck | render SEED" >&2; exit 5 ;;
esac
exec timeout 900 "$R/tt-project/harness/bin/ttp" lock exabox -- "$X" ssh 'bash -s' <<S
set -e
st=\$(sinfo -h -N -n $NODE -o %T | head -1)
case "\$st" in idle | mixed | allocated) ;; *) echo "refused: node $NODE is \$st"; exit 4 ;; esac
other=\$(squeue -h -t PD -w $NODE -o %u | grep -v "^\$USER\$" | head -1)
[ -z "\$other" ] || { echo "refused: a job of \$other is pending for $NODE and goes first"; exit 4; }
$pre
bash /data/smarton/fasth3/bin/fh-submit.sh --mode cpu $ref --dir $dir --node $NODE $PART --time $MIN --name $name --purpose "$purpose"
S
