#!/bin/bash
# task 1417: submits one exabox cpu job through the project's toolkit (fh-submit.sh) over the shared connection, under the
# exabox lock; prints the toolkit's job=<id> line. Called by chain_job in exa1417.sh.
#   sub1417.sh precheck | stage | render KEY SEED RECIPE UNET
# Plain sbatch into Slurm's queue behind whatever runs on or waits for the node (never a preempt; user msg #1027: no
# idle-time condition). After a render piece stepped aside (exabox/yielded, set by the chain on a piece's exit 9), the next
# piece is refused while another user's job still waits for the node.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1417/exabox; X=$R/tt-project/harness/bin/fasth3-exabox-conn; T=/data/smarton/fasth3/t1417
NODE=$(cat "$E/node" 2> /dev/null)
# only a node of exabox/nodes-allowed (coordinator, 00:27 and 00:50 PST 12-07), in the partition written there
row=$(grep -v '^#' "$E/nodes-allowed" | awk -v n="$NODE" '$1 == n' | head -1)
[ -n "$NODE" ] && [ -n "$row" ] || { echo "refused: exabox/node must name a node of exabox/nodes-allowed" >&2; exit 5; }
PART=$(echo "$row" | awk '{print $2}'); RMIN=$(cat "$E/minutes" 2> /dev/null || echo "$row" | awk '{print $3}')
kind=$1; shift; ref=; polite=0; [ "$kind" = render ] && [ -e "$E/yielded" ] && polite=1
case $kind in
  precheck)
    dir=$T/jobs/precheck-$NODE; name=t1417-precheck; MIN=3
    purpose="task 1417 pre-check of $NODE for a CPU render: cores, memory, free hugepages, network (seconds, no device)"
    pre="mkdir -p $dir && cp $T/bin/precheck-job.sh $dir/job.sh && chmod +x $dir/job.sh" ;;
  stage)
    dir=$T/jobs/stage; name=t1417-stage; MIN=30; purpose="task 1417 staging: venv with CPU torch, weights from Hugging Face with sha256 checks"
    pre="chmod +x $dir/job.sh" ;;
  render)
    key=$1; seed=$2; recipe=$3; unet=$4; dir=$T/jobs/$key; name=t1417-s$seed-$recipe; MIN=$RMIN; ref=--ref-render
    purpose="task 1417 ComfyUI CPU render piece: $key"
    case $recipe in
      served4) extra="--one-pass 4 --sampler euler" ;;
      r2v4) extra="--one-pass 4 --sampler euler --ref-image $T/in/first.jpg" ;;
      *) echo "unknown recipe $recipe" >&2; exit 5 ;;
    esac
    pre="mkdir -p $dir && cp $T/bin/render-job.sh $dir/job.sh && chmod +x $dir/job.sh && cat > $dir/job.env <<'J'
KEY=$key
SEED=$seed
UNET=$unet
EXTRA=\"$extra\"
MINUTES=$MIN
J" ;;
  *) echo "usage: sub1417.sh precheck | stage | render KEY SEED RECIPE UNET" >&2; exit 5 ;;
esac
exec timeout 900 "$R/tt-project/harness/bin/ttp" lock exabox -- "$X" ssh 'bash -s' <<S
set -e
st=\$(sinfo -h -N -n $NODE -o %T | head -1)
case "\$st" in idle | mixed | allocated) ;; *) echo "refused: node $NODE is \$st"; exit 4 ;; esac
other=\$(bash $T/bin/others1417.sh $NODE pending | head -1)
[ -z "\$other" ] || echo "waiting for $NODE besides us: \$other" >&2
[ $polite = 0 ] || [ -z "\$other" ] || { echo "refused: the last piece stepped aside and another user's job still waits for $NODE: \$other"; exit 4; }
$pre
bash /data/smarton/fasth3/bin/fh-submit.sh --mode cpu --dir $dir --node $NODE --part $PART --time $MIN --name $name $ref --purpose "$purpose"
S
