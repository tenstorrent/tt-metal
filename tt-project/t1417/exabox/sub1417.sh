#!/bin/bash
# task 1417: submits one exabox cpu job through the project's toolkit (fh-submit.sh) over the shared connection, under the
# exabox lock; prints the toolkit's job=<id> line. Called by chain_job in exa1417.sh.  sub1417.sh stage | render KEY SEED RECIPE UNET
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; E=$R/tt-project/t1417/exabox; X=$R/tt-project/harness/bin/fasth3-exabox-conn; T=/data/smarton/fasth3/t1417
NODE=$(cat "$E/node" 2> /dev/null)
# coordinator, 23:57 PST 12-06: only these two nodes, never another node or partition
case "$NODE" in bh-glx-120-a07u02 | bh-glx-120-a07u08) ;; *) echo "refused: exabox/node must name bh-glx-120-a07u02 or bh-glx-120-a07u08" >&2; exit 5 ;; esac
MIN=$(cat "$E/minutes" 2> /dev/null || echo 30)
kind=$1; shift
case $kind in
  stage)
    dir=$T/jobs/stage; name=t1417-stage; purpose="task 1417 staging: venv with CPU torch, weights from Hugging Face with sha256 checks"
    pre="chmod +x $dir/job.sh" ;;
  render)
    key=$1; seed=$2; recipe=$3; unet=$4; dir=$T/jobs/$key; name=t1417-s$seed-$recipe; purpose="task 1417 ComfyUI CPU render piece: $key"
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
  *) echo "usage: sub1417.sh stage | render KEY SEED RECIPE UNET" >&2; exit 5 ;;
esac
exec timeout 900 "$R/tt-project/harness/bin/ttp" lock exabox -- "$X" ssh 'bash -s' <<S
set -e
st=\$(sinfo -h -N -n $NODE -o %T | head -1)
case "\$st" in idle | mixed | allocated) ;; *) echo "refused: node $NODE is \$st"; exit 4 ;; esac
other=\$(squeue -h -t PD -w $NODE -o %u | grep -v "^\$USER\$" | head -1)
[ -z "\$other" ] || { echo "refused: a job of \$other is pending for $NODE and goes first"; exit 4; }
$pre
bash /data/smarton/fasth3/bin/fh-submit.sh --mode cpu --dir $dir --node $NODE --time $MIN --name $name --purpose "$purpose"
S
