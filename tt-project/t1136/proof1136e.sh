#!/bin/bash
# proof1136e.sh: the device proof of task #1136's float32 VAE encoder (commit 08063d8f1f23 = job 132's tree
# e1d48ddcc360 + the pipeline change), the task's third and last blx04 job: the lxe chain (LightX2V arm a from job
# 132's start noise, chained arm b if the time allows), then the reads on the CPU, one process at a time through
# fasth3-cpu: after1136.py lxe (facts, fits, sheets -> device-lxe.txt) and enc_bias.py (the device-encoded latent
# against the CPU encode -> stage-c-latent-fp32.txt). proof1136e.done ends the wait. No measure of speed runs here.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" c1136lxe -- bash proof1136e.sh
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1136; P=/home/smarton/fasth3/tt-metal/tt-project
O=/home/smarton/fasth3/private/darkening; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
PROOF=08063d8f1f235a219339c580d19f10b25077e8ba; NAME=lxe-ex4s-10-f4-a-s44
rm -f $D/proof1136e.done
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
T1136_SHA=$PROOF bash $D/chain1136.sh c1136lxe lxe ex4s-10-f4-a-s44 ex4s-10-f4-b-s44 1; echo "chain rc=$? marker $(cat $D/c1136lxe.done 2>/dev/null) $(now)"
mkdir -p $R/tmp; cd $R/tmp
if [ -e $R/out/lxe/$NAME.json ]; then
  $P/harness/bin/fasth3-cpu $PY -I -B $D/after1136.py lxe > $O/device-lxe.txt.tmp 2>&1; echo "after1136.py rc=$? $(now)"
  mv $O/device-lxe.txt.tmp $O/device-lxe.txt
  { echo "float32 encoder (commit ${PROOF:0:12}), blx04 job $(sort -u $D/c1136lxe.ran 2>/dev/null | tr '\n' ' '); the bfloat16 encoder's figures: stage-c-latent.txt"
    grep -ho '"vae_encoder_dtype": "[^"]*"' $R/out/lxe/setup.jsonl | sort -u
    $P/harness/bin/fasth3-cpu $PY -I -B $D/enc_bias.py $R/stage_e_lxe $R/out/lxe $NAME; } > $O/stage-c-latent-fp32.txt.tmp 2>&1; echo "enc_bias.py rc=$? $(now)"
  mv $O/stage-c-latent-fp32.txt.tmp $O/stage-c-latent-fp32.txt
else
  echo "no $NAME.json under $R/out/lxe: no reads"
fi
echo "done $(now)" > $D/proof1136e.done
