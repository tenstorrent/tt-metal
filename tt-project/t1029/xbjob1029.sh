#!/bin/bash
# t1029, exabox node, CPU only (no device, no hugepages): the torch fp32 reference's forward $FWD from the device's own
# input (ref1029.py run --from-step), continued from its block checkpoint, as one fh-submit.sh --mode cpu job of at most
# 30 minutes. Exit 0: tf$FWD.pt is there; 75: out of time, checkpoint kept (the chain submits the next job); 32: the
# node has under 100 G available (not started); 33: stopped by the memory watch below. job.env sets FWD.
T=/data/smarton/fasth3/t1029; Y=$T/tf$FWD; CK=/data/smarton/fasth3/models/10eros-max/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors
[ -s $Y/tf$FWD.pt ] && { echo "tf$FWD.pt is there"; exit 0; }
[ -f $CK.ok ] || { echo "no checked checkpoint"; exit 34; }
memg=$(awk '/^MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
echo "$(hostname) MemAvailable $memg G, $(nproc) cpus, load $(cut -d' ' -f1-3 /proc/loadavg), deadline in $((FH_DEADLINE - $(date +%s))) s"
[ "$memg" -ge 100 ] || { echo "under 100 G available (the run holds about 91 G): not started"; exit 32; }
source /data/smarton/fasth3/python_env/bin/activate
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 REF_CKPT_EVERY=5 REF_DEADLINE=$((FH_DEADLINE - 30)) REF_SUB=1:$Y/sub1.pt
cd $T/src || exit 35
python -u ref1029.py run --pr $T/src/pr --tree $T/src/tree --models $T/src/models --ckpt $CK --embeds $Y/emb_dev.pt \
  --seed 6 --frames 107 --from-step $FWD --state $Y/in$FWD.pt --only-step --out $Y --threads 48 --pool 48 --rows 20 &
p=$!
# the node's memory is not ours to exhaust: end the run while 3 G is still available
while kill -0 $p 2>/dev/null; do
  m=$(awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  [ "$m" -ge 3000 ] || { echo "MemAvailable $m MB: stopping the run"; kill $p; sleep 5; kill -9 $p 2>/dev/null; wait $p; exit 33; }
  sleep 5
done
wait $p; rc=$?
echo "ref1029.py rc $rc; $(ls -la $Y | tr '\n' ' ')"; exit $rc
