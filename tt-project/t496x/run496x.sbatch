#!/bin/bash
# t496 device job on one exabox dit BH Galaxy: copy the weights to node-local disk (host only, before any device
# open), lint e2e496.sh on this node, then the one standard LTX-2.3 e2e smoke test. Submit only through submit496.sh.
#SBATCH -J smarton-fasth3-t496
#SBATCH -N 1
#SBATCH -o /data/smarton/fasth3/t496/slurm-%j.out
set -o pipefail
F=/data/smarton/fasth3; T=$F/t496; W=$T/src; L=/home/$USER/fasth3/t496
R=$T/out-$SLURM_JOB_ID; RC=$T/job-$SLURM_JOB_ID.rc
trap 'rc=$?; cp $L/out/run.log $L/out/*.mp4 $R/ 2>/dev/null; rm -rf $L; echo "JOB_RC=$rc $(date -u +%FT%TZ)" > $RC' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT
log() { echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $R; rm -rf $L
log "start node=$(hostname) job=$SLURM_JOB_ID head=$(git -C $W rev-parse HEAD)"
avail=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); [ "$avail" -ge 300 ] || { log "/data free ${avail}G"; exit 5; }
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { log "/ at $use%"; exit 5; }
mkdir -p $L; lf=$(df --output=avail -BG $L | tail -1 | tr -dc 0-9); log "node-local $L free ${lf}G"
[ "$lf" -ge 110 ] || { log "node-local free ${lf}G < 110G"; exit 5; }
nd=$(ls /dev/tenstorrent 2>/dev/null | wc -l); [ "$nd" -ge 32 ] || { log "$nd devices"; exit 4; }
[ -f $W/ttnn/ttnn/_ttnn.so ] || { log "$W not built"; exit 3; }
t0=$(date +%s); timeout 720 bash $T/cp496.sh $L || { log "weight copy failed"; exit 6; }
log "weight copy $(( $(date +%s) - t0 )) s"
bash $T/lint.sh --device --workdir $T --timeout 600 t496 bash $T/e2e496.sh $L > $R/lint.log 2>&1 || { log "node lint refused"; exit 5; }
bash $T/e2e496.sh $L
