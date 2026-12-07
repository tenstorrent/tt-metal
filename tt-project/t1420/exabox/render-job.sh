#!/bin/bash
# task 1420: one piece of the CPU reference render of the authors' HyperFlow code (seed from job.env) on an exabox node's
# CPUs, fp32, dense attention in query-row chunks. Resumable: ref1420.py keeps forwardNN.pt after each forward and replays
# them, so a requeued job goes on where the last one stopped. The toolkit ends it at FH_DEADLINE.
# Others first: before each forward after this job's first, ref1420.py asks yield1420.sh whether a job that is not FastH3's
# waits for this node (or the node is being drained); if so the job ends with exit 75 and the chain queues the next piece
# five minutes later, behind it. Exit 6: too little memory. Exit 75: stepped aside.
set -uo pipefail
T=/data/smarton/fasth3/t1420; SEED=${SEED:-44}; OUT=$T/ref-s$SEED
W=/data/smarton/fasth3/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
mkdir -p $T/home $T/run $OUT; cd $T/run
echo "[1420] $(hostname) $(date -u +%FT%TZ) nproc $(nproc) seed $SEED deadline ${FH_DEADLINE:-none}"
free -g | sed -n 2p
[ -e $OUT/DONE ] && { echo "[1420] $OUT/DONE exists: nothing to do"; exit 0; }
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$avail" -ge 170 ] || { echo "[1420] refused: $avail GB available; the render holds about 141 GB beside the page cache"; exit 6; }
CORES=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l); THREADS=${THREADS:-$CORES}
[ "$THREADS" -le "$(nproc)" ] || THREADS=$(nproc)
echo "[1420] $CORES cores, $THREADS threads, $avail GB available"
NODE=${SLURMD_NODENAME:-$(hostname -s)}; echo $NODE > $OUT/node; echo $$ > $OUT/pid
YIELD="env SQUEUE=$(command -v squeue) SINFO=$(command -v sinfo) SCONTROL=$(command -v scontrol) ${SLURM_CONF:+SLURM_CONF=$SLURM_CONF} bash $T/bin/yield1420.sh $NODE"
who=$($YIELD); echo "[1420] yield check at the start: rc $? ${who:-nobody waits} (0 a job waits, 1 none, 2 the queue could not be read)"
exec env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  $T/venv/bin/python -I $T/bin/ref1420.py r1 --out $OUT --prompt-file $T/in/ex4-prompt.txt \
  --hyperflow-src $T/src-hyperflow/repo/src --model $T/model --weights $W --image $T/in/ex4-first.png --seed $SEED \
  --height 768 --width 1344 --num-frames 107 --lift-min-duration --threads $THREADS --noise-dir $T/noise-s$SEED \
  --block-progress 4 --yield-cmd "$YIELD"
