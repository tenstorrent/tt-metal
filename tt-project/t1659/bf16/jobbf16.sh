#!/bin/bash
# jobbf16.sh [tag]: task 1659's bf16 forward 1 of arm lxr-fl (base H3 + LightX2V ref2v v1.0, references, seed 44) on a
# CPU host: the authors' code with the transformer in their own bf16 mode, the same request and inputs as the fp32
# reference of task 1542. Host CPUs only, nice 19, no chip access. It uses task 1659's environment and model files on
# this box read-only, through links, so that no command line of this job holds the name of that folder: the HyperFlow
# chain's look then counts this job as another render and waits for it. The tag `bf16ref1542.py` on the command line
# makes that count hold from the first second.
# Exits: 0 forward 1 kept (DONE), 75 left after a saved state (stop file), 76 not started now (memory, or the HyperFlow
# render runs here: one render per host), other: an error.
set -u
T=$(cd "$(dirname "$0")/.." && pwd)
case $T in /mnt/raid/smarton/fasth3-c21u08/cpubf16) ;; *) echo "jobbf16: wrong folder $T"; exit 2 ;; esac
H=/mnt/raid/smarton/fasth3-c21u08/cpu1659
OUT=$T/bf16-lxr-fl-s44
CPUS=${CPUS:-40-63}; THREADS=${THREADS:-24}; NEED_GB=${NEED_GB:-200}
LX=minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
PARTS="audio_scheduler audio_vae processor scheduler tokenizer vae text_encoder transformer_ref"
say() { echo "[jobbf16 $(date -u +%FT%TZ)] $*"; }
hyperflow() {  # 0 when task 1659's HyperFlow job (its job shell or its render) runs on this host
  local p c
  for p in /proc/[0-9]*; do
    c=$( { tr '\0' ' ' < $p/cmdline; } 2> /dev/null) || continue
    case $c in "bash "*bin/job1659.sh*|*"bin/python -I "*bin/ref1659.py*) return 0 ;; esac
  done
  return 1
}
mkdir -p $T/home $T/run $T/model $OUT; cd $T/run
[ -e $OUT/DONE ] && { say "forward 1 is kept already"; exit 0; }
if [ ! -e $T/setup.ok ]; then
  (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256) || { say "the staged files do not match the manifest"; exit 3; }
  [ -x $H/venv/bin/python ] && [ -e $H/setup.ok ] || { say "task 1659's environment at $H is not there"; exit 3; }
  ln -sfn $H/venv $T/venv
  for c in $PARTS model_index.json; do
    [ -e $H/dl-minimax-h3/$c ] || { say "no $c in $H/dl-minimax-h3"; exit 3; }
    ln -sfn $H/dl-minimax-h3/$c $T/model/$c
  done
  cp $T/bin/modular_model_index.json $T/model/
  ln -sfn $T/lx/$LX $T/weights.safetensors
  # the text stage's state of the fp32 reference: the same text inputs, and no text encoder run here
  for f in text-state.pt text.json; do [ -e $OUT/$f ] || cp $T/in/$f $OUT/$f; done
  echo "venv=$H/venv model=$H/dl-minimax-h3 weights=$T/lx/$LX" > $T/setup.ok
fi
[ "$(nproc --all)" -ge 32 ] || { say "under 32 CPUs"; exit 3; }
avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
[ "${avail:-0}" -ge "$NEED_GB" ] || { say "$avail GB of memory available, under $NEED_GB: not starting"; exit 76; }
if [ -e $T/stop ] && [ ! -s $T/stop ]; then say "an owner's empty stop file is there: not starting"; exit 75; fi
sleep 20  # a start of the HyperFlow job in the same seconds shows by now
hyperflow && { say "task 1659's HyperFlow job runs here: one render per host, not starting"; exit 76; }
rm -f $T/stop
echo $$ > $OUT/pid; hostname -s > $OUT/node
setsid nohup bash $T/bin/guardbf16.sh $$ >> $T/guard.log 2>&1 < /dev/null &
say "start: forward 1 in bf16, $THREADS threads on CPUs $CPUS, $avail GB available"
exec nice -n 19 taskset -c $CPUS env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
  GLIBC_TUNABLES=glibc.malloc.hugetlb=1 $T/venv/bin/python -I $T/bin/bf16ref1542.py --stage run --out $OUT \
  --prompt-file $T/in/ex4-prompt.txt --model $T/model --weights $T/weights.safetensors --seed 44 --height 768 --width 1344 \
  --num-frames 243 --first $T/in/anchor-first.png --last $T/in/anchor-last.png --arm-json $T/in/arm.json --threads $THREADS \
  --stop-file $T/stop --bf16 1 --stop-after-forward 1
