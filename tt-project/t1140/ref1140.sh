#!/bin/bash
# ref1140.sh: the authors' side of Sulphur 3 + LightX2V on CPU (spec step 6). It runs task #1124's ref1124.py (the
# official Diffusers MiniMax-H3 modular pipeline, fp32; read only, as are its venv and inputs) with --model the
# Sulphur 3 folder copy, at 448x256, 124 frames, the hedgehog start frame and seed 44: the same arguments as #1124's
# base H3 reference /home/smarton/fasth3/data/t1124/ref-ex4-lx, so the two differ in the transformer only and start
# from the same noise. It writes only under /home/smarton/fasth3/data/t1140/ref-s3lx-ex4 and its exit code to
# ref1140.done beside this script (tell1140.sh's JUDGE ref line). A killed run is started again the same way: the
# forwards on disk are replayed. Memory as #1124's refrun.sh: it starts only with 140 + 100 GB of MemAvailable
# (exit 75), is the kernel's first pick if memory runs out, and ends itself under 40 GB (exit 75, forwards kept).
# One process, 4 threads, nice 19, cores 16-23 (fasth3-cpu).
# Launch: ttp detach ref1140 --step none --cores 4 --mem-gb 140 -- bash tt-project/t1140/ref1140.sh
set -u
D=$(cd "$(dirname "$0")" && pwd)
T=/home/smarton/fasth3/data/t1124
OUT=/home/smarton/fasth3/data/t1140/ref-s3lx-ex4
M=/home/smarton/models/sulphur-3/h3-layout
W=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
free_gb() { awk '/^MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
rc=75
[ ! -e $D/ref1140.done ] || mv $D/ref1140.done $D/ref1140.done.prev
trap 'echo $rc > $D/ref1140.done.tmp && mv $D/ref1140.done.tmp $D/ref1140.done' EXIT
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$OUT" && cd "$OUT" || { rc=2; exit 2; }
[ "$(free_gb)" -ge 240 ] || { echo "ref1140 $(now): $(free_gb) GB of host memory available, under 140 + 100 GB: not started" >&2; exit 75; }
echo "ref1140 $(now): starting with $(free_gb) GB of host memory available" >&2
FASTH3_CPU_THREADS=4 /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu $T/venv-ref/bin/python -I \
  /home/smarton/fasth3/tt-metal/tt-project/t1124/ref1124.py r3 --out "$OUT" --model "$M" --prompt-file $T/ex4-prompt.txt \
  --hyperflow-src $T/src-gh-hyperflow/repo/src --weights "$W" --image $T/ex4-first-448x256.png \
  --num-frames 124 --seed 44 --threads 4 &
PID=$!
echo 1000 > /proc/$PID/oom_score_adj 2>/dev/null
trap 'kill -TERM $PID 2>/dev/null' TERM INT
while kill -0 $PID 2>/dev/null; do
  sleep 5
  have=$(free_gb)
  if [ "$have" -lt 40 ] && kill -0 $PID 2>/dev/null; then
    echo "ref1140 $(now): $have GB of host memory available, under 40 GB: this run ends itself, its forwards on disk are kept" >&2
    kill -TERM $PID 2>/dev/null; sleep 10; kill -KILL $PID 2>/dev/null; wait $PID 2>/dev/null
    exit 75
  fi
done
wait $PID; rc=$?
echo "ref1140 $(now): ended $rc" >&2
exit $rc
