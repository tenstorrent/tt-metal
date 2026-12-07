#!/bin/bash
# task 1420 pre-check on an exabox node (cpu mode, minutes): CPUs and memory a job gets, python, the Hugging Face route,
# the weights the render reads against blx04's sha256 list, and a --dry of the runner (imports, blocks; loads no model).
set -uo pipefail
T=/data/smarton/fasth3/t1420
W=/data/smarton/fasth3/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
echo "host $(hostname) $(date -u +%FT%TZ)"; echo "nproc $(nproc) mask $(taskset -cp $$ | sed 's/.*: //')"
lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket'
free -g | sed -n 1,2p; grep -E 'HugePages_(Total|Free)|Hugepagesize' /proc/meminfo
echo "hf route: $(curl -s -o /dev/null -m 10 -w '%{http_code}' https://huggingface.co/api/models/MiniMaxAI/MiniMax-H3 || echo fail)"
$T/venv/bin/python -I -c 'import sys, torch, diffusers; print("python", sys.version.split()[0], "torch", torch.__version__, "diffusers", diffusers.__version__, "threads", torch.get_num_threads())' || exit 7
t=$(date +%s); cd $T/model || exit 7
bad=$(grep -v ' \./text_encoder/\| \./transformer_ref/' $T/bin/SHA256SUMS.h3 | xargs -P 8 -d '\n' -I{} sh -c 'echo "{}" | sha256sum -c - 2>&1' | grep -vc ': OK$')
n=$(grep -vc ' \./text_encoder/\| \./transformer_ref/' $T/bin/SHA256SUMS.h3)
echo "weights: $n files of the H3 model checked against blx04's SHA256SUMS, $bad not OK, $(( $(date +%s) - t )) s"
echo "9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447  $W" | sha256sum -c - || bad=$((bad + 1))
for f in video audio condition; do sha256sum $T/noise-s44/$f.pt | cut -c1-16; done | tr '\n' ' '; echo "(start noise seed 44: video audio condition)"
mkdir -p $T/home $T/run; cd $T/run
env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 $T/venv/bin/python -I $T/bin/ref1420.py r1 --dry --out $T/dry-precheck \
  --prompt-file $T/in/ex4-prompt.txt --hyperflow-src $T/src-hyperflow/repo/src --model $T/model --weights $W \
  --image $T/in/ex4-first.png --seed 44 --height 768 --width 1344 --num-frames 107 --lift-min-duration --threads 4 \
  --noise-dir $T/noise-s44 2>&1 | tail -8 | cut -c1-300
rc=${PIPESTATUS[0]}; echo "dry rc $rc; weights not OK $bad"
# the step-aside check as the render runs it (env -i, /bin/sh): 0 a job waits, 1 none; 2 = the queue cannot be read from here
NODE=${SLURMD_NODENAME:-$(hostname -s)}
who=$(env -i PATH=/usr/bin:/bin HOME=$T/home LANG=C.UTF-8 sh -c "env SQUEUE=$(command -v squeue) SINFO=$(command -v sinfo) SCONTROL=$(command -v scontrol) ${SLURM_CONF:+SLURM_CONF=$SLURM_CONF} bash $T/bin/yield1420.sh $NODE"); yrc=$?
echo "yield check on $NODE: rc $yrc ${who:-nobody waits}"
[ "$rc" = 0 ] && [ "$bad" = 0 ] && [ "$yrc" -le 1 ] && echo "PRECHECK PASS" || { echo "PRECHECK FAIL"; exit 8; }
