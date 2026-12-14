#!/bin/bash
# stage-c31-1792.sh rig|weights|start|state: a CPU render of the authors' Flash code for task 1792 on yyz2-c31u02
# (CPU only). Folder /mnt/raid/smarton/fasth3-t1792 there (job1792.sh takes no other), ledger entry 10237, end
# 08:30 PST 12-14: nothing may run there past it. No device use, no sudo, no credentials on the box.
# Not while `ttp machines status yyz2-c31u02` shows a hold (hold 42 until 01:15 PST 12-14: Quad's reboots).
#   rig      folder + rig (the stage of the second queue, current scripts), manifest check
#   weights  fl2va_bf16 (26 GB) and the MiniMax-H3 parts (10.4 GB) into lane/models: the box fetches each
#            *.safetensors itself from its public origin (the .url file beside it in $W; no token), and the copy
#            lane checks size and sha256 against our file; only the small files cross the bridge. Minutes.
#   start    queue2-1792.sh with JOBS2 (default fl:4:bfloat16), CPUS (default 8-31), 24 threads, nice 19
#   state    one line of where the render is
set -euo pipefail
R=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/flash-authors-ref
T=/mnt/raid/smarton/fasth3-t1792; B=yyz2-c31u02; L=$T/lane; TTP=$R/tt-project/harness/bin/ttp
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"; RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
S2=$D/stage-d35/fasth3-t1792; W=$D/stage-c31-w
FW=/home/smarton/fasth3/data/flash/fl2va_bf16; H3=/home/smarton/models/minimax-h3
UF=https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/main/fl2va_bf16; UH=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main
t() { date +%H:%M:%S; }
case ${1:?rig, weights, start or state} in
rig)
  (cd $S2 && sha256sum -c --quiet MANIFEST.sha256)
  timeout 60 $SSH $B "[ ! -e $T ] || [ \"\$(ls $T)\" = lane ] || { echo 'STOP: the folder holds more than lane/'; exit 7; }; mkdir -p $T $L/models/flash $L/models/minimax-h3 && df -h --output=avail /mnt/raid | tail -1"
  echo "$(t) rig copy starts"; $TTP copy -- rsync -a -e "$RS" $S2/ $B:$T/; echo "$(t) rig copy ended"
  timeout 300 $SSH $B "set -e; cd $T; sha256sum -c --quiet MANIFEST.sha256; echo 'box copy matches the manifest'" ;;
weights)
  # $W: links to our files with a .url file beside each big one (the origin the box fetches from)
  mkdir -p $W/fl2va_bf16 $W/vae $W/audio_vae
  for f in $FW/*; do ln -sfn $f $W/fl2va_bf16/; done
  for p in vae audio_vae; do for f in $H3/$p/*; do ln -sfn $(readlink -f $f) $W/$p/$(basename $f); done; done
  for f in $W/fl2va_bf16/*.safetensors; do echo $UF/$(basename $f) > $f.url; done
  for p in vae audio_vae; do for f in $W/$p/*.safetensors; do echo $UH/$p/$(basename $f) > $f.url; done; done
  cd $R; echo "$(t) fl2va_bf16 starts"
  $TTP copy -- rsync -aL -e "$RS" $W/fl2va_bf16/config.json $W/fl2va_bf16/diffusion_pytorch_model.safetensors.index.json $W/fl2va_bf16/hyperflow_h3_flash_transformer.py $W/fl2va_bf16/diffusion_pytorch_model-0000[1-6]-of-00006.safetensors $B:$L/models/flash/fl2va_bf16/
  echo "$(t) fl2va_bf16 ended; H3 parts start"
  $TTP copy -- rsync -aL -e "$RS" $W/vae/config.json $W/vae/diffusion_pytorch_model.safetensors.index.json $W/vae/diffusion_pytorch_model-0000[123]-of-00003.safetensors $B:$L/models/minimax-h3/vae/
  $TTP copy -- rsync -aL -e "$RS" $W/audio_vae/config.json $W/audio_vae/diffusion_pytorch_model.safetensors $B:$L/models/minimax-h3/audio_vae/
  (cd $H3 && $TTP copy -- rsync -aL -e "$RS" audio_scheduler processor scheduler tokenizer model_index.json $B:$L/models/minimax-h3/)
  echo "$(t) H3 parts ended" ;;
start)
  J=${JOBS2:-fl:4:bfloat16}; C=${CPUS:-8-31}
  timeout 120 $SSH $B "set -e; cd $T; mkdir -p detach; cd detach
    [ ! -e queue.pid ] || [ ! -d /proc/\$(cat queue.pid) ] || { echo 'STOP: a queue runs here already'; exit 9; }
    { LANE=$L CPUS=$C THREADS=24 JOBS2='$J' setsid nohup bash $T/bin/queue2-1792.sh > queue2.out 2>&1 < /dev/null & }
    sleep 20; echo \"queue pid \$(cat queue.pid)\"; tail -2 queue.log; tail -c 600 ref-*.log | tr '\r' '\n' | tail -4 | cut -c1-200" ;;
state)
  timeout 60 $SSH $B "cd $T; uptime | sed 's/.*load/load/'; tail -2 detach/queue.log 2> /dev/null; cat detach/queue.rc 2> /dev/null; for d in ref-*; do [ -d \$d ] && echo \"\$d forwards \$(ls \$d/forward??.pt 2> /dev/null | wc -l) done \$([ -e \$d/DONE ] && echo yes || echo no)\"; done; tail -c 400 detach/ref-*.log 2> /dev/null | tr '\r' '\n' | tail -2 | cut -c1-200" ;;
*) echo "rig, weights, start or state"; exit 2 ;;
esac
