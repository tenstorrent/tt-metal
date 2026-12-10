#!/bin/bash
# t924, box side (a lane folder): fetch Sol-H3-VAE's one weights file from public Hugging Face, judged by its sha256.
# No token: an empty HOME and HF_HOME of this task's own, implicit tokens off; nothing of the account's login is read.
# No device, no lock, nice 19. Ends with a line WEIGHTS_OK or WEIGHTS_BAD; DONE-weights marks a whole file.
set -u
T=$(cd "$(dirname "$0")/.." && pwd); Y=$T/t924
case $T in */fasth3-[a-z0-9]*) ;; *) echo "box924: $T is no lane folder"; exit 2 ;; esac
F=sol_h3_vae.safetensors; SUM=8658f1e85b5997c4ba716406a2f148bfa36cf97d4d5fcd402c7bd341f54e77a1
mkdir -p $Y/weights $Y/hf-home || exit 3
exec 8> $Y/fetch.lock
flock -n 8 || { echo "box924: a fetch runs already"; exit 0; }
if [ ! -e $Y/DONE-weights ]; then
  for i in 1 2 3; do
    env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Y/hf-home HF_HOME=$Y/hf-home HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
      HF_HUB_DISABLE_TELEMETRY=1 LANG=C.UTF-8 ${https_proxy:+https_proxy=$https_proxy} ${HTTPS_PROXY:+HTTPS_PROXY=$HTTPS_PROXY} \
      ${no_proxy:+no_proxy=$no_proxy} \
      timeout 1500 nice -n 19 ionice -c3 $T/venv/bin/hf download Efficient-Large-Model/Sol-H3-VAE $F \
      --local-dir $Y/weights --max-workers 4 > $Y/fetch.log 2>&1 && break
    echo "box924: fetch try $i ended with $?: $(tail -n 1 $Y/fetch.log | cut -c1-200)"
    sleep 20
  done
  got=$(nice -n 19 sha256sum $Y/weights/$F 2> /dev/null | cut -d' ' -f1)
  [ "$got" = $SUM ] || { echo "box924: WEIGHTS_BAD sha256 ${got:-none}"; exit 1; }
  touch $Y/DONE-weights
fi
echo "box924: WEIGHTS_OK $(stat -c %s $Y/weights/$F) bytes"
