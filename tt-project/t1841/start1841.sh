#!/bin/bash
# start1841.sh: on yyz2-d30u08, wait (at most 3 h, one look a minute, no CPU use) until the box set-up is done and the
# text state has arrived and hashes to SEED.sha256 (its 168 MB copy waits its turn in the shared copy queue), then
# become the render job. Nothing is started while it waits.
T=$(cd "$(dirname "$0")/.." && pwd); cd $T || exit 3
for i in $(seq 180); do
  if [ -e $T/setup.ok ] && [ -s $T/SEED.sha256 ] && sha256sum -c --quiet SEED.sha256 > /dev/null 2>&1; then
    echo "[start1841 $(date -u +%FT%TZ)] set-up and text state are here after $((i - 1)) min: starting the render"
    exec bash $T/bin/job1841.sh
  fi
  [ -e $T/stop ] && [ ! -s $T/stop ] && { echo "[start1841] an empty stop file is here: leaving"; exit 75; }
  sleep 60
done
echo "[start1841 $(date -u +%FT%TZ)] STOP: after 3 h set-up.ok or the text state is still missing"; exit 6
