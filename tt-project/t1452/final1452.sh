#!/bin/bash
# FastH3 task 1452: the mechanical part of the compare, after the chain rendered the clip on yyz2-d35u08 (rc 0):
# the box's picked frames (CPU only, nice 19, under our own job lock so no device job of ours runs beside it),
# the record and the picked frames brought back (about 4 MB, never the 376 MB yuv), the rows against the blx04 twin.
#   final1452.sh CHAIN_RC_FILE      output: /home/smarton/fasth3/data/t1452/final.out (box.npz, box.json, pair.jpg there)
# It opens no device. Exit 0 rows written, 3 the chain did not end 0, 5 a step failed 3 times.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin; BOX=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452; N=srv-ex4fl-10-f4-eu-s44
D=/home/smarton/fasth3/data/t1452; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
RCF=${1:?the chain rc file}
mkdir -p $D
exec > $D/final.out 2>&1
echo "final1452 $(TZ=America/Los_Angeles date '+%H:%M PST 12-07')"
[ "$(head -c 4 "$RCF" 2> /dev/null | tr -cd 0-9)" = 0 ] || { echo "chain rc not 0: nothing to compare"; exit 3; }
three() {  # a step, up to 3 tries 20 s apart (the access bridge drops for under a minute now and then)
  local i
  for i in 1 2 3; do "$@" && return 0; echo "try $i failed: $1 $2"; sleep 20; done
  return 1
}
three timeout 280 $P/ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "cd $T && ls -la out/srv/ | cut -c1-110 && flock -n $T/job.lock nice -n 19 taskset -c 16-19 $T/venv/bin/python -I $T/bin/cmp1452.py pick $T/out/srv/$N.yuv $T/out/box.npz && ls -la $T/out/box.npz && uptime" < /dev/null || exit 5
three timeout 120 scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/box.npz $D/box.npz || exit 5
three timeout 60 scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/srv/$N.json $D/box.json || exit 5
$PY -I - <<PYEOF
import json
a = json.load(open("/home/smarton/fasth3/data/t1422/out/srv/$N.json")); b = json.load(open("$D/box.json"))
for k in ("noise_sha256", "prompt_sha256", "weights", "latent_shape", "latent_sha256", "crc32", "frames", "forwards", "sampler",
          "video_sigmas", "size", "seconds", "first_stage", "dense_flags", "request_env", "warnings", "upscale_log"):
    x, y = a.get(k), b.get(k)
    print("record %-14s %s | twin %s%s" % (k, "same" if x == y else "DIFFERS", json.dumps(x)[:150], "" if x == y else " | box " + json.dumps(y)[:150]))
print("box only (that box's seconds, not a result beside blx04 rows): host %s render_s %s program_cache_misses %s" % (
    b.get("host"), b.get("render_s"), b.get("program_cache_misses")))
PYEOF
$P/fasth3-cpu $PY -I tt-project/t1452/cmp1452.py rows $D/twin.npz $D/box.npz $D/pair.jpg || exit 5
echo "final1452 done $(TZ=America/Los_Angeles date '+%H:%M PST')"
