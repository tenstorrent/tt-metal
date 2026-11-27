#!/bin/bash
# t808 host step (CPU only, no device): upscale808.py over every saved low-res latent that has no upscale yet.
# The first one runs alone (the clean 8-thread time of one clip), the rest two processes at a time, 8 threads each.
#   upscale808.sh            upscale what is missing; writes upscale.done (exit code) in the task folder
#   upscale808.sh time <T>   only time a random latent of T frames, alone
# Start with `ttp detach <name> --cores 16 -- bash upscale808.sh`, never while a t808 device job is timing.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t808
WGT=$R/weights/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
up() { nice -n 5 python -I $D/upscale808.py $WGT $R/lat --threads 8 "$@"; }
if [ "$1" = time ]; then up --time-frames ${2:?frames}; exit $?; fi
M=$D/upscale.done; rm -f $M
up --limit 1; rc=$?
if [ $rc = 0 ]; then
  up --shard 0/2 & a=$!
  up --shard 1/2 & b=$!
  wait $a; ra=$?; wait $b; rb=$?
  rc=$((ra > rb ? ra : rb))
fi
left=$(for f in $R/lat/lowres_*.npy; do [ -e $R/lat/up_${f##*/lowres_} ] || echo $f; done | wc -l)
[ $left = 0 ] || rc=$((rc ? rc : 1))
echo "upscale808: rc=$rc missing=$left $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')"
ttp progress report $([ $rc = 0 ] && echo result || echo failure) --key t808-upscale "upscales rc=$rc missing=$left" || true
echo $rc > $M; exit $rc
