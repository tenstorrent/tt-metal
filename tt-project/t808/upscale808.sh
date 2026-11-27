#!/bin/bash
# t808 host step (CPU only, no device): upscale808.py over every saved low-res latent that has no upscale yet.
# Two processes at a time, 8 threads each, at the lowest priority (blx04 has 32 cores and serves users).
#   upscale808.sh            upscale what is missing; writes upscale.done (exit code) in the task folder
#   upscale808.sh time <T>   only time random latents, alone: 8 frames at normal priority (the clean cost per
#                            processed frame, about 90 s), then T frames at the lowest priority (an upper figure)
# Start with `ttp detach <name> --cores 16 -- bash upscale808.sh`, never while a t808 device job is timing.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t808
WGT=$R/weights/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
up() { nice -n ${NICE:-19} python -I $D/upscale808.py $WGT $R/lat --threads 8 "$@"; }
if [ "$1" = time ]; then NICE=0 up --time-frames 8 || exit $?; up --time-frames ${2:?frames}; exit $?; fi
M=$D/upscale.done; rm -f $M
up --shard 0/2 & a=$!
up --shard 1/2 & b=$!
wait $a; ra=$?; wait $b; rb=$?
rc=$((ra > rb ? ra : rb))
left=$(for f in $R/lat/lowres_*.npy; do [ -e $R/lat/up_${f##*/lowres_} ] || echo $f; done | wc -l)
[ $left = 0 ] || rc=$((rc ? rc : 1))
echo "upscale808: rc=$rc missing=$left $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST')"
ttp progress report $([ $rc = 0 ] && echo result || echo failure) --key t808-upscale "upscales rc=$rc missing=$left" || true
echo $rc > $M; exit $rc
