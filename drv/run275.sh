#!/bin/bash
# t275 job (blx01 broker): C++ t272/b @cae4b52657d (t48 C++ minus the NA hash-only fix, moot with one
# arm per process); python overlay $T/src/<SRC>. ONE process per arm.
# Args: SRC MODE OUT [ARMLIST]
#   MODE=prof : arm "tree" (decode261.py deep tree, default config) then arm "dev" (det-only device profile)
#   MODE=ab   : ARMLIST "name:K=V,K=V ..." timed decodes + host-noise refs per arm (decode261.py)
set -o pipefail
F=/var/tmp/fasth3; T=$F/t275; B=$F/t272/b; SRC=$1; MODE=$2; O=$3; ARMLIST=$4; mkdir -p $O; L=$O/run.log
mkdir -p $F/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=$F/home/.cache/huggingface
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$B PYTHONPATH=$T/src/$SRC:$B:$B/ttnn:$B/tools HF_HUB_OFFLINE=1 TT_METAL_CACHE=$F/cache/tt-metal-cache
for v in $(env | sed -n 's/^\(DIFFVAE_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export DIFFVAE_CHECKPOINT=/mnt/MLPerf/huggingface/hub/models--Lightricks--LTX-2.5/snapshots/28dac7acdc1f78a70e98687db261a949754f8941/vae/ltx-2.5-video-vae-bf16.safetensors
head=$(git -C $B rev-parse --short=11 HEAD)
echo "[t275] host=$(hostname) $(date -u '+%F %T') UTC build=$head src=$SRC mode=$MODE arms=$ARMLIST" | tee -a $L
[ "$head" = cae4b52657d ] || { echo "T275_EXIT=9" | tee -a $L; exit 9; }
[ -d $T/src/$SRC/models/tt_dit ] || { echo "T275_EXIT=8" | tee -a $L; exit 8; }
cd $O
rc=0
run() { local name=$1 to=$2; shift 2; local T0=$(date +%s)
  timeout $to "$@" 2>&1 | tee -a $L; local r=${PIPESTATUS[0]}
  echo "[t275] arm=$name rc=$r process wall $(($(date +%s) - T0)) s" | tee -a $L; [ $r = 0 ] || rc=$r; }
if [ "$MODE" = prof ]; then
  SEEDS=0 HOST_SEEDS= ARM=tree ARM_ENV= PROFILE=1 run tree 200 python -u $T/drv/decode261.py $F/diffvae/latents $O
  run dev 330 python -m tracy -r -p -v -o $O/devprof $T/drv/prof275.py $F/diffvae/latents
else
  for a in $ARMLIST; do
    name=${a%%:*}; envs=${a#*:}; [ "$envs" = "$a" ] && envs=
    SEEDS=0,1 HOST_SEEDS=0,1 ARM=$name ARM_ENV=$envs PROFILE=0 run $name 280 python -u $T/drv/decode261.py $F/diffvae/latents $O
  done
fi
echo "T275_EXIT=$rc" | tee -a $L
exit $rc
