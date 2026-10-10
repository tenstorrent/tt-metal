#!/bin/bash
# t349 broker job on blx01 (4x8): one profiled LTX-2.5 conv VAE decode, 1080p 145 frames (latent 128x19x34x60,
# diffvae/latents/seed0.pt), real 2.5 conv VAE weights. Device part only: tracy-capture + the test; the report is
# built off-device by drv349.sh. Build: t349/b, built by drv349b.sh at ttp/t48-ltx25-integrated ba3636df5ee (has #337/#339).
if [ -z "$INNER" ]; then
  INNER=1 setsid bash "$0" "$@" & PG=$!
  trap 'kill -TERM -- -$PG 2>/dev/null; sleep 5; kill -KILL -- -$PG 2>/dev/null' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT
  wait $PG; exit $?
fi
set -o pipefail
exec > >(tee -a /var/tmp/fasth3/t349/run.log) 2>&1
F=/var/tmp/fasth3; V=$F/t349; B=$V/b; LOGS=$V/prof/.logs
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 70 ] || { echo "[t349] df / $use% > 70%"; exit 5; }
gb=$(timeout 120 du -sxBG $F | cut -f1 | tr -dc 0-9); [ "${gb:-999}" -le 150 ] || { echo "[t349] $F ${gb}G > 150G"; exit 5; }
mkdir -p $F/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$B PYTHONPATH=$B:$B/ttnn:$B/tools
export VAE_CKPT=$F/models/ltx-2.5/vae/ltx-2.5-video-vae-conv-bf16.safetensors AB_LATENT=$F/diffvae/latents/seed0.pt
export LTX_FUSE_YUV_OUTPUT=1 LTX_PIN_CORES=0
export TT_METAL_CACHE=$V/jit TT_METAL_PROFILER_DIR=$V/prof TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_DEVICE_PROFILER=1
TF=$B/models/tt_dit/tests/models/ltx/test_vae_ltx_prof_4x8.py
for f in $VAE_CKPT $AB_LATENT $TF $B/ttnn/ttnn/_ttnn.so $B/build/bin/tracy-capture; do
  [ -r $f ] || { echo "[t349] missing $f"; exit 3; }
done
rm -rf $V/prof && mkdir -p $LOGS
cd $B || exit 6
echo "[t349] start $(date -u +%FT%TZ) host $(hostname)"
PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
$B/build/bin/tracy-capture -o $LOGS/tracy_profile_log_host.tracy -f -p $PORT &
CAP=$!
T0=$(date +%s)
# -r sets TTNN_OP_PROFILER: without it no host op data is recorded and the report is device-only (job 448).
TRACY_PORT=$PORT timeout 220 python -m tracy -p -r -v --no-capture-tool -o $V/prof \
  -m pytest -c $B/pytest.ini --rootdir=$B -sv -p no:cacheprovider --timeout=200 $TF
rc=$?
echo "[t349] test rc=$rc wall $(( $(date +%s) - T0 )) s $(date -u +%FT%TZ)"
for _ in $(seq 30); do kill -0 $CAP 2>/dev/null || break; sleep 1; done
kill $CAP 2>/dev/null; wait $CAP 2>/dev/null
ls -la $LOGS
echo "T349_EXIT=$rc"
exit $rc
