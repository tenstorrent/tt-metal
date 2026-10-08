#!/bin/bash
# t247 broker job on blx01. MODE=test: the cache-key test against the pre-fix build (t238/b @34a571c5f47,
# read-only) and the fixed build (t247/b). MODE=decode: DiffVAE default decode, seed 0, fixed build.
set -o pipefail
F=/var/tmp/fasth3; T=$F/t247; MODE=$1; O=$2; mkdir -p $O $F/tmp; L=$O/run.log
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$F/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=$F/home/.cache/huggingface
source $F/t48/python_env/bin/activate
export HF_HUB_OFFLINE=1 TT_METAL_CACHE=$F/cache/tt-metal-cache
use() { export TT_METAL_HOME=$1 PYTHONPATH=$1:$1/ttnn:$1/tools; echo "[t247] build $1 @ $(git -C $1 rev-parse --short=11 HEAD)" | tee -a $L; }
K=test_program_cache_keys_on_compile_time_inputs
OPTS=(-o "addopts=--import-mode=importlib -vvs -rA" -p no:cacheprovider)
rc=0
if [ "$MODE" = test ]; then
  use $F/t238/b; cd $T/pre
  timeout 270 python -m pytest -c $F/t238/b/pytest.ini "${OPTS[@]}" -p conftest $T/pre/test_neighborhood_sdpa.py -k $K 2>&1 | tee -a $L
  echo "[t247] PRE_FIX_RC=${PIPESTATUS[0]}" | tee -a $L
  use $T/b; cd $T/b
  timeout 270 python -m pytest "${OPTS[@]}" models/tt_dit/tests/unit/test_neighborhood_sdpa.py -k $K 2>&1 | tee -a $L
  rc=${PIPESTATUS[0]}; echo "[t247] POST_FIX_RC=$rc" | tee -a $L
else
  use $T/b; cd $O
  export DIFFVAE_CHECKPOINT=/mnt/MLPerf/huggingface/hub/models--Lightricks--LTX-2.5/snapshots/28dac7acdc1f78a70e98687db261a949754f8941/vae/ltx-2.5-video-vae-bf16.safetensors
  unset DIFFVAE_S5_2D DIFFVAE_NA_KEY_PHASE DIFFVAE_GNA_STRIDE DIFFVAE_NA_BRICK DIFFVAE_S5_LEAN DIFFVAE_NA_GATHER_REPHASE DIFFVAE_S5_PACKED_LANES DIFFVAE_TRACED DIFFVAE_NA_APPROX_EXP DIFFVAE_NA_FIDELITY
  ARMS=def SEEDS=0 HOST_SEEDS=0 timeout 240 python -u $T/drv/decode246.py $F/diffvae/latents $O 2>&1 | tee -a $L
  rc=${PIPESTATUS[0]}
fi
echo "T247_EXIT=$rc" | tee -a $L
exit $rc
