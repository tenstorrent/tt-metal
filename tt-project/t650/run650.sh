#!/bin/bash
# t650 blx04 broker job (one per cell): LTX traced replay (gen 1) on a bh 2x4 submesh.
# Usage: run650.sh <mode> <tree>; tree = a worktree name under tt-project/worktrees (e.g. t650-3528, t645, t650),
# checked against /home/smarton/fasth3/data/t650/COMMIT_<tree> (refused if its HEAD moved).
# Extra env for a cell: /home/smarton/fasth3/data/t650/ENV_<cell> (K=V lines), cell = <mode>-<tree>[-<tag>] given as $3.
#   unit    : models/tt_dit/tests/unit/test_conv3d_residual.py (fused cases + the halo fallback cases)
#   e25s    : LTX-2.5 1080p 6 s e2e on a 2x4 submesh of the galaxy (bh_4x8sub2x4sp1tp0 = cs04's bh_2x4sp1tp0 params), defaults
#   e25soff : the same with LTX_VAE_FUSE_RESIDUAL=0
#   e23s    : LTX-2.3 1080p e2e on the 2x4 submesh, defaults
#   e25g    : LTX-2.5 1080p 6 s e2e on 4x8 (bh_4x8sp1tp0_ring), defaults
# No timing is reported or compared (user #335 pause); outputs: mp4 md5s and a still frame per mp4.
set -o pipefail
MODE=${1:?mode}; TREE=${2:?tree}; CELL=${3:-$MODE-$TREE}; R=/home/smarton/fasth3/data/t650; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/$TREE
T0=$(date +%s); case $MODE in unit) B=585;; *) B=1190;; esac; END=$((T0 + ${T650_BUDGET:-$B}))
# e2e budget 1190 s: every job ends itself by 1200 s (coordinator 16:32 PST); the broker hard limit is 1500 s.
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t650] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t650] ~/fasth3/data ${gb}G"; exit 5; }
want=$(cat $R/COMMIT_$TREE); have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t650] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit RUN_VBENCH=0 RUN_CLIP=0
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_AB_ENV LTX_E2E_EXTRA_REPLAYS \
  LTX_FRESH_PROMPTS NUM_FRAMES HEIGHT WIDTH FPS LTX_DUMP_FRAMES LTX_YUV_EXPORT LTX_ASYNC_EXPORT LTX25_DIFFVAE \
  LTX_VAE_FUSE_RESIDUAL LTX_VAE_FOLD_D2S LTX_FUSE_YUV_OUTPUT LTX_VAE_FUSE_UNPATCH LTX_VAE_T2_BLOCKINGS LTX_AUDIO_OVERLAP
L25=/home/smarton/fasth3/data/ltx25
T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
case $MODE in
  unit) SEL="$W/models/tt_dit/tests/unit/test_conv3d_residual.py";;
  e25s|e25soff|e23s) SEL="$T::test_pipeline_distilled[blackhole-bh_4x8sub2x4sp1tp0-True]";;
  e25g) SEL="$T::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True]";;
  *) echo "[t650] bad mode $MODE"; exit 3;;
esac
case $MODE in
  e23*) export HF_HOME=/home/sulphur/hf
        export LTX_CHECKPOINT=/home/sulphur/hf/hub/models--Lightricks--LTX-2.3/snapshots/76730e634e70a28f4e8d51f5e29c08e40e2d8e74/ltx-2.3-22b-distilled-1.1.safetensors;;
  e25*) export LTX_VERSION=2.5 LTX25_DIFFVAE=0 LTX25_VAE_FALLBACK_23=1 LTX25_ROOT=$L25 LTX25_VIDEO_VAE=$L25/vae/ltx-2.5-video-vae-conv-bf16.safetensors
        export LTX_CHECKPOINT=$L25/vae/ltx-2.5-video-vae-conv-bf16.safetensors;;
esac
case $MODE in *off) export LTX_VAE_FUSE_RESIDUAL=0;; esac
if [ -r $R/ENV_$CELL ]; then set -a; . $R/ENV_$CELL; set +a; fi
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so ${LTX_CHECKPOINT:-$T}; do [ -r $f ] || { echo "[t650] missing $f"; exit 3; }; done
OUT=$R/out_$CELL; rm -rf $OUT; mkdir -p $OUT $R/tmp; cd $OUT || exit 3
export LTX_OUT_DIR=$OUT
left=$((END - $(date +%s)))
echo "[t650] cell=$CELL mode=$MODE host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(LTX|TT_|HF_|PYTHONPATH|RUN_|SEED)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) $SEL 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t650] mode $MODE rc=$prc" | tee -a run.log
for mp4 in ltx_av_fast_*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum ltx_av_fast_*.mp4 2>/dev/null | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ [0-9]+ passed" run.log && ! grep -qE "^=+ .*(failed|error)" run.log; then echo "T650_EXIT=0"; exit 0; fi
echo "[t650] mode $MODE did not pass" | tee -a run.log; echo "T650_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
