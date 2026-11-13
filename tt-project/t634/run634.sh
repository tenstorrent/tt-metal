#!/bin/bash
# t634 blx04 broker job (one per mode): device checks for landing FastH3's LTX VAE/export changes on ltx-rt.
# Tree: the t634 worktree at T634_COMMIT (built by t634-build3; refused if HEAD moved).
#   unit   : the commits' own device unit tests (conv3d residual epilogue, rgb_to_yuv patchified input, vol2col ring guard)
#   e23on  : standard LTX-2.3 e2e (test_pipeline_distilled bh_4x8sp1tp0_ring), branch defaults (all new changes on)
#   e23off : same, with every new change switched off by its env flag
#   e25on / e25off : the same for LTX_VERSION=2.5 (2.5 conv VAE, bare-key split file)
# No timing is reported or compared (user #335 pause); outputs: mp4 md5s and a still frame per mp4.
set -o pipefail
MODE=${1:?mode}; R=/home/smarton/fasth3/data/t634; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t641  # #641: the port onto merged ltx-rt
T0=$(date +%s); case $MODE in unit) B=585;; *) B=1785;; esac; END=$((T0 + ${T634_BUDGET:-$B}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t634] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t634] ~/fasth3/data ${gb}G"; exit 5; }
want=$(cat $R/T634_COMMIT); have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t634] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit RUN_VBENCH=0 RUN_CLIP=0
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_AB_ENV LTX_E2E_EXTRA_REPLAYS \
  LTX_FRESH_PROMPTS NUM_FRAMES HEIGHT WIDTH FPS LTX_DUMP_FRAMES LTX_YUV_EXPORT LTX_ASYNC_EXPORT LTX25_DIFFVAE \
  LTX_VAE_FUSE_RESIDUAL LTX_VAE_FOLD_D2S LTX_FUSE_YUV_OUTPUT LTX_VAE_FUSE_UNPATCH LTX_VAE_T2_BLOCKINGS LTX_AUDIO_OVERLAP
# No TT_DIT_CACHE_DIR: on ltx-rt a cache miss publishes after fold_gate_on_device released the unfused
# Q/QKV and gate weights (attention_ltx.py:688-691, cache.py:224), so the save fails "parameter has no data".
OFF="LTX_VAE_FUSE_RESIDUAL=0 LTX_VAE_FOLD_D2S=0 LTX_FUSE_YUV_OUTPUT=0 LTX_VAE_FUSE_UNPATCH=0 LTX_VAE_T2_BLOCKINGS=0 LTX_AUDIO_OVERLAP=0"
L25=/home/smarton/fasth3/data/ltx25
T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
case $MODE in
  unit) U=$W/models/tt_dit/tests/unit; SEL="$U/test_conv3d_residual.py $U/test_conv3d_depth_to_space.py $U/test_rgb_to_yuv_patch_input.py $U/test_conv3d_vol2col_ring.py";;
  e23on|e23off|e25on|e25off) SEL="$T::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True]";;
  *) echo "[t634] bad mode $MODE"; exit 3;;
esac
case $MODE in
  e23*) export HF_HOME=/home/sulphur/hf
        export LTX_CHECKPOINT=/home/sulphur/hf/hub/models--Lightricks--LTX-2.3/snapshots/76730e634e70a28f4e8d51f5e29c08e40e2d8e74/ltx-2.3-22b-distilled-1.1.safetensors;;
  e25*) export LTX_VERSION=2.5 LTX25_DIFFVAE=0 LTX25_ROOT=$L25 LTX25_VIDEO_VAE=$L25/vae/ltx-2.5-video-vae-conv-bf16.safetensors
        export LTX_CHECKPOINT=$L25/vae/ltx-2.5-video-vae-conv-bf16.safetensors;;
esac
case $MODE in *off) export $OFF;; esac
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so ${LTX_CHECKPOINT:-$T}; do [ -r $f ] || { echo "[t634] missing $f"; exit 3; }; done
OUT=$R/out_$MODE; rm -rf $OUT; mkdir -p $OUT $R/tmp; cd $OUT || exit 3
export LTX_OUT_DIR=$OUT
left=$((END - $(date +%s)))
echo "[t634] mode=$MODE host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(LTX|TT_|HF_|PYTHONPATH|RUN_|SEED)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) $SEL 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t634] mode $MODE rc=$prc" | tee -a run.log
for mp4 in ltx_av_fast_*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum ltx_av_fast_*.mp4 2>/dev/null | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ [0-9]+ passed" run.log && ! grep -qE "^=+ .*(failed|error)" run.log; then echo "T634_EXIT=0"; exit 0; fi
echo "[t634] mode $MODE did not pass" | tee -a run.log; echo "T634_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
