#!/bin/bash
# t498 A/B arm (g15blx02 broker, -t 600, unmeasured): the repo's standard LTX-2.5 e2e test, unmodified, on the t498 worktree
# (origin/ltx-rt f6547442b30 + df0b2742038 encoder warning/env), C++ build from the t313 worktree (same C++ as f6547442b30).
# LTX_VERSION=2.5 LTX25_DIFFVAE=0, MLPerf 28dac7ac snapshot (DiT, upsampler, audio VAE); video VAE = local 2.3 distilled-1.1
# conv VAE (no 2.5 conv file on this box; same in both arms). Defaults otherwise: 8+3, 1088x1920, 145 frames, seed 10.
# Arm old: stale MLPerf text encoder (default path). Arm new: LTX25_TEXT_ENCODER_PATH = Aug-17 file (sha ef724361...).
# plug498 saves the prompt embeddings. Usage: run498.sh old|new
set -o pipefail
ARM=${1:?arm}; P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t498; W=$P/worktrees/t498; B=$P/worktrees/t313; OUT=$D/out_$ARM
WANT=df0b2742038; NEW=/home/smarton/fasth3/data/t498/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
avail=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "$avail" -ge 150 ] || { echo "[t498] /home ${avail}G free < 150G"; exit 5; }
gb=$(timeout 120 du -sxBG $D | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t498] $D ${gb}G > 20G"; exit 5; }
rm -rf $OUT; mkdir -p $OUT $D/tmp
export TMPDIR=$D/tmp HF_HUB_OFFLINE=1 T498_EMB_DIR=$OUT
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools:$D/plug PYTHONDONTWRITEBYTECODE=1 TT_METAL_CACHE=$D/jit
export LTX_VERSION=2.5 LTX25_DIFFVAE=0 RUN_VBENCH=0 RUN_CLIP=0 LTX_OUT_DIR=$OUT
export LTX25_VIDEO_VAE=/home/sulphur/hf/hub/models--Lightricks--LTX-2.3/snapshots/76730e634e70a28f4e8d51f5e29c08e40e2d8e74/ltx-2.3-22b-distilled-1.1.safetensors
# the test's skip gate checks the 2.3 checkpoint even for LTX_VERSION=2.5 (the 2.5 branch does not read it)
export LTX_CHECKPOINT=$LTX25_VIDEO_VAE
unset TT_DIT_CACHE_DIR LTX25_ROOT LTX25_TEXT_ENCODER_PATH LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY \
  LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS LTX_TRACED LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS \
  LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS LTX25_TEXT_STACK NUM_FRAMES HEIGHT WIDTH FPS DIFFVAE_SLAB_FRAMES
case $ARM in old) ;; new) export LTX25_TEXT_ENCODER_PATH=$NEW;; *) echo "[t498] bad arm $ARM"; exit 3;; esac
cd $OUT || exit 3
T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
{ echo "[t498] arm=$ARM host=$(hostname) commit=$(git -C $W rev-parse --short=11 $WANT) $(date -u '+%F %T') UTC"
  env | grep -E '^(LTX|TT_|HF_|PYTHONPATH|LD_LIBRARY_PATH|RUN_|T498)' | sort; } | tee run.log
[ "$(git -C $W diff --stat $WANT HEAD -- . ':!tt-project' ':!NOTES.md' ':!tmp' | wc -l)" = 0 ] || { echo "[t498] tree differs from $WANT" | tee -a run.log; exit 3; }
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $LTX25_VIDEO_VAE $T $NEW; do [ -r $f ] || { echo "[t498] missing $f" | tee -a run.log; exit 3; }; done
T0=$(date +%s)
timeout --foreground -k 10 580 python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider -p plug498 --timeout=560 \
  "$T::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True]" 2>&1 | tee -a run.log; rc=${PIPESTATUS[0]}
echo "[t498] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
for mp4 in ltx_av_fast_*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum ltx_av_fast_*.mp4 2>/dev/null | tee -a run.log
[ "$rc" = 0 ] && ! grep -qE "^=+ 1 passed" run.log && { echo "[t498] test did not pass (skipped?)" | tee -a run.log; rc=6; }
echo "T498_EXIT=$rc" | tee -a run.log
exit $rc
