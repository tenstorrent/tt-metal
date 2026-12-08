#!/bin/bash
# Task 1491: one blx04 broker job = one or more BLOCKS of HyperFlow Flash clips, each block its own process (the
# fidelity switches are read when the model is built), on a copy of task 1474's tree a918af9bf47e (port head
# 5335e68f5e7e + the block-table floor switch) over task 1442's build. From tt-project/t1474/run1474.sh; it writes
# only under /home/smarton/fasth3/data/t1491 (tree copy, kernel cache copy, out, tmp).
#
# Usage: run1491.sh <budget s, at most 570>|check <label>=<plan> [<label>=<plan> ...]
#   label  dn<k>  dense with task 1474's fixes: fit512 lengths + MINIMAX_H3_AGMM_TABLE_FLOOR=1 (arm Dn)
#          lo<k>  Dn + MINIMAX_H3_SDPA_MM_FIDELITY=lofi   (arm L)
#          qk<k>  Dn + MINIMAX_H3_QKV_MM_FIDELITY=lofi    (arm Q)
#          ff<k>  Dn + MINIMAX_H3_FF_UP_MM_FIDELITY=lofi  (arm F)
#          dd<k>  task 1474's plain dense D;  dl<k>  D + MINIMAX_H3_SDPA_MM_FIDELITY=lofi
#          pr<k>  Dn under the streaming profiler (own kernel cache jit_prof, ops CSV, teardown watch)
#                 the clip stops when the audio section starts; host FIFOs of 32 MiB keep the mesh close under about 130 s
#   plan   the driver's tokens, comma separated (tt-project/t1474/PLAN10.txt), e.g. wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44
# T1205_COLLECT=1: CPU only, pytest --collect-only of the driver in the tree copy (the start proof before a submit).
# Blocks run in the order given; a block whose clips are all on disk is skipped by the driver in seconds (resume).
# Exit 0: every block kept its plan. 7: resumable (clock, signal, plan not all kept). 6: a test failed. 2/3: bad input.
set -uo pipefail
BUDGET=${1:?budget or check}; shift; [ $# -ge 1 ] || { echo "T1491_INPUT no block"; exit 2; }
START=$(date +%s)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1444; Q=/home/smarton/fasth3/data/t1491; D=$P/t1491
SHA=a918af9bf47e5077f2d26b62c66bc87dbfeaef59
B=$P/worktrees/t1442-build; BUILD=$(cat $P/t1442/COMMIT.build 2>/dev/null)
[ "$(cat $P/t1442/build1442.done 2>/dev/null)" = 0 ] || { echo "T1491_INPUT task 1442's build is not finished clean"; exit 3; }
W=$Q/tree-${SHA:0:12}
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || { echo "T1491_INPUT budget $BUDGET over 570"; exit 2; }
want=$(cat $W/COMMIT 2>/dev/null); [ "$want" = "$SHA" ] || { echo "T1491_INPUT no tree copy of $SHA at $W"; exit 3; }
git -C $B diff --quiet $want -- ttnn tt_metal || { echo "T1491_INPUT build worktree sources differ from $want"; exit 3; }
git -C $B diff --quiet $BUILD $want -- ttnn tt_metal ':!ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels' || { echo "T1491_INPUT the build $BUILD differs from $want outside kernels"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
unset CI SLURM_JOB_ID MINIMAX_H3_TOPOLOGY MINIMAX_H3_LINE_FABRIC
unset H3_VAE_TILE_OVERLAP H3_SOL_ATTN H3_SOL_PRESET H3_SOL_TAU H3_SOL_DENSE_STEPS H3_SOL_DENSE_LAYERS H3_SOL_SINKS H3_SOL_POOLED \
  H3_TRANSFORMER_FILE H3_TRANSFORMER_LAYOUT H3_STEPS MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS \
  H3_VAE_ASSEMBLE_BESIDE_DECODE H3_SOL_COUNT_LOWRES MINIMAX_H3_LOWRES_STEPS MINIMAX_H3_LOWRES_SCALE \
  TT_DIT_HOST_BUFFER_POOL_MB TT_DIT_HOST_BUFFER_SPARES MINIMAX_H3_LORA_PATH MINIMAX_H3_LORA_STRENGTH \
  MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_AGMM_MODE MINIMAX_H3_FF_UP_MM_FIDELITY \
  MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_TABLE_FLOOR MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 MINIMAX_H3_AGMM_PIN_7168_1344 \
  MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS MINIMAX_H3_STEP_CACHE TT_DIT_CACHE_VERIFY TT_DIT_CACHE_RECLAIM_SUPERSEDED \
  H3_VAE_DECODER_MM_FIDELITY MINIMAX_H3_FOLD_NORM_WEIGHT LTX_EXPORT_PRESET LTX_EXPORT_CRF LTX_EXPORT_LOSSLESS \
  MINIMAX_H3_SAMPLER H3_SOL_DENSE_JOB H3_SOL_DENSE_STEPS_JOB MINIMAX_H3_REFINE_STEPS MINIMAX_H3_REFINE_DENOISE \
  MINIMAX_H3_LOWRES_UPSCALE MINIMAX_H3_LOWRES_UPSCALER MINIMAX_H3_PROMPT_REUSE MINIMAX_H3_FIRST_LATENT_HOLD \
  MINIMAX_H3_ADALN_MIXED_TILES TT_DIT_SPLIT_LOAD TT_DIT_HOST_WEIGHT_CACHE TT_DIT_WARM_BUILD_ONLY H3_VAE_ENCODER_BF16 \
  MINIMAX_H3_DRAM_PROBE MINIMAX_H3_ALLOW_DOWNLOAD T1474_VSA T1474_LADDER T1205_FIRST T1205_OPT \
  TT_METAL_STREAMING_PROFILER TT_METAL_STREAMING_PROFILER_OPS_CSV TT_METAL_STREAMING_PROFILER_ZONE_CSV \
  TT_METAL_STREAMING_PROFILER_TRACY TTNN_OP_PROFILER TRACY_PORT TT_METAL_DEVICE_PROFILER TT_METAL_STREAMING_PROFILER_FIFO_MB \
  TT_METAL_STREAMING_PROFILER_DRAM_MB TT_METAL_STREAMING_PROFILER_SYNC_EVENTS T1491_PROF_STOP
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=/home/smarton/fasth3/data/flash
DRIVER=$D/drive_flash1491.py
export T1205_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
E=$TT_DIT_CACHE_DIR/minimax-h3
F=$MINIMAX_H3_FLASH_PATH/fl2va_bf16
DIG=$(cat $F/config.json $F/diffusion_pytorch_model.safetensors.index.json | sha256sum | cut -c1-12)
LEAF=$E/transformer_resident_adaln_flash_fl2va_bf16_$DIG/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
HLEAF=$E/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
ENC=$E/vae_encoder_t1_h256_w256_taps1_pxnorm_cin14c8c9dc/TP1_0_mesh4x8_fp32_cc8aae6680162
export T1205_CASES=/home/smarton/fasth3/data/t1474/cases.json T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png
for f in $T1205_ADAPTER $LEAF $HLEAF $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/text_encoder \
  $E/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP $E/vae_decoder_t7_h16_w16_pxdenorm/TP1_0_mesh4x8_fp32_c42e2d98bd5de \
  $E/audio_decoder_split-full_pack5x2-6x4_pp_act-fused_wp3/TP1_0_mesh4x8_fp32 $ENC \
  $T1205_CASES $T1205_FRAME $T1205_END $Q/jit $Q/jit.copied $DRIVER; do
  [ -e "$f" ] || { echo "T1491_INPUT missing $f"; exit 3; }
done
[ -z "$(find $TT_DIT_CACHE_DIR -maxdepth 4 -xtype l 2>/dev/null | head -1)" ] || { echo "T1491_INPUT broken link under $TT_DIT_CACHE_DIR"; exit 3; }
grep -q '^# READY1205' $DRIVER || { echo "T1491_INPUT the driver $DRIVER is not ready"; exit 3; }

arm() {  # the load-time switches of a label, exported (called inside a block's subshell)
  export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 TT_METAL_CACHE=$Q/jit
  case $1 in
  dn[0-9]*) export T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 ;;
  lo[0-9]*) export T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
  qk[0-9]*) export T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 MINIMAX_H3_QKV_MM_FIDELITY=lofi ;;
  ff[0-9]*) export T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 MINIMAX_H3_FF_UP_MM_FIDELITY=lofi ;;
  dd[0-9]*) ;;
  dl[0-9]*) export MINIMAX_H3_SDPA_MM_FIDELITY=lofi ;;
  pr[0-9]*) export T1474_LADDER=fit512 MINIMAX_H3_AGMM_TABLE_FLOOR=1 TT_METAL_CACHE=$Q/jit_prof TT_METAL_STREAMING_PROFILER=1 \
      TT_METAL_STREAMING_PROFILER_OPS_CSV=$Q/out/$1/ops.${T1205_JOB:-nojob}.csv T1491_PROF=$D/prof1491.py \
      TT_METAL_STREAMING_PROFILER_FIFO_MB=32 ;;  # 288 host FIFOs: the close decodes at most 7/8 of them, about 4 s per MiB
  *) return 2 ;;
  esac
  [ -d "$TT_METAL_CACHE" ] || return 3
}
sw() { env | grep -E '^(H3_SOL|MINIMAX_H3_(AGMM|QKV|FF_UP|SDPA|STEP_CACHE|ADALN|LOWRES|PROMPT|DYNAMIC)|H3_VAE_DECODER|LTX_TRACED|T1474_LADDER|TT_METAL_STREAMING|TT_METAL_CACHE|T1491_PROF)' | sort | tr '\n' ' '; }

for b in "$@"; do
  L=${b%%=*}; PL=${b#*=}; [ "$L" != "$b" ] && [ -n "$PL" ] || { echo "T1491_INPUT block '$b' is not <label>=<plan>"; exit 2; }
  (arm $L) || { echo "T1491_INPUT unknown label $L or its kernel cache is missing"; exit 2; }
done
if [ "$BUDGET" = check ]; then
  for b in "$@"; do (arm ${b%%=*}; echo "T1491 check ok: ${b%%=*} on $SHA, build $BUILD, plan ${b#*=}, flash leaf $DIG, load switches $(sw)"); done
  exit 0
fi
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names with the test's own mesh parameters, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_collect.py
  cp $DRIVER $DRV; rc=0
  for b in "$@"; do
    (arm ${b%%=*}; cd $Q/tmp && T1205_ROOT=$Q/tmp/collect T1205_LABEL=${b%%=*} T1205_PLAN=${b#*=} T1205_DEADLINE=0 \
      python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  done
  rm -f $DRV; exit $rc
fi

STOP=; trap 'STOP=1; echo "T1491 signal: no further block starts"' TERM INT
export T1205_SHA=$want T1205_DEADLINE=$((START + BUDGET - 40)) T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
worst=0
for b in "$@"; do
  L=${b%%=*}; PL=${b#*=}; O=$Q/out/$L
  left=$((START + BUDGET - $(date +%s)))
  if [ -n "$STOP" ] || [ $left -lt 150 ]; then echo "T1491 $L: not started ($left s left${STOP:+, signal}): resumable"; [ $worst = 6 ] || worst=7; continue; fi
  mkdir -p $O/home $Q/tmp
  (
    arm $L; cd $O || exit 3
    rm -f $O/stopped $O/done
    export HOME=$O/home T1205_ROOT=$O T1205_LABEL=$L T1205_PLAN=$PL
    echo "T1491 load start $L: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB start $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt
    printf '%s=%s\n' LABEL "$L" SHA "$SHA" left "$left" job "$T1205_JOB" cache "$TT_DIT_CACHE_DIR" plan "$PL" load_switches "$(sw)"
    DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1205_${L}_job.py
    cp $DRIVER $DRV
    hb=
    if [ -n "${TT_METAL_STREAMING_PROFILER_OPS_CSV:-}" ]; then  # the CSV is written at mesh close, minutes with no other output
      ( while sleep 30; do echo "T1491 watch $(date +%T): ops csv $(stat -c %s "$TT_METAL_STREAMING_PROFILER_OPS_CSV" 2>/dev/null || echo 0) bytes"; done ) &
      hb=$!
    fi
    timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
    prc=${PIPESTATUS[0]}
    [ -z "$hb" ] || kill $hb 2>/dev/null
    rm -f $DRV
    echo "T1491 load end $L: $(uptime | sed 's/^ *//')"; echo "$T1205_JOB end $(date +%s) $(cut -d' ' -f1-3 /proc/loadavg)" >> $O/load.txt
    if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
      if [ -e $O/done ]; then echo "T1491 $L: ok"; exit 0; fi
      echo "T1491 $L: the test passed but the plan is not all kept ($(cat $O/stopped 2>/dev/null)): resumable"; exit 7
    elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
      echo "T1491 $L: stopped by the clock or a signal (rc $prc): resumable"; exit 7
    elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log; then
      echo "T1491 $L: cut by the test's own timeout (rc $prc): resumable"; exit 7
    fi
    echo "T1491 $L: the test failed (rc $prc)"; exit 6
  )
  rc=$?
  [ $rc = 0 ] || { [ $rc = 7 ] && [ $worst != 6 ] && worst=7 || worst=6; }
  [ $rc != 6 ] || break
done
echo "T1491 job: exit $worst"
exit $worst
