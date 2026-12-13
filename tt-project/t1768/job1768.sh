#!/bin/bash
# t1768, box side (yyz2-d30u08, from t1735/job1735d.sh; build a29b7b89691c: the tip's build differs only by the profiler terminate at mesh close): one device job of HyperFlow 8 reference-to-video on the tip tree.
#   job1768.sh <tag> <budget s 150..570> <label> <served|off> [seeds] [frames]
# served: serving's HyperFlow keys. off: those plus every speed default of ours off (the hfo list of t1419/run1419.sh).
# Exit 0: all seeds done. 7: stopped at a clip boundary or by the budget (send again). 75: box not free. Else: failed.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; L=${3:?label}; MODE=${4:?served|off}; SEEDS=${5:-42,43,44}; FRAMES=${6:-243}
START=$(date +%s)
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1768; B=$T/build-a29b7b89691c; W=$T/tree-cbe00d7cae34; DRV=$Q/drive1768.py
AD=$T/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
[ "$(hostname -s)" = bh-glx-803-d30u08 ] || { echo "job1768: not yyz2-d30u08"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "budget 150..570"; exit 2; }
case $TAG$L in *[!A-Za-z0-9_-]*) echo "tag/label chars"; exit 2 ;; esac
case $SEEDS$FRAMES in *[!0-9,]*) echo "seeds/frames chars"; exit 2 ;; esac
case $MODE in
served) X="" ;;
off) X="MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_DECODER_MM_FIDELITY=HiFi4 MINIMAX_H3_PROMPT_REUSE=0" ;;
*) echo "mode served|off"; exit 2 ;;
esac
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "HOLD or NOT-USABLE"; exit 75; }
for f in $DRV $Q/in/sheet.jpg $Q/in/first.jpg $Q/in/prompt_h3.txt $W/COMMIT $W/pytest.ini $B/build_Release/lib $AD \
  $T/models/minimax-h3/transformer_ref $T/models/minimax-h3/text_encoder $T/models/minimax-h3/vae $T/models/minimax-h3/audio_vae $T/venv/bin/python; do
  [ -e $f ] || { echo "missing $f"; exit 3; }
done
[ "$(cut -c1-12 $W/COMMIT)" = cbe00d7cae34 ] || { echo "tree"; exit 3; }
[ "$(sha256sum $Q/in/sheet.jpg | cut -c1-16)" = 22166a0e46e56efb ] || { echo "sheet sha"; exit 3; }
[ "$(sha256sum $Q/in/first.jpg | cut -c1-16)" = 809c50a1d4167126 ] || { echo "first sha"; exit 3; }
mkdir -p $T/jobs/$TAG $Q/cwd $Q/out/$L $T/tmp/job $T/cache/jit $T/cache/dit $T/home
exec 9> $T/job.lock; flock -n 9 || { echo "another job holds job.lock"; exit 75; }
N=$(ls /dev/tenstorrent 2> /dev/null | grep -c '^[0-9]'); [ "$N" = 32 ] || { echo "CHIPS: $N of 32; nothing opened"; exit 4; }
holders() { local d p; for d in /proc/[0-9]*; do p=${d#/proc/}; [ "$p" != $$ ] || continue; ls -l $d/fd 2> /dev/null | grep -q /dev/tenstorrent && echo "open $p $(tr '\0' ' ' < $d/cmdline | cut -c1-100)"; done; return 0; }
H=$(holders); [ -z "$H" ] || { echo "chips held: $H" | head -n 4; exit 75; }
O=$Q/out/$L; DL=$((START + BUDGET - 30)); left=$((DL - $(date +%s))); rm -f $O/stop
PYT="$T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1768"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
echo "job1768 $TAG label $L mode $MODE seeds $SEEDS frames $FRAMES budget $BUDGET load $(cut -d' ' -f1 /proc/loadavg) log $RUNLOG"
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT HUP; trap ':' PIPE
( cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp/job LANG=C.UTF-8 \
  LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B TT_METAL_KERNEL_PATH=$W PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TT_METAL_CACHE=$T/cache/jit TT_DIT_CACHE_DIR=$T/cache/dit \
  MINIMAX_H3_MODEL_PATH=$T/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 \
  MINIMAX_H3_DIT_FSDP=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 $X \
  T1768_ROOT=$O T1768_IN=$Q/in T1768_ADAPTER=$AD T1768_SEEDS=$SEEDS T1768_FRAMES=$FRAMES T1768_DEADLINE=$DL T1768_ARM=$L T1768_SHA=cbe00d7cae34 \
  nice -n 5 timeout --foreground $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?
[ $STOP = 1 ] && { wait $PID; rc=$?; }
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -E "T1768 (ROW|loaded|stops)" $RUNLOG | cut -c1-400
tail -n 20 $RUNLOG | cut -c1-300
echo "job1768 $TAG rc $rc after $(($(date +%s) - START)) s load $(cut -d' ' -f1 /proc/loadavg)"
[ -e $O/done ] && exit 0
{ [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
exit 6
