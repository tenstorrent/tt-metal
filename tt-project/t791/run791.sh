#!/bin/bash
# t791 blx04 broker job: one config per job, ends itself before 600 s (T791_BUDGET 570), resumes from its out folder.
#   run791.sh <snap> ops <op> <rows>                                           one op's ms per call (test_t791_ops.py)
#                                                                              -> $R/ops_<snap>/<op>_<rows>/ops_*.jsonl
#   run791.sh <snap> profile <op> <rows> [arm] [counters]                      one op under the device profiler
#                                                                              -> $R/prof_<snap>/<op>_<rows>_<arm>/zones.json
# <op>: ff1|to_qkv|to_out|ff2. <rows>: per-device rows (9216 = 10 s t2v, 6112 = 6 s t2v). [arm]: table (default) or
# m,k,n,sb_h,sb_w,last:hifi2|lofi. [counters]: TT_METAL_PROFILE_PERF_COUNTERS bit field (default 0: the csv's counter rows carry no names).
#   run791.sh <snap> arm <name> <frames> <quality|speed> <agmm> <ffup> <qkv> [edges]   e2e clips (test_t791_drive.py)
#                                                                              -> $R/out_<name>_f<frames>/, complete_<set>
#   run791.sh <snap> diag <name> <frames> <agmm> <ffup> <qkv> [edges]          cross-chip matmul time per op, one clip
#                                                                              -> $R/out_<name>_f<frames>_diag/diag.json
# <snap>: a models/tt_dit snapshot from snap791.sh. <agmm>: accurate|balanced. <ffup>, <qkv>: hifi2|lofi.
# [edges]: "first,last" blocks kept at HiFi2 (MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS), e.g. 2,3; absent: none.
# quality: ex1,ex2 x seeds 0-4 x t2v,fl2v with the mp4 saved; speed: ex1 x seeds 0-2 x t2v,fl2v, no mp4.
# 10Eros-Max as sulphur serves it on 4x8: bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0), untraced, dense bucket ladder.
set -o pipefail
SNAP=${1:?snapshot}; MODE=${2:?ops|profile|arm|diag}; shift 2
R=/home/smarton/fasth3/data/t791; D=/home/smarton/fasth3/tt-metal/tt-project/t791
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t791; S=$R/snap/$SNAP
T0=$(date +%s); END=$((T0 + ${T791_BUDGET:-570}))
# README rule: /home at most 85% used and 150 GB free; this task's own data at most 20 GB
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t791] /home at ${use}%"; exit 5; }
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || { echo "[t791] /home ${free}G free"; exit 5; }
gb=$(timeout 60 du -sxBG $R 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t791] $R ${gb}G"; exit 5; }
[ -d $S/models/tt_dit ] || { echo "[t791] no snapshot $S"; exit 3; }
[ "$(cat $S/SNAP_BUILD)" = "$(cat $D/COMMIT.build)" ] || { echo "[t791] snapshot $SNAP is of build $(cat $S/SNAP_BUILD), the tree is built at $(cat $D/COMMIT.build)"; exit 3; }
git -C $W diff --quiet $(cat $S/SNAP_HEAD) -- . ':!models/tt_dit' ':!NOTES.md' || { echo "[t791] the worktree differs from snapshot $SNAP outside models/tt_dit"; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so; do [ -r $f ] || { echo "[t791] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$S:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit_$SNAP  # per snapshot: p2 changes SUM_COUNT, which firmware and kernels must share
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 \
  MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS H3_STEPS MINIMAX_H3_TO_OUT_MM_FIDELITY \
  MINIMAX_H3_FF_DOWN_MM_FIDELITY T791_ARM TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE \
  TT_METAL_PROFILE_PERF_COUNTERS TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_PROFILER_DIR
T=$S/models/tt_dit/tests/models/minimax_h3
settings() {  # <agmm> <ffup> <qkv> [edges]: always all three, so a later default change does not move an arm
  case "$1/$2/$3" in accurate/hifi2/hifi2|accurate/lofi/hifi2|accurate/hifi2/lofi|accurate/lofi/lofi|balanced/hifi2/hifi2|balanced/lofi/hifi2|balanced/hifi2/lofi|balanced/lofi/lofi) ;;
    *) echo "[t791] bad settings $*"; exit 3;; esac
  export MINIMAX_H3_AGMM_MODE=$1 MINIMAX_H3_FF_UP_MM_FIDELITY=$2 MINIMAX_H3_QKV_MM_FIDELITY=$3
  if [ -n "${4:-}" ]; then [[ $4 =~ ^[0-9]+,[0-9]+$ ]] || { echo "[t791] bad edges $4"; exit 3; }
    export MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS=$4; fi
  export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
  export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
  export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0
  export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  for f in $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok $R/cases/cases.json; do
    [ -r $f ] || { echo "[t791] missing $f"; exit 3; }; done
}
case $MODE in
  ops|profile) OP=${1:?op}; ROWS=${2:?rows}; SRC=test_t791_ops.py; KEXPR=test_t791_ops; DONE=ops.complete
    case $OP in ff1|to_qkv|to_out|ff2) ;; *) echo "[t791] bad op $OP"; exit 3;; esac
    export T791_OP=$OP T791_ROWS=$ROWS T791_MODE=time; OUT=$R/ops_$SNAP/${OP}_$ROWS
    if [ $MODE = profile ]; then A=${3:-table}; OUT=$R/prof_$SNAP/${OP}_${ROWS}_$(echo "$A" | tr ',:' '__')
      # sum zones and hardware counters only work with the legacy device profiler, never with accumulate mode
      export T791_MODE=profile T791_ARM=$A TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_SUM=1 \
        TT_METAL_PROFILE_PERF_COUNTERS=${4:-0} TT_METAL_PROFILER_MID_RUN_DUMP=1 \
        TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 TT_METAL_PROFILER_DIR=$OUT/prof; fi;;
  arm) NAME=${1:?name}; FRAMES=${2:?frames}; SET=${3:?quality|speed}; settings "${@:4:4}"
    OUT=$R/out_${NAME}_f$FRAMES; SRC=test_t791_drive.py; KEXPR=test_t791_arm; DONE=complete_$SET
    case $SET in quality) export T791_CASE_NAMES=ex1,ex2 T791_SEEDS=0,1,2,3,4 T791_SAVE=1;;
      speed) export T791_CASE_NAMES=ex1 T791_SEEDS=0,1,2 T791_SAVE=0;; *) echo "[t791] bad set $SET"; exit 3;; esac
    export T791_FRAMES=$FRAMES T791_MODES=t2v,fl2v T791_DIAG=0 T791_CASES=$R/cases;;
  diag) NAME=${1:?name}; FRAMES=${2:?frames}; settings "${@:3:4}"
    OUT=$R/out_${NAME}_f${FRAMES}_diag; SRC=test_t791_drive.py; KEXPR=test_t791_arm; DONE=complete
    export T791_FRAMES=$FRAMES T791_MODES=t2v T791_CASE_NAMES=ex1 T791_SEEDS=0 T791_SAVE=0 T791_DIAG=1 T791_CASES=$R/cases;;
  *) echo "[t791] bad mode $MODE"; exit 3;;
esac
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
# an out folder belongs to one snapshot and one group of settings
ID="$SNAP $MODE $* agmm=${MINIMAX_H3_AGMM_MODE:-} ffup=${MINIMAX_H3_FF_UP_MM_FIDELITY:-} qkv=${MINIMAX_H3_QKV_MM_FIDELITY:-}"
[ "$MODE" != arm ] || ID="$SNAP arm $NAME $FRAMES agmm=$MINIMAX_H3_AGMM_MODE ffup=$MINIMAX_H3_FF_UP_MM_FIDELITY qkv=$MINIMAX_H3_QKV_MM_FIDELITY"
ID="$ID${MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS:+ edges=$MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS}"
IDF=ARM
if [ -e $IDF ]; then [ "$(cat $IDF)" = "$ID" ] || { echo "[t791] $OUT holds '$(cat $IDF)', this job is '$ID'"; exit 3; }; else echo "$ID" > $IDF; fi
[ ! -e $DONE ] || { echo "[t791] $OUT/$DONE exists: nothing to do"; echo "T791_EXIT=0"; exit 0; }
export HOME=$OUT/home T791_OUT=$OUT T791_END=$((END - 45))
got=$(python -c 'import models.tt_dit.models.transformers.minimax_h3.agmm_config as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $S/*) ;; *) echo "[t791] model code is not the snapshot's: $got"; exit 3;; esac
DRV=$T/$SRC; cp $D/$SRC $DRV; trap 'rm -f $DRV' EXIT
rm -f complete; [ $MODE != profile ] || rm -rf prof  # the profiler appends to an old csv
left=$((END - $(date +%s)))
echo "[t791] $ID host=$(hostname) head=$(cat $S/SNAP_HEAD) $(date '+%F %T %Z')" | tee -a run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEXPR 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
[ "$DONE" = complete ] || [ ! -e complete ] || mv complete $DONE
if [ $MODE = profile ] && [ -e $DONE ]; then  # the csv becomes zones.json off the device: parse791.sh (job 740 held the box for it)
  csv=$(ls prof/.logs/profile_log_device.csv prof/profile_log_device.csv 2>/dev/null | head -1)
  [ -n "$csv" ] || { echo "[t791] no profiler csv" | tee -a run.log; rm -f $DONE; }
fi
echo "[t791] $ID rc=$prc done=$([ -e $DONE ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
echo "T791_EXIT=$prc"; exit $prc
