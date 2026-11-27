#!/bin/bash
# t769 blx04 broker job: one config per job, ends itself before 600 s (T769_BUDGET 570), resumes from its out folder.
#   run769.sh <snap> sweep <rows>                                              op sweep (test_t769_sweep.py)
#                                                                              -> $R/sweep_<snap>/sweep_<rows>.jsonl
#   run769.sh <snap> arm <name> <frames> <quality|speed> <agmm> <ffup> <qkv> [edges]   e2e clips (test_t769_drive.py)
#                                                                              -> $R/out_<name>_f<frames>/, complete_<set>
#   run769.sh <snap> diag <name> <frames> <agmm> <ffup> <qkv> [edges]          cross-chip matmul time per op, one clip
#                                                                              -> $R/out_<name>_f<frames>_diag/diag.json
# <snap>: a models/tt_dit snapshot from snap769.sh. <agmm>: accurate|balanced. <ffup>, <qkv>: hifi2|lofi.
# [edges]: "first,last" blocks kept at HiFi2 (MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS), e.g. 2,3; absent: none.
# quality: ex1,ex2 x seeds 0-4 x t2v,fl2v with the mp4 saved; speed: ex1 x seeds 0-2 x t2v,fl2v, no mp4.
# 10Eros-Max as sulphur serves it on 4x8: bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0), untraced, dense bucket ladder.
set -o pipefail
SNAP=${1:?snapshot}; MODE=${2:?sweep|arm|diag}; shift 2
R=/home/smarton/fasth3/data/t769; D=/home/smarton/fasth3/tt-metal/tt-project/t769
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t769; S=$R/snap/$SNAP
T0=$(date +%s); END=$((T0 + ${T769_BUDGET:-570}))
# README rule: /home at most 85% used and 150 GB free; this task's own data at most 20 GB
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t769] /home at ${use}%"; exit 5; }
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 150 ] || { echo "[t769] /home ${free}G free"; exit 5; }
gb=$(timeout 60 du -sxBG $R 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t769] $R ${gb}G"; exit 5; }
[ -d $S/models/tt_dit ] || { echo "[t769] no snapshot $S"; exit 3; }
[ "$(cat $S/SNAP_BUILD)" = "$(cat $D/COMMIT.build)" ] || { echo "[t769] snapshot $SNAP is of build $(cat $S/SNAP_BUILD), the tree is built at $(cat $D/COMMIT.build)"; exit 3; }
git -C $W diff --quiet $(cat $S/SNAP_HEAD) -- . ':!models/tt_dit' ':!NOTES.md' || { echo "[t769] the worktree differs from snapshot $SNAP outside models/tt_dit"; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so; do [ -r $f ] || { echo "[t769] missing $f"; exit 3; }; done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$S:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI LTX_TRACED H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP \
  MINIMAX_H3_TOPOLOGY MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS MINIMAX_H3_AGMM_MODE \
  MINIMAX_H3_FF_UP_MM_FIDELITY MINIMAX_H3_QKV_MM_FIDELITY MINIMAX_H3_AGMM_PIN_5376_5376 MINIMAX_H3_AGMM_PIN_5376_7168 \
  MINIMAX_H3_AGMM_PIN_7168_1344 MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS H3_STEPS
T=$S/models/tt_dit/tests/models/minimax_h3
settings() {  # <agmm> <ffup> <qkv> [edges]: always all three, so a later default change does not move an arm
  case "$1/$2/$3" in accurate/hifi2/hifi2|accurate/lofi/hifi2|accurate/hifi2/lofi|accurate/lofi/lofi|balanced/hifi2/hifi2|balanced/lofi/hifi2|balanced/hifi2/lofi|balanced/lofi/lofi) ;;
    *) echo "[t769] bad settings $*"; exit 3;; esac
  export MINIMAX_H3_AGMM_MODE=$1 MINIMAX_H3_FF_UP_MM_FIDELITY=$2 MINIMAX_H3_QKV_MM_FIDELITY=$3
  if [ -n "${4:-}" ]; then [[ $4 =~ ^[0-9]+,[0-9]+$ ]] || { echo "[t769] bad edges $4"; exit 3; }
    export MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS=$4; fi
  export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
  export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
  export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0
  export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  for f in $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok $R/cases/cases.json; do
    [ -r $f ] || { echo "[t769] missing $f"; exit 3; }; done
}
case $MODE in
  sweep) ROWS=${1:?rows}; OUT=$R/sweep_$SNAP; SRC=test_t769_sweep.py; KEXPR=test_t769_sweep; DONE=sweep_$ROWS.complete
    export T769_ROWS=$ROWS;;
  arm) NAME=${1:?name}; FRAMES=${2:?frames}; SET=${3:?quality|speed}; settings "${@:4:4}"
    OUT=$R/out_${NAME}_f$FRAMES; SRC=test_t769_drive.py; KEXPR=test_t769_arm; DONE=complete_$SET
    case $SET in quality) export T769_CASE_NAMES=ex1,ex2 T769_SEEDS=0,1,2,3,4 T769_SAVE=1;;
      speed) export T769_CASE_NAMES=ex1 T769_SEEDS=0,1,2 T769_SAVE=0;; *) echo "[t769] bad set $SET"; exit 3;; esac
    export T769_FRAMES=$FRAMES T769_MODES=t2v,fl2v T769_DIAG=0 T769_CASES=$R/cases;;
  diag) NAME=${1:?name}; FRAMES=${2:?frames}; settings "${@:3:4}"
    OUT=$R/out_${NAME}_f${FRAMES}_diag; SRC=test_t769_drive.py; KEXPR=test_t769_arm; DONE=complete
    export T769_FRAMES=$FRAMES T769_MODES=t2v T769_CASE_NAMES=ex1 T769_SEEDS=0 T769_SAVE=0 T769_DIAG=1 T769_CASES=$R/cases;;
  *) echo "[t769] bad mode $MODE"; exit 3;;
esac
mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
# an out folder belongs to one snapshot and one group of settings
ID="$SNAP $MODE $* agmm=${MINIMAX_H3_AGMM_MODE:-} ffup=${MINIMAX_H3_FF_UP_MM_FIDELITY:-} qkv=${MINIMAX_H3_QKV_MM_FIDELITY:-}"
[ "$MODE" != arm ] || ID="$SNAP arm $NAME $FRAMES agmm=$MINIMAX_H3_AGMM_MODE ffup=$MINIMAX_H3_FF_UP_MM_FIDELITY qkv=$MINIMAX_H3_QKV_MM_FIDELITY"
ID="$ID${MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS:+ edges=$MINIMAX_H3_MM_HIFI2_EDGE_BLOCKS}"
IDF=ARM; [ "$MODE" != sweep ] || IDF=ARM_$1  # the sweeps of one snapshot share a folder, one file per row count
if [ -e $IDF ]; then [ "$(cat $IDF)" = "$ID" ] || { echo "[t769] $OUT holds '$(cat $IDF)', this job is '$ID'"; exit 3; }; else echo "$ID" > $IDF; fi
[ ! -e $DONE ] || { echo "[t769] $OUT/$DONE exists: nothing to do"; echo "T769_EXIT=0"; exit 0; }
export HOME=$OUT/home T769_OUT=$OUT T769_END=$((END - 45))
got=$(python -c 'import models.tt_dit.models.transformers.minimax_h3.agmm_config as a; print(a.__file__)' 2>&1 | tail -1)
case "$got" in $S/*) ;; *) echo "[t769] model code is not the snapshot's: $got"; exit 3;; esac
DRV=$T/$SRC; cp $D/$SRC $DRV; trap 'rm -f $DRV' EXIT
rm -f complete
left=$((END - $(date +%s)))
echo "[t769] $ID host=$(hostname) head=$(cat $S/SNAP_HEAD) $(date '+%F %T %Z')" | tee -a run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k $KEXPR 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
[ "$DONE" = complete ] || [ ! -e complete ] || mv complete $DONE
echo "[t769] $ID rc=$prc done=$([ -e $DONE ] && echo yes || echo no) $(date '+%F %T %Z')" | tee -a run.log
echo "T769_EXIT=$prc"; exit $prc
