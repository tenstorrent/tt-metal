#!/bin/bash
# t636 blx04 broker job (one per arm): the H3 Turbo e2e (test_pipeline_turbo_minimax_h3.py, fl2va 5 s 768p,
# lightx2v fl2v 4-step v1.3 adapter, seed 0) on the t636 worktree at T636_COMMIT, for the ported trace-release fix.
#   on  : branch defaults (MINIMAX_H3_RECAPTURE_KEEPS_AUDIO unset = on)
#   off : MINIMAX_H3_RECAPTURE_KEEPS_AUDIO=0
# No timing is reported or compared (user #335 pause); outputs: the mp4, its md5 and a still frame.
set -o pipefail
ARM=${1:?on|off}; R=/home/smarton/fasth3/data/t636; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t636
T0=$(date +%s); END=$((T0 + ${T636_BUDGET:-1785}))
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 85 ] || { echo "[t636] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 700 ] || { echo "[t636] ~/fasth3/data ${gb}G"; exit 5; }
want=$(cat $R/T636_COMMIT); have=$(git -C $W rev-parse HEAD)
[ "$want" = "$have" ] || { echo "[t636] tree at $have, expected $want"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset TT_DIT_CACHE_DIR MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DYNAMIC_LENGTH MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
export MINIMAX_H3_TURBO_LORA_PATH=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
export MINIMAX_H3_TURBO_KEYFRAME=$R/kf.png MINIMAX_H3_TURBO_TASK=fl2va MINIMAX_H3_TURBO_POINT=768p MINIMAX_H3_TURBO_NFE=4
case $ARM in on) ;; off) export MINIMAX_H3_RECAPTURE_KEEPS_AUDIO=0;; *) echo "[t636] bad arm $ARM"; exit 3;; esac
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_TURBO_LORA_PATH $MINIMAX_H3_TURBO_KEYFRAME $MINIMAX_H3_MODEL_PATH/transformer; do
  [ -r $f ] || { echo "[t636] missing $f"; exit 3; }; done
OUT=$R/out_$ARM; rm -rf $OUT; mkdir -p $OUT/home $R/tmp; cd $OUT || exit 3
# artifact_dir() writes under ~/h3_turbo_artifacts.
export HOME=$OUT/home
# By -k, not by id: the id's first part is the device arch (NOTSET with no device visible, the arch under the broker).
SEL="$W/models/tt_dit/tests/models/minimax_h3/test_pipeline_turbo_minimax_h3.py"
K="test_turbo_end_to_end and 4x8 and 5s and not 15s and not 4x8_line and not 4x8_WH and not 4x32"
left=$((END - $(date +%s)))
echo "[t636] arm=$ARM host=$(hostname) commit=$have $(date -u '+%F %T') UTC" | tee run.log
env | grep -E '^(MINIMAX|TT_|HF_|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$SEL" -k "$K" 2>&1 | tee -a run.log; prc=${PIPESTATUS[0]}
echo "[t636] arm $ARM rc=$prc" | tee -a run.log
for mp4 in home/h3_turbo_artifacts/*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done
md5sum home/h3_turbo_artifacts/*.mp4 2>/dev/null | tee -a run.log
if [ "$prc" = 0 ] && grep -qE "^=+ [0-9]+ passed" run.log && ! grep -qE "^=+ .*(failed|error)" run.log; then echo "T636_EXIT=0"; exit 0; fi
echo "[t636] arm $ARM did not pass" | tee -a run.log; echo "T636_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
