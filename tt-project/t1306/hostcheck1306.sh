#!/bin/bash
# hostcheck1306.sh [driver]: hostcheck1306.py in run1306.sh's Python environment and with its label-pin settings
# (CPU only, no device opened). Its files go under /home/smarton/fasth3/data/t1306/tmp and are removed on a pass.
# Run through tt-project/harness/bin/fasth3-cpu.
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1275; Q=/home/smarton/fasth3/data/t1306; D=$P/t1306
B=$P/worktrees/t1140-land; W=$R/tree-51a4e808fa4c; C5=/home/smarton/fasth3/data/t1305/cpu
DRIVER=${1:-$D/drive_t1306.py}
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_|T1306_)[A-Za-z0-9_]*'); do unset "$v"; done
# run1306.sh's settings for label pin
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 \
  H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 H3_VAE_ENCODER_BF16=1 T1306_MAIN=1
export T1306_SET=MINIMAX_H3_QKV_MM_FIDELITY,MINIMAX_H3_FF_UP_MM_FIDELITY,MINIMAX_H3_SDPA_MM_FIDELITY,H3_SOL_ATTN,MINIMAX_H3_LOWRES_STEPS,MINIMAX_H3_STEP_CACHE,MINIMAX_H3_ADALN_PRECOMPUTE,H3_VAE_ENCODER_BF16
export T1306_ADAPTER=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
export T1306_LABEL=pin T1306_CASES=$R/cases.json T1306_PLAN=cpu-both T1306_OPT= T1306_CPU_DIR=$C5 T1306_COMMIT=$(cat $W/COMMIT)
mkdir -p $Q/tmp; cd $Q/tmp
S=$(sha256sum "$DRIVER" | cut -d' ' -f1)
python "$D/hostcheck1306.py" "$DRIVER"
[ "$(sha256sum "$DRIVER" | cut -d' ' -f1)" = "$S" ] || { echo "hostcheck1306: the driver changed during the check"; exit 1; }
if [ "$DRIVER" = "$D/drive_t1306.py" ]; then  # the record run1306.sh holds the job's staged copy to
  echo "$S  drive_t1306.py" > $D/drive_t1306.sha256.tmp && mv $D/drive_t1306.sha256.tmp $D/drive_t1306.sha256
  echo "hostcheck1306: passed on sha256 $S, recorded in $D/drive_t1306.sha256"
fi
