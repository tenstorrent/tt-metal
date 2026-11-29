#!/bin/bash
# usage: kvd_run_mesh.sh <8x4|stage|carve> <log> <pytest args...>: run_safe_pytest in the kv-dispatch-glm worktree,
# narrowed to a 4x4 stage (LINE, RING; top half) or the 4x4 carve (RING, RING) as CI's scripts do. Env passes through.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=${W:-/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm}
mesh=$1; log=$2; shift 2
cd $W
export PYTHONPATH=$W:$W/ttnn TT_METAL_HOME=$W
unset VIRTUAL_ENV PYTHON_ENV_DIR TT_METAL_ENV
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
if [[ $mesh == stage ]]; then
  TOPO=models/demos/common/prefill/runners/topology_configuration
  BINDING="$TOPO/pipeline_prefill_request_intragalaxy_2rank_4x4_sp1.$(hostname).yaml"
  [[ -f $BINDING ]] || $PY models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 4x4
  export TT_VISIBLE_DEVICES=$(sed -nE 's/.*\{rank: 0, .*TT_VISIBLE_DEVICES: "([0-9,]+)".*/\1/p' "$BINDING")
  export TT_MESH_GRAPH_DESC_PATH="$TOPO/single_4x4_sp1_mgd.textproto"
elif [[ $mesh == carve ]]; then
  eval "$($PY -c "
from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import SUBTORUS_4X4_ENV
print(*(f'export {k}={v}' for k, v in SUBTORUS_4X4_ENV.items()), sep=chr(10))")"
fi
echo "mesh=$mesh TT_VISIBLE_DEVICES=${TT_VISIBLE_DEVICES:-all} TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-}" > $S/$log
scripts/run_safe_pytest.sh --run-all "$@" >> $S/$log 2>&1
echo "EXIT=$?" >> $S/$log
