#!/bin/bash
# t744: CPU-only check on blx06 that pytest collects the driver from each arm's tree with run744.sh's paths and that
# what the driver imports resolves to that tree. Opens no device: --collect-only and imports only.
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t744; OB=$P/tt-project/worktrees/t744b
D=$P/tt-project/t744; R=/home/smarton/fasth3/data/t744; rc=0
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
mkdir -p $R/tmp/collect; cd $R/tmp/collect
for O in $W $OB; do
  export PYTHONPATH=$O:$W:$W/ttnn:$W/tools T744_O=$O
  DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t744_drive.py; cp $D/test_t744_drive.py $DRV
  echo "== $O"
  timeout 200 python -m pytest -c $O/pytest.ini --rootdir=$O -q -p no:cacheprovider --collect-only "$DRV::test_t702_arm" 2>&1 | tail -3
  [ ${PIPESTATUS[0]} = 0 ] || rc=1
  rm -f $DRV
  timeout 200 python - <<'PY' || rc=1
import importlib.util, inspect, os
import ttnn
import models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as p
import models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 as att
import models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 as blk
import models.tt_dit.tests.models.minimax_h3.common_av as cav
import models.tt_dit.utils.torch_threads as tt

o, w = os.environ["T744_O"], os.environ["TT_METAL_HOME"]
for m in (p, att, blk, cav, tt):
    assert m.__file__.startswith(o + "/"), (m.__file__, o)
assert ttnn.__file__.startswith(w + "/"), ttnn.__file__
assert hasattr(p, "MiniMaxH3Pipeline") and hasattr(cav, "weights_dir") and "self.sdpa_matmul_fidelity" in inspect.getsource(att)
head = o == w  # the landing head has the LoFi default and the 8-thread cap, the base overlay has neither
assert ("MathFidelity.LoFi if adaln_curve" in inspect.getsource(blk)) == head, "LoFi default"
assert hasattr(tt, "cap_torch_threads") == head, "8-thread cap"
spec = importlib.util.spec_from_file_location("h3_serving_guard", "/home/smarton/fasth3/tt-metal/tt-project/t702/h3_serving_guard.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g); assert hasattr(g, "_h3_guard_audio_trace")
print("ok:", "head" if head else "base", "| pipeline", p.__file__, "| ttnn", ttnn.__file__)
PY
done
echo "collect744 rc=$rc"; exit $rc
