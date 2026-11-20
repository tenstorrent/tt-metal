#!/bin/bash
# t731e: CPU-only check on blx06 that pytest collects the driver from the overlay with run731e.sh's paths
# (conftest, rootdir, imports resolve to the overlay). Opens no device: --collect-only.
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; O=$P/tt-project/worktrees/t731e
D2=$P/tt-project/t702; R=/home/smarton/fasth3/data/t731e
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$O:$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
mkdir -p $R/tmp/collect; cd $R/tmp/collect
DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t731e_drive.py; cp $P/tt-project/t731e/test_t731e_drive.py $DRV; trap 'rm -f $DRV' EXIT
timeout 200 python -m pytest -c $O/pytest.ini --rootdir=$O -q -p no:cacheprovider --collect-only "$DRV::test_t702_arm" 2>&1 | tail -4
python - <<'PY'
import models.tt_dit.utils.torch_threads as t, models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as p, ttnn
# what the driver imports or reads inside the test, which --collect-only never runs
import models.tt_dit.tests.models.minimax_h3.common_av as cav, models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 as att, inspect
assert hasattr(p, "MiniMaxH3Pipeline") and hasattr(cav, "weights_dir") and "self.sdpa_matmul_fidelity" in inspect.getsource(att)
print("torch_threads:", t.__file__, hasattr(t, "cap_torch_threads")); print("pipeline:", p.__file__); print("ttnn:", ttnn.__file__)
PY
