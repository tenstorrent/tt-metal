#!/bin/bash
# t720: CPU-only check on blx06 that pytest collects the driver from the overlay with run720.sh's paths
# (conftest, rootdir, imports resolve to the overlay). Opens no device: --collect-only.
P=/home/smarton/fasth3/tt-metal; W=$P/tt-project/worktrees/t702; O=$P/tt-project/worktrees/t720
D=$P/tt-project/t720; R=/home/smarton/fasth3/data/t720
source $P/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$O:$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
mkdir -p $R/tmp/collect; cd $R/tmp/collect
DRV=$O/models/tt_dit/tests/models/minimax_h3/test_t720_drive.py; cp $D/test_t720_drive.py $DRV; trap 'rm -f $DRV' EXIT
timeout 200 python -m pytest -c $O/pytest.ini --rootdir=$O -q -p no:cacheprovider --collect-only "$DRV::test_t720_arm" 2>&1 | tail -6
python - <<'PY'
import models.tt_dit.utils.tensor as t, models.tt_dit.layers.feedforward as f, ttnn
print("tensor:", t.__file__, hasattr(t, "math_fidelity_from_env")); print("feedforward:", f.__file__); print("ttnn:", ttnn.__file__)
PY
