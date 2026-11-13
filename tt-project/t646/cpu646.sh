#!/bin/bash
# #646: after build646, the CPU tests by exact id (no device; never -m 'not device') and a collect-only of the device test.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t646; B=$P/state/runs/2534/build646.rc
while [ ! -s $B ]; do sleep 60; done
echo "[cpu646] build rc $(cat $B)"; [ "$(cat $B)" = 0 ]
cd $W; source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib PYTHONDONTWRITEBYTECODE=1
U=models/tt_dit/tests/unit
echo "[cpu646] head $(git rev-parse HEAD)"
python -m pytest -c pytest.ini --rootdir=. -p no:cacheprovider -q $U/test_vae_ltx_fuse_residual.py $U/test_vae_ltx_fold_d2s.py \
  $U/test_yuv_d2h_patch_input.py::test_patchified_input_goes_straight_to_rgb_to_yuv \
  $U/test_yuv_d2h_patch_input.py::test_patchified_input_checks_channels \
  $U/test_yuv_d2h_patch_input.py::test_patchified_input_is_single_host_only \
  $U/test_yuv_d2h_patch_input.py::test_fuse_unpatch_flag_defaults_off
echo "[cpu646] collect-only device tests"
python -m pytest -c pytest.ini --rootdir=. -p no:cacheprovider -q --collect-only $U/test_conv3d_residual.py
echo "[cpu646] ok"
