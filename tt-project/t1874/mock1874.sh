#!/bin/bash
# mock1874.sh [pytest args]: on yyz2-d30u08, the no-device unit test of task 1874 against the candidate build.
# Opens a mock mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH): no chip is touched. Nice 19.
set -uo pipefail
T=/mnt/raid/smarton/fasth3-t1874; L=/mnt/raid/smarton/fasth3-d30u08
B=${B1874:-$T/b/a29b7b89691c}; W=$T/w
[ -d $W ] || cp -al $L/tree-bd5ff4ccf50e $W
mkdir -p $W/models/tt_dit/tests/unit $T/home $T/cache
cp -f $T/test_sdpa_force_legacy_compute.py $W/models/tt_dit/tests/unit/.new1874 && mv -f $W/models/tt_dit/tests/unit/.new1874 $W/models/tt_dit/tests/unit/test_sdpa_force_legacy_compute.py
cd $W
exec env HOME=$T/home TT_METAL_CACHE=$T/cache LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B \
  PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 \
  TT_METAL_MOCK_CLUSTER_DESC_PATH=$B/tt_metal/third_party/tt-cluster-descriptors/blackhole/${DESC1874:-bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml} \
  nice -n 19 timeout 250 $L/venv/bin/python -m pytest models/tt_dit/tests/unit/test_sdpa_force_legacy_compute.py -q -p no:cacheprovider "$@"
