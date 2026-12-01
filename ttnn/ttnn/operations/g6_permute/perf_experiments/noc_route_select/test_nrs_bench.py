"""noc_route_select bench: one fresh program per variant, bit-exact gate. Run under
scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k <id> --import-mode=prepend
NRS_ORDER=v1,v2,... sets the variants and their run order (default: all, declaration order)."""
import os

import pytest
import ttnn
import bench

SHAPES = {"f74": (1, 64, 128, 32, 2, 2), "f73": (1, 32, 64, 32, 2, 2)}
ORDER = os.environ.get("NRS_ORDER", ",".join(bench.VARIANTS)).split(",")


@pytest.mark.parametrize("shape_id", list(SHAPES))
@pytest.mark.parametrize("variant", ORDER)
def test_nrs(device, shape_id, variant):
    bench.run(device, SHAPES[shape_id], variant)
