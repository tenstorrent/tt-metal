# Print the flat expert plan (as_dict) for the comparison cases, to diff plans between trees.
import json
import os

import pytest

from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert.test_flat_routed_expert_checks import (
    CASES,
    DEVICE_PARAMS,
    _inputs,
    cases,
    weights_py,
)

IDS = os.environ.get("CMP_CASES", "glm53-8x4-5120-hot").split(",")


@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_cmp_plan(device):
    out = {}
    for c in [c for c in CASES if c.id in IDS]:
        md = cases.MODELS[c.model]
        _, _, _, gids, _ = _inputs(c)
        lay = weights_py.moe_block_utils.flat_routed_expert_plan(
            device, md["H"], md["I"], len(gids), md["E"], c.chunk, pin=1
        ).as_dict()
        out[c.id] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in lay.items()}
    with open(os.environ["CMP_PLAN_OUT"], "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
