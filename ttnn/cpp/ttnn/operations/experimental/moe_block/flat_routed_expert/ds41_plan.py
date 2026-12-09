"""Scratch: DSv4.1-Flash plan fields (8x4: 12 experts a chip, m=chunk). Env knobs as the sweep's."""
import os, pytest
from loguru import logger
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)


@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
def test_plan(device):
    d = T.weights_py.moe_block_utils.flat_routed_expert_plan(
        device,
        int(os.environ.get("H", "5120")),
        int(os.environ.get("I", "2304")),
        int(os.environ.get("EPC", "12")),
        int(os.environ.get("E", "384")),
        int(os.environ.get("M", "5120")),
        pin=1,
        layout=T.weights_py.flat_layout(None),
    ).as_dict()
    logger.info("DS41PLAN %s" % {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
