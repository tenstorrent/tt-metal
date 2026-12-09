"""Scratch: DSv4.1-Flash plan fields (8x4: 12 experts a chip, m=chunk). Env knobs as the sweep's."""
import os, pytest
from loguru import logger
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)


@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
def test_plan(device):
    d = T.weights_py.moe_block_utils.flat_routed_expert_plan(
        device, 5120, 2304, 12, 384, int(os.environ.get("M", "5120")), pin=1, layout=T.weights_py.flat_layout(None)
    ).as_dict()
    keys = (
        "gate_up_pairs_per_core",
        "units_per_core",
        "row_tiles_per_sub_block",
        "x_ring_blocks",
        "down_h_buffers",
        "down_weight_ring_experts",
        "gate_up_ring_experts",
        "down_core_count",
        "arena_bytes",
        "gate_up_dst_tiles",
        "gate_up_row_passes",
        "sub_blocks_per_expert",
    )
    logger.info(
        "DS41PLAN %s"
        % {
            k: v
            for k, v in d.items()
            if isinstance(v, (int, float))
            and any(w in k for w in ("ring", "block", "buffer", "row", "dst", "core", "pass", "pieces", "sync"))
        }
    )
