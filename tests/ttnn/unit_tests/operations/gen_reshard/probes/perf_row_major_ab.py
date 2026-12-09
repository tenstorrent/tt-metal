# Refinement 4 probe: device kernel time of gen_reshard vs stock ttnn.reshard on the ROW_MAJOR
# call forms of test_reshard.py (scratch_race). Run under --profile; each test launches the same
# call G6_AB_REPS times (default 11) and probes/ab_rows.py summarizes the CSV in test order.
import ast
import os

import pytest
import torch

import ttnn
import ttnn.operations.gen_reshard.gen_reshard_program_descriptor as pd
from ttnn.operations.gen_reshard import gen_reshard

REPS = int(os.environ.get("G6_AB_REPS", "11"))
# Knob overrides, e.g. G6_AB_SET="PUSH_ROWS_PER_ISSUER=2;PUSH_NOCS=(0,1)" (Python literals).
SETTINGS = [kv.split("=", 1) for kv in os.environ.get("G6_AB_SET", "").split(";") if kv]
CHANNELS = [int(c) for c in os.environ.get("G6_AB_CHANNELS", "1,2,3,4,5,6,7,9,10,17,33,65").split(",")]


def _grid(x1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, 0))})


@pytest.mark.parametrize("impl", os.environ.get("G6_AB_IMPLS", "stock,ours").split(","))
@pytest.mark.parametrize("channels", CHANNELS)
@pytest.mark.parametrize(
    "input_buffer_type",
    [getattr(ttnn.BufferType, b) for b in os.environ.get("G6_AB_BUFFERS", "L1,DRAM").split(",")],
)
def test_ab(device, monkeypatch, input_buffer_type, channels, impl):
    for k, v in SETTINGS:
        if k == "ISSUER_SLOTS" and v == "swap":
            monkeypatch.setattr(pd, k, tuple(reversed(pd.ISSUER_SLOTS)))
            continue
        monkeypatch.setattr(pd, k, ast.literal_eval(v))
    in_spec = ttnn.ShardSpec(_grid(3), (32, channels), ttnn.ShardOrientation.ROW_MAJOR)
    out_spec = ttnn.ShardSpec(_grid(1), (64, channels), ttnn.ShardOrientation.ROW_MAJOR)
    in_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, input_buffer_type, in_spec)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, out_spec)
    t = torch.rand([1, 1, 128, channels]).bfloat16().float()
    x = ttnn.Tensor(t, ttnn.bfloat16, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, mem_config=in_mc)
    fn = ttnn.reshard if impl == "stock" else gen_reshard
    for _ in range(REPS):
        out = fn(x, out_mc)
        out.deallocate()
