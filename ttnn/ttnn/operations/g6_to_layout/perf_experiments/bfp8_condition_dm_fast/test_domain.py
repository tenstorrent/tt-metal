# Domain sweep of the recommended variant on synthetic R6 shapes: the op as it is (orig), the candidate
# (new, BFP8DM_* env of this process) and stock ttnn.to_layout, LAUNCHES each per shape, in one process.
# Run with --profile; logs/domain_parse.py pairs the ops CSV rows with the DOMAIN_SEQ lines.
import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

HERE = Path(__file__).resolve().parent
import ttnn.operations.g6_to_layout  # noqa: E402,F401

op = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
_spec = importlib.util.spec_from_file_location("pd_bfp8dm", HERE / "pd_bfp8dm.py")
pd = importlib.util.module_from_spec(_spec)
sys.modules["pd_bfp8dm"] = pd
_spec.loader.exec_module(pd)
ORIG = (op.G6ToLayoutProgram, op.ShardPlacement, op.compute_plan)
NEW = (pd.G6ToLayoutProgram, pd.ShardPlacement, pd.compute_plan)
LAUNCHES = int(os.environ.get("DOMAIN_LAUNCHES", "6"))

SHAPES = {
    "tail_w200": (1, 1, 32, 200),
    "tail_h40_w72": (1, 3, 40, 72),
    "h64_w256": (1, 1, 64, 256),
    "h128_w512": (1, 1, 128, 512),
    "h32_w4096": (1, 1, 32, 4096),
    "multi_2048x256": (1, 1, 2048, 256),
}


def _use(impl):
    op.G6ToLayoutProgram, op.ShardPlacement, op.compute_plan = impl
    op._PLAN_CACHE.clear()
    op._PROGRAM_CACHE.clear()


def test_domain(device):
    for name, shape in SHAPES.items():
        g = torch.Generator()
        g.manual_seed(5)
        x = torch.randn(shape, generator=g).to(torch.bfloat16)
        t = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        outs = {}
        for impl_name, impl in (("orig", ORIG), ("new", NEW), ("stock", None)):
            if impl is not None:
                _use(impl)
            for i in range(LAUNCHES):
                if impl is None:
                    y = ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
                else:
                    y = op.g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
                print(f"DOMAIN_SEQ {name} {impl_name} {i}", flush=True)
                if i == 0:
                    outs[impl_name] = ttnn.to_torch(y).float()
                ttnn.synchronize_device(device)
            if impl_name == "new":
                rh = getattr(next(iter(op._PROGRAM_CACHE.values())), "row_helpers", None)
                print(
                    f"DOMAIN_NOTE {name} helpers={'-' if rh is None else len(rh[1])} rows_per_part="
                    f"{'-' if rh is None else rh[2]}",
                    flush=True,
                )
        _use(ORIG)
        same = torch.equal(outs["orig"].view(torch.int32), outs["new"].view(torch.int32))
        print(f"DOMAIN_IDENT {name} {'OK' if same else 'DIFF'}", flush=True)
        assert same, name
