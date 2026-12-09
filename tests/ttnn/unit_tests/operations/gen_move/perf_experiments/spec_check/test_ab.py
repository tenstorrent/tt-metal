"""In-process interleaved A/B of the whole gen_move call: HEAD's gen_move.py and the candidate, each
executed as its own module (own _FAST), plus stock ttnn.move, round-robin with alternating order on
fresh build_setup tensors (the bench's cold context). Median of SPEC_N calls per impl.
Run: scripts/run_safe_pytest.sh --no-precompile tests/ttnn/unit_tests/operations/gen_move/perf_experiments/spec_check/test_ab.py -s"""
import importlib.util
import os
import statistics
import sys
import time

import pytest
import torch
import ttnn

sys.path.insert(0, os.path.dirname(__file__))
import cand  # noqa: E402
from eval.golden_tests.gen_move import helpers as H  # noqa: E402

importlib.import_module("ttnn.operations.gen_move")
N = int(os.environ.get("SPEC_N", "100"))
pc = time.perf_counter_ns


def _load(which):
    name = f"ttnn.operations.gen_move._spec_check_{which}"
    spec = importlib.util.spec_from_file_location(name, cand.SRC[which])
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "ttnn.operations.gen_move"
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


HEAD, CAND = _load("head"), _load("cand")


@pytest.mark.parametrize("hole", ["above_half", "none", "above_full"])
def test_ab(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    impls = {"head": HEAD.gen_move, "cand": CAND.gen_move, "stock": ttnn.move}
    res = {k: [] for k in impls}
    order = list(impls)
    for i in range(N + 3):
        for name in order if i % 2 == 0 else order[::-1]:
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            t0 = pc()
            out = impls[name](x)
            t1 = pc()
            ttnn.synchronize_device(device)
            if i >= 3:
                res[name].append((t1 - t0) / 1e3)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
    print("\nAB hole=%s " % hole + " ".join(f"{k}={statistics.median(v):.2f}" for k, v in res.items()), flush=True)
