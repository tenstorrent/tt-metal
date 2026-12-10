"""Correctness gate for the shard-gather variants (poisoned out L1, fresh random x per run): the bench's
BENCH_OK alone cannot catch a kernel that writes nothing (its x is seeded per case, and the out buffer lands on
the L1 a previous run left holding the right answer). Cases: bench direct rows by id (SG_CASES=r0,r1,...)."""
import importlib.util
import os
from pathlib import Path

import pytest
import importlib as _importlib_torch

torch = _importlib_torch.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn

from . import kplugin  # noqa: F401  (applies SG_KDIR / SG_KNOBS)
from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as d

ROOT = Path(__file__).resolve().parents[6]
spec = importlib.util.spec_from_file_location("bench_cases_sg", Path(__file__).parent / "bench_sg.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

CASES = [c for c in os.environ.get("SG_CASES", "r0,r1,r18").split(",") if c]


@pytest.mark.parametrize("case_id", CASES)
def test_gather_correct(case_id, device):
    from ttnn.operations.gen_repeat import gen_repeat

    shape, dtype, layout, placement, tile, kwargs = bench.DIRECT_ROWS[bench.DIRECT_CASE_IDS.index(case_id)]
    torch.manual_seed(int.from_bytes(os.urandom(4), "little"))
    upload = {"dtype": dtype, "layout": layout, "device": device}
    if placement is not None:
        upload["memory_config"] = placement
    reps = list(kwargs["repeat_dims"])
    d._PLAN_CACHE.clear()
    d._DESCRIPTOR_CACHE.clear()
    # Poison: a first call on other data; its out is freed and the checked call's out lands on the same L1.
    decoy = ttnn.from_torch(torch.randn(shape, dtype=torch.bfloat16), **upload)
    x = torch.randn(shape, dtype=torch.bfloat16)
    xt = ttnn.from_torch(x, **upload)
    first = gen_repeat(decoy, **kwargs)
    ttnn.deallocate(first)
    got = ttnn.to_torch(gen_repeat(xt, **kwargs))
    expected = x.repeat(*reps).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    assert torch.equal(got.to(expected.dtype), expected), f"{case_id}: output differs (kdir={d.KERNEL_DIR})"
    print(f"SG_OK case={case_id} kdir={d.KERNEL_DIR}")
