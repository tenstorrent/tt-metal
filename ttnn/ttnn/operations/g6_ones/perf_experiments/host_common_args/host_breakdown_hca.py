"""host_breakdown_hca.py - host wall time per call of g6_ones by stage, baseline vs variants.

Copy of generated/meta/g6_ones/bench/host_breakdown.py (same timing form: 3 warm-ups, CALLS calls
back to back, one synchronize at the end of a block) with a `variant` axis:
  baseline   - the op's own descriptor (ttnn/operations/g6_ones/g6_ones_program_descriptor.py)
  derive     - hca_program_descriptor MODE="derive"  (dst_addr common arg, no per-core args)
  common_dst - hca_program_descriptor MODE="common_dst" (dst_addr common arg, per-core vectors kept)
Run: HCA_NO_GLOBAL_PATCH=1 HCA_ORDER=fwd|rev scripts/run_safe_pytest.sh <this file> -s
"""

import importlib
import os
import time

import pytest
import ttnn

g6_mod = importlib.import_module("ttnn.operations.g6_ones.g6_ones")
base_pd = importlib.import_module("ttnn.operations.g6_ones.g6_ones_program_descriptor")
hca = importlib.import_module("ttnn.operations.g6_ones.perf_experiments.host_common_args.hca_program_descriptor")

CALLS = int(os.environ.get("HCA_CALLS", "11"))
CASES = {
    "c1": ([1, 1, 32, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "c2": ([1, 512, 3072], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "c3": ([1, 1, 1, 5120], ttnn.float32, ttnn.TILE_LAYOUT),
    "c4": ([1, 1, 1024], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
}
VARIANTS = ["baseline", "derive", "common_dst"]
if os.environ.get("HCA_ORDER", "fwd") == "rev":
    VARIANTS = VARIANTS[::-1]

pytestmark = [pytest.mark.use_module_device]


def _block(fn, device, sync=True):
    for _ in range(3):
        fn()
    ttnn.synchronize_device(device)
    keep = []
    t0 = time.perf_counter()
    for _ in range(CALLS):
        keep.append(fn())
    if sync:
        ttnn.synchronize_device(device)
    us = (time.perf_counter() - t0) / CALLS * 1e6
    return us, keep


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case", list(CASES))
def test_host_breakdown(case, variant, device, monkeypatch):
    shape, dtype, layout = CASES[case]
    if variant == "baseline":
        pd = base_pd
    else:
        monkeypatch.setattr(hca, "MODE", variant)
        pd = hca
    monkeypatch.setattr(g6_mod, "get_program_descriptor", pd.get_program_descriptor)
    kw = dict(dtype=dtype, layout=layout, device=device)
    res = {}
    res["g6_total"], k = _block(lambda: g6_mod.g6_ones(shape, **kw), device)
    del k
    res["validate"], _ = _block(lambda: g6_mod.validate(shape, **kw), device, sync=False)
    res["allocate"], outs = _block(
        lambda: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG),
        device,
        sync=False,
    )
    out = outs[0]
    res["descriptor_hit"], _ = _block(lambda: pd.get_program_descriptor(device, out), device, sync=False)
    desc = pd.get_program_descriptor(device, out)
    res["generic_op"], _ = _block(lambda: ttnn.generic_op([out], desc), device)
    del outs
    line = " ".join(f"{k}={v:.1f}" for k, v in res.items())
    print(f"\nHOSTB case={case} variant={variant} us_per_call: {line}", flush=True)
