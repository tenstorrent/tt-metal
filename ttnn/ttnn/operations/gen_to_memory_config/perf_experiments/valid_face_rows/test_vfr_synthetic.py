"""Correctness of the valid_face_rows variants on synthetic H < 32 cells (every walk regime, bf16 / bf8b / bf4b,
H in 1, 5, 16, 20, 31): exact logical values through the suite's run_scenario, twice per program (cached rerun).
Also checks the target's padded rows are NOT required (reports, does not assert, whether they equal the source's)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

torch = importlib.import_module("torch")
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_vfr  # noqa: E402

HELPERS = bench_vfr.HELPERS
VARIANTS = ["vfr_span_state", "vfr_state", "vfr"]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("case_id", sorted(bench_vfr.SYNTHETIC))
def test_synthetic(case_id, variant, device):
    torch.manual_seed(0)
    bench_vfr._set_variant(variant)
    scenario = bench_vfr.SYNTHETIC[case_id]

    def twice(tt_input, out_config):
        first = bench_vfr.OPMOD.gen_to_memory_config(tt_input, out_config)
        again = bench_vfr.OPMOD.gen_to_memory_config(tt_input, out_config)
        assert torch.equal(ttnn.to_torch(again), ttnn.to_torch(first))
        ttnn.deallocate(again)
        plan = bench_vfr.OPMOD._plan_cache[bench_vfr.OPMOD._cache_key(tt_input, out_config)]
        print(f"\nSYN {case_id} {variant} regime={plan['regime']} segs={plan['valid_segments']}", flush=True)
        return first

    HELPERS.run_scenario(scenario, device, dtype=scenario["dtype"], layout=scenario["layout"], op=twice)
