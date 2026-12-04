"""r7_noc_split: per-program reader/writer NoC split for the R7 same_bank_slot_writes (and R2 face_direct) programs.

Runs the campaign bench (generated/meta/g6_to_layout/bench/bench_cases.py, loaded by path) with the op's
program descriptor monkeypatched: noc_split() returns R7_SPLIT for the face regimes listed in R7_REGIMES
(default: same_bank_slot_writes only) instead of None, and _swapped_core() understands the extra patterns:
    none          baseline (no split; the op as it is today)
    xy            checkerboard x + y odd
    x             column parity
    y             row parity
    top<k>        rows y < k swapped (reader on NoC1, writer on NoC0)
    bot<k>        rows y >= k swapped
    band<w>_<e>   columns NOC_SPLIT_DRAM_X - w <= x < NOC_SPLIT_DRAM_X + e swapped
    east / west   x >= NOC_SPLIT_DRAM_X / x < NOC_SPLIT_DRAM_X swapped
    all           every core swapped (reader NoC1, writer NoC0)
One pattern per process (the op caches its programs). The suite's bit-exact reference check gates every run.
"""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "bench_cases_r7", ROOT / "generated/meta/g6_to_layout/bench/bench_cases.py"
)
BENCH = importlib.util.module_from_spec(_spec)
sys.modules["bench_cases_r7"] = BENCH
_wanted = os.environ.pop("BENCH_CASES", "")
os.environ["BENCH_CASES"] = "F308"  # the bench's own module-level parametrize; ours is rebuilt below
_spec.loader.exec_module(BENCH)
os.environ["BENCH_CASES"] = _wanted

import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as PD

SPLIT = os.environ.get("R7_SPLIT", "none")
REGIMES = tuple(os.environ.get("R7_REGIMES", PD.SAME_BANK_SLOT_WRITES).split(","))

_orig_noc_split = PD.noc_split
_orig_swapped = PD._swapped_core


def _pattern_swapped(x, y, p):
    if p == "y":
        return y % 2
    if p == "all":
        return 1
    if p == "east":
        return int(x >= PD.NOC_SPLIT_DRAM_X)
    if p == "west":
        return int(x < PD.NOC_SPLIT_DRAM_X)
    if p.startswith("top"):
        return int(y < int(p[3:]))
    if p.startswith("bot"):
        return int(y >= int(p[3:]))
    if p.startswith("band"):
        w, e = (int(v) for v in p[4:].split("_"))
        return int(PD.NOC_SPLIT_DRAM_X - w <= x < PD.NOC_SPLIT_DRAM_X + e)
    raise ValueError(p)


def patched_swapped(x, y, pattern):
    if isinstance(pattern, str) and pattern.startswith("r7:"):
        p = pattern[3:]
        if p in ("xy", "x"):
            return _orig_swapped(x, y, p)
        return _pattern_swapped(x, y, p)
    return _orig_swapped(x, y, pattern)


def patched_noc_split(plan, *args, **kwargs):
    print(f"R7_PLAN regime={plan.regime} cores={plan.num_cores}", flush=True)
    if plan.regime in REGIMES and SPLIT != "none":
        return "r7:" + SPLIT
    return _orig_noc_split(plan, *args, **kwargs)


PD.noc_split = patched_noc_split
PD._swapped_core = patched_swapped

# Domain-sweep cells that are no production case: the 308 scenario with another shape / buffer.
import ttnn

_L1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
_EXTRA = {
    "D_W8": dict(shape=(1, 2048, 1024, 8)),  # R7, 16-B rows, DRAM
    "D_tiny": dict(shape=(1, 32, 64, 3)),  # R7, 2 tiles
    "D_mid": dict(shape=(1, 256, 256, 3)),  # R7, 2048 tiles, DRAM
    "D_512": dict(shape=(1, 512, 512, 3)),  # R7, 8192 tiles (~75 per core), DRAM (coordinator)
    "D_768": dict(shape=(1, 768, 768, 3)),  # R7, 18432 tiles (~168 per core), DRAM (coordinator)
    "L_W3": dict(shape=(1, 256, 256, 3), buffer=ttnn.BufferType.L1, memory_config=_L1),  # R7, L1 in/out
    "L_W16": dict(shape=(1, 256, 256, 16), buffer=ttnn.BufferType.L1, memory_config=_L1),  # R2 face_direct, L1
    "L_W8": dict(shape=(1, 256, 256, 8), buffer=ttnn.BufferType.L1, memory_config=_L1),  # 16-B rows on L1
}
for _cid, _over in _EXTRA.items():
    _sc = BENCH.SPEC.scenario_of(308)
    _sc.update(_over)
    _sc["case"] = _cid
    BENCH.SPEC.LOOSE_CASES.append({"inputs": (_sc,), "extras": {}})
    BENCH.CASES[_cid] = len(BENCH.SPEC.LOOSE_CASES) - 1
_cases = BENCH._selected_cases()
pytestmark = BENCH.pytestmark


@pytest.mark.parametrize("case_id,loose_index,inputs,axes,extras,notes", _cases)
def test_r7(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch):
    print(f"\nR7_SPLIT pattern={SPLIT} regimes={REGIMES}", flush=True)
    BENCH.test_bench(case_id, loose_index, inputs, axes, extras, notes, device, monkeypatch)
