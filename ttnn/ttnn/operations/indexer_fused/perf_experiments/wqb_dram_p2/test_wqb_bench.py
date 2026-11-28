# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""wq_b stream alone (bench.py) on every chip of the 1x4 ring, eval/ccl_perf.py protocol (5 experiments).

    WB_VARIANTS=base,noc1 [WB_MODEL=kimi|glm|deepseek] [WB_ROUNDS=1] scripts/run_safe_pytest.sh \
        ttnn/ttnn/operations/indexer_fused/perf_experiments/wqb_dram_p2/test_wqb_bench.py -s

Each variant is checked bit-exact on every chip first. Results: results/bench_<model>_<variant>_<round>.json.
"""

import json
import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

import pytest
import ttnn

from eval.golden_tests.indexer_fused.topology import ring_mock_meshes
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import FABRIC_PARAMS

from . import bench

N0, N1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
EAST = {int(b) for b in os.environ.get("WB_EAST", "4,5,6,7").split(",")}
ROWS = {int(b) for b in os.environ.get("WB_ROWS", "0,4").split(",")}


def _rows_only(rows):
    return lambda i, qrow, bank: "ncrisc" if qrow in rows else "idle"


VARIANTS = {
    "base": {},
    "contig": dict(cmap="contiguous"),
    "noc1": dict(mode="brisc"),
    "ncrisc_noc1": dict(ncrisc_noc=N1),
    "brisc_noc0": dict(mode="brisc", brisc_noc=N0),
    "split": dict(mode="split"),
    "flat": dict(barrier_rows=0),
    "b1": dict(barrier_rows=1),
    "b8": dict(barrier_rows=8),
    "east_noc1": dict(mode=lambda i, qrow, bank: "brisc" if bank in EAST else "ncrisc"),
    "west_noc1": dict(mode=lambda i, qrow, bank: "ncrisc" if bank in EAST else "brisc"),
    "runs16": dict(runs=16),
    "runs16_east_noc1": dict(runs=16, mode=lambda i, qrow, bank: "brisc" if qrow in EAST else "ncrisc"),
    "rows": dict(mode=_rows_only(ROWS)),
    "rows_noc1": dict(mode=lambda i, qrow, bank: "brisc" if qrow in ROWS else "idle"),
    "stagger": dict(stagger=6),
    "contig_east_noc1": dict(cmap="contiguous", mode=lambda i, qrow, bank: "brisc" if qrow in EAST else "ncrisc"),
}
for _b in range(8):
    VARIANTS[f"bank{_b}_noc1"] = dict(mode=lambda i, qrow, bank, _b=_b: "brisc" if bank == _b else "ncrisc")
    VARIANTS[f"bank{_b}_nc1"] = dict(mode=lambda i, qrow, bank, _b=_b: "ncrisc1" if bank == _b else "ncrisc")
VARIANTS["rows04_b4nc1"] = dict(
    mode=lambda i, qrow, bank: "ncrisc1" if bank == 4 else ("ncrisc" if bank == 0 else "idle")
)
for _tag, _xs in (
    ("0123", {0, 1, 2, 3}),
    ("456", {4, 5, 6}),
    ("012", {0, 1, 2}),
    ("3456", {3, 4, 5, 6}),
    ("56", {5, 6}),
):
    VARIANTS[f"b4x{_tag}_noc1"] = dict(
        mode=lambda i, qrow, bank, _xs=_xs: "brisc" if bank == 4 and i % 8 in _xs else "ncrisc"
    )
# other endpoints of a bank (virtual): bank b's three ports sit at (17 or 18, 12 + 3 * (b % 4) + idx)
for _b, _idx in ((0, 0), (0, 1), (4, 0), (4, 1)):
    _xy = (17 + _b // 4, 12 + 3 * (_b % 4) + _idx)
    VARIANTS[f"bank{_b}_port{_idx}"] = dict(ports={_b: _xy})
    VARIANTS[f"rows04_b{_b}port{_idx}"] = dict(ports={_b: _xy}, mode=_rows_only({0, 4}))
for _a, _b in ((0, 4), (0, 1), (1, 5), (4, 5), (2, 6)):
    VARIANTS[f"rows{_a}{_b}"] = dict(mode=_rows_only({_a, _b}))
for _r in range(8):
    VARIANTS[f"row{_r}"] = dict(mode=_rows_only({_r}))
    VARIANTS[f"row{_r}_noc1"] = dict(mode=lambda i, qrow, bank, _r=_r: "brisc" if qrow == _r else "idle")

MODELS = {"kimi": (48, 128), "glm": (64, 128), "deepseek": (48, 256)}
MODEL = os.environ.get("WB_MODEL", "kimi")
SELECTED = [v for v in os.environ.get("WB_VARIANTS", "base").split(",") if v]
ROUNDS = int(os.environ.get("WB_ROUNDS", "1"))
OUT = Path(os.environ.get("WB_OUT", str(Path(__file__).parent / "results")))
RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_wqb_bench(mesh_device, tp_axis):
    Kt, Nq_t = MODELS[MODEL]
    banks = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).num_banks
    geo = bench.Geo(mesh_device, Kt, Nq_t, banks)
    w, land = bench.make_tensors(mesh_device, Kt, Nq_t)
    pr = bench.probe(mesh_device, w, banks)
    for d, chip in enumerate(pr):
        print(f"WB_PROBE chip{d} {json.dumps(chip)}", flush=True)
    bad = {}
    progs = {}
    for name in SELECTED:
        plan, desc = bench.build(mesh_device, geo, w, land, VARIANTS[name])
        ttnn.generic_op([w, land], desc)
        ttnn.synchronize_device(mesh_device)
        active = [i for i, p in enumerate(plan) if p["ncrisc"][0] or p["brisc"][0]]
        errs = bench.check(w, land, geo, plan) if len(active) == bench.NQ else []
        if errs:
            print(f"WB_WRONG {name}: {errs}", flush=True)
            bad[name] = errs
            continue
        progs[name] = desc
    for r in range(ROUNDS):
        order = list(progs) if r % 2 == 0 else list(progs)[::-1]
        for name in order:
            desc = progs[name]
            doc = ccl_perf.run(
                mesh_device,
                lambda desc=desc: ttnn.generic_op([w, land], desc),
                experiments=5,
                out_path=OUT / f"bench_{MODEL}_{name}_{r}.json",
                label=f"bench {MODEL} {name} r{r}",
                log=None,
            )
            s = doc["summary"]
            pc = " ".join(f"{v['mean']:.2f}" for v in s["per_chip"].values())
            print(
                f"WB_RESULT {MODEL} {name:18s} r{r} fastest {s['fastest']['mean']:.2f} slowest {s['slowest']['mean']:.2f}"
                f" per_chip {pc}",
                flush=True,
            )
    assert not bad, bad
