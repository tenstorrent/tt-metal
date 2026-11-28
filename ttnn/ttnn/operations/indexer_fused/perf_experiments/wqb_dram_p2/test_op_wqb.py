# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The real op vs op (wq_b banks on NoC1: WQB_NOC1_BANKS) on the Kimi PERF FOCUS case by the eval/ccl_perf.py protocol, alternating in one
session. Both are golden-checked first (IF_ABLATE unset). Results: WQ_OUT/<label>_<round>.json, then
`python -m eval.ccl_perf compare base.json cand.json`.

    WQ_ROUNDS=2 [IF_ABLATE=a] [IF_PERF_MODEL=deepseek] scripts/run_safe_pytest.sh \
        ttnn/ttnn/operations/indexer_fused/perf_experiments/wqb_dram_p2/test_op_wqb.py -s
"""

import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

import pytest
import ttnn

import importlib

from ttnn.operations.indexer_fused import indexer_fused as base_op
from ttnn.operations.indexer_fused import indexer_fused_program_descriptor as base_pd
from .op import indexer_fused as cand_op
from .op import indexer_fused_program_descriptor as cand_pd

# one set of persistent counters / mailboxes per mesh, shared by both copies
importlib.import_module(cand_op.__module__)._RES_CACHE = importlib.import_module(base_op.__module__)._RES_CACHE

from eval.golden_tests.indexer_fused.helpers import IndexerCase
from eval.golden_tests.indexer_fused.topology import ring_mock_meshes
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import (
    DEEPSEEK,
    FABRIC_PARAMS,
    GLM,
    KIMI,
    _axes,
    _inputs,
)

ABLATE = frozenset(a for a in os.environ.get("IF_ABLATE", "").split(",") if a)
base_pd.ABLATE = ABLATE
cand_pd.ABLATE = ABLATE
ROUNDS = int(os.environ.get("WQ_ROUNDS", "2"))
OUT = Path(os.environ.get("WQ_OUT", str(Path(__file__).parent / "results")))
MODEL = os.environ.get("IF_PERF_MODEL", "kimi")
S = int(os.environ.get("IF_PERF_S", "640"))
TOPO = os.environ.get("IF_PERF_TOPO", "Ring")
LINKS = int(os.environ.get("IF_PERF_LINKS", "2"))
WDT = os.environ.get("IF_PERF_WDTYPE", "bf8")


def AXES(tp_axis):
    a = _axes(1 - tp_axis, getattr(ttnn.Topology, TOPO), LINKS, False, os.environ.get("IF_PERF_VARIANT", "nope"))
    a["weight_dtype"] = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[WDT]
    return a


TAG = f"{MODEL}_S{S}_{os.environ.get('IF_PERF_VARIANT', 'nope')}_{TOPO}_L{LINKS}_{WDT}" + (
    f"_abl-{'-'.join(sorted(ABLATE))}" if ABLATE else ""
)
RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_op_wqb(mesh_device, tp_axis):
    model = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[MODEL]
    case = IndexerCase(
        _inputs(S, model),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=base_op,
        **AXES(tp_axis),
    )
    ops = {"base": base_op, "cand": cand_op}
    ops = {k: v for k, v in ops.items() if k == "base" or os.environ.get("WQ_OPS", "base,cand") != "base"}
    if not ABLATE and not os.environ.get("WQ_NOCHECK"):
        for name, op in ops.items():
            before = case.read_cache()
            case.check(case.call(op=op), 0, before)
            print(f"golden check passed: {name}")
    for r in range(ROUNDS):
        order = list(ops) if r % 2 == 0 else list(ops)[::-1]
        for name in order:
            op = ops[name]
            ccl_perf.run(
                mesh_device,
                lambda op=op: case.call(op=op),
                experiments=5,
                out_path=OUT / f"{TAG}_{name}_{r}.json",
                label=f"{TAG} {name} r{r}",
            )
