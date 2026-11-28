# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The real op vs op_copy (fused k FIN + SFPU key LayerNorm) on the Kimi PERF FOCUS case by the eval/ccl_perf.py protocol, alternating in one
session. Both are golden-checked first (IF_ABLATE unset). Results: KL_OUT/<label>_<round>.json, then
`python -m eval.ccl_perf compare base.json cand.json`.

    KL_ROUNDS=2 [IF_ABLATE=a] [IF_PERF_MODEL=deepseek] scripts/run_safe_pytest.sh \
        ttnn/ttnn/operations/indexer_fused/perf_experiments/key_ln_fused/test_op_ln.py -s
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
from .op_copy import indexer_fused as cand_op
from .op_copy import indexer_fused_program_descriptor as cand_pd

# one set of persistent counters / mailboxes per mesh, shared by both copies
importlib.import_module(cand_op.__module__)._RES_CACHE = importlib.import_module(base_op.__module__)._RES_CACHE

from eval.golden_tests.indexer_fused import helpers as H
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
ROUNDS = int(os.environ.get("KL_ROUNDS", "2"))
OUT = Path(os.environ.get("KL_OUT", str(Path(__file__).parent / "results")))
MODEL = os.environ.get("IF_PERF_MODEL", "kimi")
S = int(os.environ.get("IF_PERF_S", "640"))
TAG = (
    f"{MODEL}_S{S}_{os.environ.get('IF_PERF_VARIANT', 'nope')}_{os.environ.get('IF_PERF_TOPO', 'Ring')}_L{os.environ.get('IF_PERF_LINKS', '2')}_final"
    + (f"_abl-{'-'.join(sorted(ABLATE))}" if ABLATE else "")
)
RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_op_ln(mesh_device, tp_axis):
    model = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[MODEL]
    case = IndexerCase(
        _inputs(S, model),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=base_op,
        **_axes(
            1 - tp_axis,
            getattr(ttnn.Topology, os.environ.get("IF_PERF_TOPO", "Ring")),
            int(os.environ.get("IF_PERF_LINKS", "2")),
            False,
            os.environ.get("IF_PERF_VARIANT", "nope"),
        ),
    )
    ops = {k: v for k, v in {"base": base_op, "cand": cand_op}.items() if k in os.environ.get("KL_OPS", "base,cand")}
    if not ABLATE and not os.environ.get("KL_NOCHECK"):
        for name, op in ops.items():
            before = case.read_cache()
            case.check(case.call(op=op), 0, before)
            _, _, writes = case.reference(0)
            after = case.read_cache()
            b = case.slot * H.NUM_LAYERS + case.layer
            worst = min(
                (
                    H._pcc_rel_rms(after[d][b, 0, rows].float(), vals)
                    for d, (rows, vals) in writes.items()
                    if rows.numel()
                ),
                key=lambda t: (t[0], -t[1]),
            )
            print(f"golden check passed: {name} cache worst pcc {worst[0]:.6f} rel_rms {worst[1]:.5f}")
    for r in range(ROUNDS):
        order = list(ops) if (r + int(os.environ.get("KL_REVERSE", "0"))) % 2 == 0 else list(ops)[::-1]
        for name in order:
            op = ops[name]
            ccl_perf.run(
                mesh_device,
                lambda op=op: case.call(op=op),
                experiments=5,
                out_path=OUT / f"{TAG}_{name}_{r + 2 * int(os.environ.get('KL_REVERSE', '0'))}.json",
                label=f"{TAG} {name} r{r}",
            )
