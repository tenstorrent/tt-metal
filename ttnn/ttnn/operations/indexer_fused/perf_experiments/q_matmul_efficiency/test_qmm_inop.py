# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""In-op A/B on the Kimi S640 PERF FOCUS case (1x4 ring, 2 links): base = the real op, cand = ./op (raw row-MOP
Q matmul). Env: IF_ABLATE (comma list, both ops), QMM_SEQ (order), QMM_OUT (result dir), QMM_TAG.

    scripts/run_safe_pytest.sh --no-precompile -s --import-mode=prepend \\
        ttnn/ttnn/operations/indexer_fused/perf_experiments/q_matmul_efficiency/test_qmm_inop.py
"""

import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import ttnn  # noqa: E402

from ttnn.operations.indexer_fused import indexer_fused as base_op  # noqa: E402
from ttnn.operations.indexer_fused import indexer_fused_program_descriptor as base_pd  # noqa: E402
from ttnn.operations.indexer_fused.perf_experiments.q_matmul_efficiency.op import indexer_fused as cand_op  # noqa: E402
from ttnn.operations.indexer_fused.perf_experiments.q_matmul_efficiency.op import (  # noqa: E402
    indexer_fused_program_descriptor as cand_pd,
)
from eval.golden_tests.indexer_fused.helpers import prepare_indexer_fused  # noqa: E402
from eval.golden_tests.indexer_fused.topology import ring_mock_meshes  # noqa: E402
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import (
    FABRIC_PARAMS,
    KIMI,
    _axes,
    _inputs,
)  # noqa: E402

ABL = frozenset(a for a in os.environ.get("IF_ABLATE", "").split(",") if a)
base_pd.ABLATE = ABL
cand_pd.ABLATE = ABL
OPS = {"base": base_op, "cand": cand_op}
OUT = Path(os.environ.get("QMM_OUT", str(Path(__file__).parent / "inop")))
SEQ = os.environ.get("QMM_SEQ", "base,cand,cand,base").split(",")
RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_measure(mesh_device, tp_axis):
    calls = {}
    for name in sorted(set(SEQ)):
        call, check = prepare_indexer_fused(
            _inputs(640, KIMI),
            mesh_device=mesh_device,
            extras={"seed": 1},
            op=OPS[name],
            **_axes(1 - tp_axis, ttnn.Topology.Ring, 2, False, "nope"),
        )
        if not ABL:
            check(call())
        calls[name] = call
    tag = os.environ.get("QMM_TAG", "run")
    for i, name in enumerate(SEQ):
        ccl_perf.run(
            mesh_device, calls[name], experiments=5, out_path=OUT / tag / f"{i}_{name}.json", label=f"{tag}:{name}"
        )
