# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Split credit-ahead multicast streams in a copy of the op (./op) vs the real op, eval/ccl_perf.py protocol.

  MCS="QR=1,KW=1,STAGE=3,LOOKAHEAD=1"  copy knobs (MCS_* in op/indexer_fused_program_descriptor.py)
  MCS_SEQ="base,cand,cand,base"        measured in this order, one ccl_perf.run (5 experiments) each
  MCS_OUT=<dir>, MCS_TAG=<name>        JSON per run: <dir>/<tag>/<i>_<name>.json
  MCS_S / MCS_MODEL / MCS_VARIANT / MCS_TOPO / MCS_LINKS  case (default Kimi S640 nope, ring, 2 links)
"""

import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import ttnn  # noqa: E402

from ttnn.operations.indexer_fused import indexer_fused as base_op  # noqa: E402
from ttnn.operations.indexer_fused.perf_experiments.mcast_injector_stream.op import (
    indexer_fused as cand_op,
)  # noqa: E402
from ttnn.operations.indexer_fused.perf_experiments.mcast_injector_stream.op import (  # noqa: E402
    indexer_fused_program_descriptor as cand_pd,
)
from eval.golden_tests.indexer_fused.helpers import IndexerCase, prepare_indexer_fused  # noqa: E402
from eval.golden_tests.indexer_fused.topology import ring_mock_meshes  # noqa: E402
from tests.ttnn.unit_tests.operations.indexer_fused.test_indexer_fused import (  # noqa: E402
    DEEPSEEK,
    FABRIC_PARAMS,
    GLM,
    KIMI,
    _axes,
    _inputs,
)

for _kv in os.environ.get("MCS", "").split(","):
    if _kv:
        _k, _v = _kv.split("=")
        setattr(cand_pd, f"MCS_{_k}", type(getattr(cand_pd, f"MCS_{_k}"))(int(_v)))
OPS = {"base": base_op, "cand": cand_op}
OUT = Path(os.environ.get("MCS_OUT", "/tmp/mcs"))
S = int(os.environ.get("MCS_S", "640"))
LINKS = int(os.environ.get("MCS_LINKS", "2"))
TOPO = {"ring": ttnn.Topology.Ring, "linear": ttnn.Topology.Linear}[os.environ.get("MCS_TOPO", "ring")]
MODEL = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[os.environ.get("MCS_MODEL", "kimi")]
VARIANT = os.environ.get("MCS_VARIANT", "nope")
WEIGHT = os.environ.get("MCS_WEIGHT")

RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


def _case_axes(tp_axis):
    ax = _axes(1 - tp_axis, TOPO, LINKS, False, VARIANT)
    if WEIGHT:
        ax["weight_dtype"] = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[WEIGHT]
    return ax


@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_measure(mesh_device, tp_axis):
    seq = os.environ.get("MCS_SEQ", "base,cand,cand,base").split(",")
    calls = {}
    for name in sorted(set(seq)):
        call, check = prepare_indexer_fused(
            _inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=OPS[name], **_case_axes(tp_axis)
        )
        check(call())
        calls[name] = call
    tag = os.environ.get("MCS_TAG", "run")
    for i, name in enumerate(seq):
        ccl_perf.run(
            mesh_device, calls[name], experiments=5, out_path=OUT / tag / f"{i}_{name}.json", label=f"{tag}:{name}"
        )


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_check(mesh_device, tp_axis):
    """Golden check of the candidate: the production three-chunk schedule, every device's q, weights and cache."""
    case = IndexerCase(
        _inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=cand_op, **_case_axes(tp_axis)
    )
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.check(case.call(), chunk, before)
