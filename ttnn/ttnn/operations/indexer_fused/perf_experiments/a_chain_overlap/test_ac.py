# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""a_chain_overlap bake-off on the Kimi S640 PERF FOCUS case (1x4 ring, 2 links).

base = the real op (ttnn.operations.indexer_fused), cand = the copy in ./op with the AC knobs.
  AC="name=val,..."   copy knobs (kernel defines AC_<NAME>)
  IF_ABLATE=q,hidden,kw  stubbed payloads on both (wrong output, no golden check)
  AC_SEQ="base,cand,base,cand"  measured in this order, one ccl_perf.run (5 experiments) each
  AC_OUT=<dir>        JSON per run
  AC_OP=base|cand     test_synced: which op the synced profile runs
"""

import os
from pathlib import Path

from eval import ccl_perf

if not os.environ.get("AC_PROFILE"):
    for _k, _v in ccl_perf.PROFILER_ENV.items():
        os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import ttnn  # noqa: E402

from ttnn.operations.indexer_fused import indexer_fused as base_op  # noqa: E402
from ttnn.operations.indexer_fused import indexer_fused_program_descriptor as base_pd  # noqa: E402
import importlib  # noqa: E402

_CAND = "ttnn.operations.indexer_fused.perf_experiments.a_chain_overlap." + os.environ.get("AC_CAND_PKG", "op")
cand_op = importlib.import_module(_CAND + ".indexer_fused").indexer_fused
cand_pd = importlib.import_module(_CAND + ".indexer_fused_program_descriptor")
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

ABL = frozenset(a for a in os.environ.get("IF_ABLATE", "").split(",") if a)
base_pd.ABLATE = ABL
cand_pd.ABLATE = ABL
cand_pd.AC = {kv.split("=")[0]: kv.split("=")[1] for kv in os.environ.get("AC", "").split(",") if kv}
OPS = {"base": base_op, "cand": cand_op}
OUT = Path(os.environ.get("AC_OUT", "/tmp/ac"))
S = int(os.environ.get("AC_S", "640"))
LINKS = int(os.environ.get("AC_LINKS", "2"))
TOPO = {"ring": ttnn.Topology.Ring, "linear": ttnn.Topology.Linear}[os.environ.get("AC_TOPO", "ring")]
MODEL = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[os.environ.get("AC_MODEL", "kimi")]
VARIANT = os.environ.get("AC_VARIANT", "nope")

RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


def _case_axes(tp_axis):
    return _axes(1 - tp_axis, TOPO, LINKS, False, VARIANT)


@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_measure(mesh_device, tp_axis):
    calls = {}
    for name in sorted(set(os.environ.get("AC_SEQ", "base,cand,base,cand").split(","))):
        call, check = prepare_indexer_fused(
            _inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=OPS[name], **_case_axes(tp_axis)
        )
        if not ABL:
            check(call())
        calls[name] = call
    tag = os.environ.get("AC_TAG", "run")
    for i, name in enumerate(os.environ.get("AC_SEQ", "base,cand,base,cand").split(",")):
        ccl_perf.run(
            mesh_device, calls[name], experiments=5, out_path=OUT / tag / f"{i}_{name}.json", label=f"{tag}:{name}"
        )


@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": 1 << 20}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_synced(mesh_device, tp_axis):
    case = IndexerCase(
        _inputs(S, MODEL),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=OPS[os.environ.get("AC_OP", "cand")],
        **_case_axes(tp_axis),
    )
    spin = ccl_perf.spin_op(mesh_device)
    spin()
    case.call()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    spin()
    for _ in range(5):
        case.call()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    ttnn.release_trace(mesh_device, tid)
    ttnn.synchronize_device(mesh_device)


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_check(mesh_device, tp_axis):
    """Golden check of the candidate on the focus shape: the production three-chunk schedule (aligned full, partial,
    rotated continuation), every device's q, weights and cache against helpers.TOLERANCES."""
    case = IndexerCase(
        _inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=cand_op, **_case_axes(tp_axis)
    )
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.check(case.call(), chunk, before)


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_pcc(mesh_device, tp_axis):
    """PCC of the cache rows and the head weights against the reference, base vs cand, chunk 0 (worst device)."""
    import torch
    from eval.golden_tests.indexer_fused.helpers import NUM_LAYERS, device_torch

    def pcc(a, b):
        return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])

    res = {}
    for name, op in OPS.items():
        case = IndexerCase(_inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=op, **_case_axes(tp_axis))
        case.load_chunk(0)
        _, w = case.call()
        q_ref, w_ref, writes = case.reference(0)
        after = case.read_cache()
        b = case.slot * NUM_LAYERS + case.layer
        cache_p = min(pcc(after[d][b, 0, rows].float(), vals) for d, (rows, vals) in writes.items() if rows.numel())
        w_dev = device_torch(w, case.mesh_shape)
        w_p = min(pcc(t.float(), w_ref[d]) for d, t in w_dev.items())
        res[name] = (cache_p, w_p, {d: after[d][b, 0, rows] for d, (rows, vals) in writes.items()})
        print(f"AC_PCC {name}: cache {cache_p:.6f} weights {w_p:.6f}")
    same = all(torch.equal(res["base"][2][d], res["cand"][2][d]) for d in res["base"][2])
    print(f"AC_PCC cache bit-identical base vs cand: {same}")


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_probe_dirs(mesh_device, tp_axis):
    """Fabric forwarding direction for every chip pair of the 1x4 ring (which way a 2-hop unicast goes)."""
    shape = tuple(mesh_device.shape)
    coords = [(r, c) for r in range(shape[0]) for c in range(shape[1])]
    for a in coords:
        for b in coords:
            if a == b:
                continue
            na = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*a))
            nb = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*b))
            print(f"AC_DIR {a}->{b}: {ttnn.get_eth_forwarding_direction(na, nb)}")
