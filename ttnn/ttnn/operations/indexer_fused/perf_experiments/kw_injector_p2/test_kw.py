# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""[wk | wp] injector variants in a copy of the op (./op) vs the real op, eval/ccl_perf.py protocol.

  KWP_SEQ="base,FIRST,FIRST,base"   names measured in order; "base" = the real op, any other name = the copy with
                                    the KWP defines of that name (VARIANTS below), one ccl_perf.run (5 experiments) each
  KWP_OUT=<dir>, KWP_TAG=<name>     JSON per run: <dir>/<tag>/<i>_<name>.json
  KWP_S / KWP_MODEL / KWP_VARIANT / KWP_TOPO / KWP_LINKS   case (default Kimi S640 nope, ring, 2 links)
  KWP_ZV=<name>                     test_synced: the variant traced for zones (KWP_ZONES added)
"""

import os
from pathlib import Path

from eval import ccl_perf

if not os.environ.get("KWP_ZV"):  # zone traces need the device log dumped to files
    for _k, _v in ccl_perf.PROFILER_ENV.items():
        os.environ.setdefault(_k, _v)
else:
    os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")

import pytest  # noqa: E402
import ttnn  # noqa: E402

from ttnn.operations.indexer_fused import indexer_fused as base_op  # noqa: E402
from ttnn.operations.indexer_fused.perf_experiments.kw_injector_p2.op import indexer_fused as cand_op  # noqa: E402
from ttnn.operations.indexer_fused.perf_experiments.kw_injector_p2.op import (  # noqa: E402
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

VARIANTS = {
    "copy": {},
    "FIRST": {"FIRST": 1},
}


def _parse(name):
    """A VARIANTS key, or K=V+K=V define list."""
    if name in VARIANTS:
        return dict(VARIANTS[name])
    return {kv.split("=")[0]: kv.split("=")[1] for kv in name.split("+")}


OUT = Path(os.environ.get("KWP_OUT", "/tmp/kwp"))
S = int(os.environ.get("KWP_S", "640"))
LINKS = int(os.environ.get("KWP_LINKS", "2"))
TOPO = {"ring": ttnn.Topology.Ring, "linear": ttnn.Topology.Linear}[os.environ.get("KWP_TOPO", "ring")]
MODEL = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[os.environ.get("KWP_MODEL", "kimi")]
VARIANT = os.environ.get("KWP_VARIANT", "nope")

RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


def _case_axes(tp_axis):
    return _axes(1 - tp_axis, TOPO, LINKS, False, VARIANT)


def _op(name):
    if name == "base":
        return base_op
    kwp = _parse(name)

    def call(*a, **k):
        cand_pd.KWP = kwp
        return cand_op(*a, **k)

    return call


@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_measure(mesh_device, tp_axis):
    seq = os.environ.get("KWP_SEQ", "base,copy,copy,base").split(",")
    calls = {}
    for name in dict.fromkeys(seq):
        call, check = prepare_indexer_fused(
            _inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=_op(name), **_case_axes(tp_axis)
        )
        out = call()
        if "RUNREAD" not in name:  # RUNREAD is a timing probe (wrong tile order by design)
            check(out)
        calls[name] = call
    tag = os.environ.get("KWP_TAG", "run")
    for i, name in enumerate(seq):
        ccl_perf.run(
            mesh_device, calls[name], experiments=5, out_path=OUT / tag / f"{i}_{name}.json", label=f"{tag}:{name}"
        )


@pytest.mark.parametrize("device_params", [FABRIC_PARAMS], indirect=True, ids=["fabric"])
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_check(mesh_device, tp_axis):
    """Golden check: the production three-chunk schedule, every device's q, weights and cache."""
    for name in os.environ.get("KWP_CHECK", "FIRST").split(","):
        case = IndexerCase(
            _inputs(S, MODEL), mesh_device=mesh_device, extras={"seed": 1}, op=_op(name), **_case_axes(tp_axis)
        )
        for chunk in range(len(case.schedule)):
            case.load_chunk(chunk)
            before = case.read_cache()
            case.check(case.call(), chunk, before)


@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": 1 << 20}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_synced(mesh_device, tp_axis):
    """Zones of one variant as ccl_perf runs it (spin, then traced calls)."""
    kwp = _parse(os.environ.get("KWP_ZV", "copy"))
    kwp["ZONES"] = 1
    cand_pd.ABLATE = frozenset(a for a in os.environ.get("KWP_ABL", "").split(",") if a)
    case = IndexerCase(
        _inputs(S, MODEL),
        mesh_device=mesh_device,
        extras={"seed": 1},
        op=_op("+".join(f"{k}={v}" for k, v in kwp.items())),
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
    # Dump and copy the device log while the device lock is held (siblings share generated/profiler).
    ttnn.ReadDeviceProfiler(mesh_device)
    import shutil

    shutil.copy("generated/profiler/.logs/profile_log_device.csv", os.environ.get("KWP_ZOUT", "/tmp/kwp_zones.csv"))
