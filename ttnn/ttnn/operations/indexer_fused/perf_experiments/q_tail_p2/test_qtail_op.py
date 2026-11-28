# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The real op vs op_copy variants (op_copy QT flags) by the eval/ccl_perf.py protocol, alternating in one session.

QT_VARIANTS  comma list of name=flags ("base" = the real op, "patched" = op_patched (the real op + q_last_block_bf8.patch), "psplit" = op_patched_split (+ q_noc0_share.patch); flags joined by '+', "wrn0" = Q writer on NoC0),
             e.g. "base,fuse=fuse,wrn0=wrn0"
QT_MODE      harness (default) | zones (one synced traced burst of the first variant, run under --profile)
QT_ROUNDS    alternating rounds (default 2); QT_NOCHECK skips the golden check; IF_ABLATE, IF_PERF_MODEL, IF_PERF_S,
             IF_PERF_VARIANT, IF_FP32 (fp32_dest_acc_en), IF_WDT (bf16 weights) as in test_indexer_fused_perf.py.

    QT_VARIANTS=base,fuse=fuse scripts/run_safe_pytest.sh --no-precompile \
        ttnn/ttnn/operations/indexer_fused/perf_experiments/q_tail_p2/test_qtail_op.py -s
"""

import importlib
import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)
if os.environ.get("QT_MODE") == "zones":
    os.environ.pop("TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", None)

import pytest
import importlib

torch = importlib.import_module("torch")  # ttnn forbids a global torch import (pre-commit)
import ttnn

from ttnn.operations.indexer_fused import indexer_fused as base_op
from ttnn.operations.indexer_fused import indexer_fused_program_descriptor as base_pd
from .op_copy import indexer_fused as cand_op
from .op_copy import indexer_fused_program_descriptor as cand_pd
from .op_patched import indexer_fused as patched_op
from .op_patched import indexer_fused_program_descriptor as patched_pd
from .op_patched_split import indexer_fused as psplit_op
from .op_patched_split import indexer_fused_program_descriptor as psplit_pd

importlib.import_module(cand_op.__module__)._RES_CACHE = importlib.import_module(base_op.__module__)._RES_CACHE
importlib.import_module(patched_op.__module__)._RES_CACHE = importlib.import_module(base_op.__module__)._RES_CACHE
importlib.import_module(psplit_op.__module__)._RES_CACHE = importlib.import_module(base_op.__module__)._RES_CACHE

from eval.golden_tests.indexer_fused.helpers import IndexerCase, _pcc_rel_rms, device_torch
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
patched_pd.ABLATE = ABLATE
_base_hash = patched_pd._hash
patched_pd._hash = lambda key: _base_hash(("q_tail_p2 patched", key))  # own program-cache entry
psplit_pd.ABLATE = ABLATE
_split_hash = psplit_pd._hash
psplit_pd._hash = lambda key: _split_hash(("q_tail_p2 psplit", key))
ROUNDS = int(os.environ.get("QT_ROUNDS", "2"))
OUT = Path(os.environ.get("QT_OUT", str(Path(__file__).parent / "results")))
MODEL = os.environ.get("IF_PERF_MODEL", "kimi")
S = int(os.environ.get("IF_PERF_S", "640"))
VAR = os.environ.get("IF_PERF_VARIANT", "nope")
FP32 = bool(int(os.environ.get("IF_FP32", "0")))
WDT = os.environ.get("IF_WDT", "bf8")
MODE = os.environ.get("QT_MODE", "harness")
TAG = (
    f"{MODEL}_{VAR}_S{S}"
    + ("_fp32" if FP32 else "")
    + ("_wbf16" if WDT == "bf16" else "")
    + (f"_abl-{'-'.join(sorted(ABLATE))}" if ABLATE else "")
)
RING = [pytest.param(shape, tp, id=f"{shape[0]}x{shape[1]}") for shape, tp in ring_mock_meshes()[:1]]


def _variants():
    out = []
    for item in os.environ.get("QT_VARIANTS", "base,fuse=fuse").split(","):
        name, _, flags = item.partition("=")
        if name in ("base", "patched", "psplit"):
            out.append((name, name))
        else:
            out.append((name, frozenset(f for f in flags.split("+") if f)))
    return out


def _call(case, flags):
    if flags == "base":
        return case.call(op=base_op)
    if flags == "patched":
        return case.call(op=patched_op)
    if flags == "psplit":
        return case.call(op=psplit_op)
    split = [f for f in flags if f.startswith("s") and "of" in f]
    cand_pd.QT = frozenset(f for f in flags if f != "wrn0" and f not in split)
    cand_pd.QT_WR_NOC = ttnn.NOC.NOC_0 if "wrn0" in flags else ttnn.NOC.NOC_1
    cand_pd.QT_SPLIT = tuple(int(v) for v in split[0][1:].split("of")) if split else None
    return case.call(op=cand_op)


def _q_metrics(case, out):
    q_ref, _, _ = case.reference(0)
    worst = None
    dev = device_torch(out[0], case.mesh_shape)
    for (r, c), actual in dev.items():
        m = _pcc_rel_rms(actual.float(), q_ref[r, c])
        worst = m if worst is None or m[0] < worst[0] else worst
    return worst, dev


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "device_params", [{**FABRIC_PARAMS, "trace_region_size": ccl_perf.TRACE_REGION_SIZE}], indirect=True, ids=["fabric"]
)
@pytest.mark.parametrize("mesh_device,tp_axis", RING, indirect=["mesh_device"])
def test_qtail_op(mesh_device, tp_axis):
    model = {"kimi": KIMI, "glm": GLM, "deepseek": DEEPSEEK}[MODEL]
    axes = _axes(1 - tp_axis, ttnn.Topology.Ring, 2, FP32, VAR)
    if WDT == "bf16":
        axes["weight_dtype"] = ttnn.bfloat16
    case = IndexerCase(_inputs(S, model), mesh_device=mesh_device, extras={"seed": 1}, op=base_op, **axes)
    variants = _variants()
    if MODE == "zones":
        name, flags = variants[0]
        spin = ccl_perf.spin_op(mesh_device)
        spin()
        _call(case, flags)
        ttnn.synchronize_device(mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        spin()
        for _ in range(5):
            _call(case, flags)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        ttnn.release_trace(mesh_device, tid)
        ttnn.synchronize_device(mesh_device)
        return
    if not ABLATE and not os.environ.get("QT_NOCHECK"):
        base_q = None
        for name, flags in variants:
            before = case.read_cache()
            out = _call(case, flags)
            case.check(out, 0, before)
            (pcc, rms), dev = _q_metrics(case, out)
            same = ""
            if base_q is None:
                base_q = dev
            else:
                same = f" bit-identical-to-first {all(torch.equal(dev[k], base_q[k]) for k in dev)}"
            print(f"golden check passed: {name} q pcc {pcc:.6f} rel-rms {rms:.5f}{same}")
    for r in range(ROUNDS):
        order = variants if r % 2 == 0 else variants[::-1]
        for name, flags in order:
            ccl_perf.run(
                mesh_device,
                lambda flags=flags: _call(case, flags),
                experiments=5,
                out_path=OUT / f"{TAG}_{name}_{r}.json",
                label=f"{TAG} {name} r{r}",
            )
