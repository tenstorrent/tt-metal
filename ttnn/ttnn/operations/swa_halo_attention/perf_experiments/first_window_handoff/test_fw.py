# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""first_window_handoff bake-off: first-window ordering / handoff variants of the swa_halo_attention reader, run
through a copy of the op package (swa_fw/) so the full 8-chip DRAM / NoC contention is real.

  perf : FW_PERF_ORDER=base,ksplit scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k perf
         each variant: 1 warm-up call + N_CALLS measured calls, in FW_PERF_ORDER order (analyze_fw.py splits the
         CSV by variant in that order). FW_PERF_CHUNK=<CHUNKS key> for the domain sweep.
  corr : FW_CORR=<variant> scripts/run_safe_pytest.sh --run-all <this file> -k corr
"""

import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval.metrics import DEFAULT_TOLERANCES, Tolerance
from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.helpers import TOLERANCES, Case, call, run_case

sys.path.insert(0, str(Path(__file__).parent))
from fw_loader import load, load_graduated  # noqa: E402

_pkg = load()
_grad = load_graduated().swa_halo_attention
_exp = _pkg.swa_halo_attention
swa_halo_attention = None  # set per variant by _set ("grad" = the graduated package, else swa_fw + flags)
desc = sys.modules["swa_fw.swa_halo_attention_program_descriptor"]

N_CALLS = 5
TOL = Tolerance(pcc=TOLERANCES[(ttnn.bfloat8_b, True)], rms=DEFAULT_TOLERANCES[(ttnn.bfloat16, True)][1])

VARIANTS = {
    "base": [],
    "grad": [],  # graduated/: QW + HALFK + HALOCONST + DEFER2 + DEFERQ as unconditional code
    "ksplit": ["FW_KSPLIT"],  # (a) leader: K under its own trid barrier, push K + sem inc before q lands
    "halfk": ["FW_HALFK"],  # (b) each head-half core reads half of the K columns and cross-pushes them
    "ksplit_halfk": ["FW_KSPLIT", "FW_HALFK"],
    "defer2": ["FW_DEFER2"],  # (c) 2-block cores issue their first window after the 3-block cores' K+q landed
    "ksplit_defer2": ["FW_KSPLIT", "FW_DEFER2"],
    "qw": ["FW_QW"],  # (d) writer (BRISC, other NoC) reads q block 0 of the first query tile
    "ksplit_qw": ["FW_KSPLIT", "FW_QW"],
    "qwall": ["FW_QWALL"],  # (d) the writer is cb_q's only producer (all q blocks on the writer's NoC)
    "qw_halfk": ["FW_QW", "FW_HALFK"],
    "qw_defer2": ["FW_QW", "FW_DEFER2"],
    "qwall_halfk": ["FW_QWALL", "FW_HALFK"],
    "qwall_defer2": ["FW_QWALL", "FW_DEFER2"],
    "qwall_halfk_defer2": ["FW_QWALL", "FW_HALFK", "FW_DEFER2"],
    "qw_halfk_defer2": ["FW_QW", "FW_HALFK", "FW_DEFER2"],
    "qw_halfk_defer2h": ["FW_QW", "FW_HALFK", "FW_DEFER2", "FRAC=0.5"],
    "qw_halfk_hc": ["FW_QW", "FW_HALFK", "FW_HALOCONST"],
    "qw_halfk_hc_defer2": ["FW_QW", "FW_HALFK", "FW_HALOCONST", "FW_DEFER2"],
    "qw_hc": ["FW_QW", "FW_HALOCONST"],
    "qw_halfk_hc_defer2q": ["FW_QW", "FW_HALFK", "FW_HALOCONST", "FW_DEFER2", "FW_DEFERQ"],
    "qw_halfk_hc_defer2qh": ["FW_QW", "FW_HALFK", "FW_HALOCONST", "FW_DEFER2", "FW_DEFERQ", "FRAC=0.5"],
    "qw_halfk_defer2q": ["FW_QW", "FW_HALFK", "FW_DEFER2", "FW_DEFERQ"],
    "qw_defer2q": ["FW_QW", "FW_DEFER2", "FW_DEFERQ"],
    "qw_hc_defer2q": ["FW_QW", "FW_HALOCONST", "FW_DEFER2", "FW_DEFERQ"],
    "qw_halfk_hc_defer2h": ["FW_QW", "FW_HALFK", "FW_HALOCONST", "FW_DEFER2", "FRAC=0.5"],
}

CHUNKS = {
    "focus": (1, 5120, 10240),
    "first_chunk": (1, 0, 5120),
    "sp_wrapped_start": (0, 1280, 6400),
    "partial_end": (1, 5120, 9120),
}
CORR_CHUNKS = {
    "first_chunk": (0, 0, 5120),
    "steady_state": (1, 5120, 10240),
    "partial_unaligned_end": (1, 5120, 9000),
    "sp_wrapped_start": (0, 1280, 6400),
    "short_first_run": (1, 2496, 7616),
    "under_window": (0, 0, 50),
}

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def _set(variant):
    global swa_halo_attention
    swa_halo_attention = _grad if variant == "grad" else _exp
    flags = VARIANTS[variant]
    desc.FW_FLAGS = [f for f in flags if not f.startswith("FRAC=")]
    desc.DEFER_FRAC = next((float(f[5:]) for f in flags if f.startswith("FRAC=")), 1.0)


PERF_ORDER = [v for v in os.environ.get("FW_PERF_ORDER", "base").split(",") if v]
CORR = [v for v in os.environ.get("FW_CORR", "base").split(",") if v]


@pytest.mark.parametrize("variant", PERF_ORDER, ids=[f"perf_{v}" for v in PERF_ORDER])
def test_perf(mesh_device, variant):
    _set(variant)
    chunks = [c for c in os.environ.get("FW_PERF_CHUNK", "focus").split(",") if c]
    for ck in chunks:
        slot, start, end = CHUNKS[ck]
        case = Case(mesh_device, seed=0, slot=slot, start=start, end=end)
        for _ in range(N_CALLS + 1):
            out = call(swa_halo_attention, case)
            ttnn.deallocate(out)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)


@pytest.mark.parametrize("chunk", list(CORR_CHUNKS.values()), ids=list(CORR_CHUNKS.keys()))
@pytest.mark.parametrize("variant", CORR, ids=[f"corr_{v}" for v in CORR])
def test_corr_chunk(mesh_device, variant, chunk):
    import torch

    _set(variant)
    torch.manual_seed(42)
    slot, start, end = chunk
    case = Case(mesh_device, seed=42, slot=slot, start=start, end=end)
    out = run_case(swa_halo_attention, case, tolerance=TOL)
    ttnn.deallocate(out)


@pytest.mark.parametrize("variant", CORR, ids=[f"corr_{v}" for v in CORR])
def test_corr_sequence(mesh_device, variant):
    import torch

    _set(variant)
    torch.manual_seed(42)
    seq = [(0, 0, 5120), (0, 5120, 10240), (0, 10240, 12345)]
    case = Case(mesh_device, seed=43, slot=seq[0][0], start=seq[0][1], end=seq[0][2])
    for i, (slot, start, end) in enumerate(seq):
        if i:
            case.stage(slot=slot, start=start, end=end)
        out = run_case(swa_halo_attention, case, tolerance=TOL)
        ttnn.deallocate(out)


@pytest.mark.parametrize("chunk", list(CORR_CHUNKS.values()), ids=list(CORR_CHUNKS.keys()))
@pytest.mark.parametrize("variant", CORR, ids=[f"bitexact_{v}" for v in CORR])
def test_bitexact(mesh_device, variant, chunk):
    """The variant only reorders / reroutes the reads: its output and ring rows must be bit-identical to the baseline's
    on the same inputs (two Cases with the same seed = the same q / kv / ring / sink)."""
    import torch

    from eval.golden_tests.swa_halo_attention import reference as R
    from eval.golden_tests.swa_halo_attention.helpers import read_back

    slot, start, end = chunk
    res = {}
    for v in ("base", variant):
        _set(v)
        case = Case(mesh_device, seed=42, slot=slot, start=start, end=end)
        exp = case.expected(case.ring())[0] if v == "base" else None
        out = call(swa_halo_attention, case)
        res[v] = (read_back(out), case.ring())
        if exp is not None:
            got = res[v][0]
            pos = R.chunk_positions(start)
            real = [pos[i // R.TP] < end for i in range(len(got))]
            a = torch.cat([got[i][0, 0][real[i]] for i in range(len(got))]).flatten()
            e = torch.cat([exp[i][0, 0][real[i]] for i in range(len(got))]).flatten().to(torch.float32)
            print(f"FW_PCC base {chunk}: {torch.corrcoef(torch.stack([a, e]))[0, 1].item():.7f}")
        ttnn.deallocate(out)
    (ob, (kb, vb)), (oc, (kc, vc)) = res["base"], res[variant]
    for i in range(len(ob)):
        assert torch.equal(ob[i], oc[i]), f"chip {i}: output differs from baseline"
        assert torch.equal(kb[i], kc[i]) and torch.equal(vb[i], vc[i]), f"chip {i}: ring differs from baseline"
    print(f"FW_BITEXACT {variant} {chunk}: identical to base on all {len(ob)} chips")
