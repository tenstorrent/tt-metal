# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.experimental.moe_block.flat_routed_expert on one Blackhole chip (a p150, or one chip of a Galaxy): accuracy,
determinism and device time, each its own test over the same cases.

A case is a model config (flat_cases.MODELS: the expert shapes and activation) at a test config: the stage and chunk
that set the chip's load (experts per chip, capacity), how the routing spreads the tokens over those experts, and the
device time the op is expected to take there.

* test_flat_expert_accuracy: every routed row against a torch reference of the bfp4-quantized weights.
* test_flat_expert_determinism: CALLS calls on the same inputs, bit-identical on the device (op_checks.DeterminismMarker).
* test_flat_expert_perf: the op's device time from the real-time profiler (the median of op_checks.PERF_RUNS (5)
  calls) against its baseline in FLAT_US (a Galaxy chip's; on a p150 the time is logged, not gated).

Weights: flat_cases.weight_sets (seeded random, N_W sets round-robin over the experts)."""

import functools
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(HERE.parent))
from op_checks import PERF_RUNS, DeterminismMarker, check_perf, machine, median_us, op_device_times  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cases = _load("flat_cases", HERE / "flat_cases.py")
weights_py = _load(
    "flat_routed_expert_weights",
    REPO / "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/flat_routed_expert_weights.py",
)

FLAT_OPS = {"flat_routed_expert": "moe_block/flat_routed_expert/device/kernels"}
CALLS = 10  # (determinism calls; perf: PERF_RUNS)
PCC = 0.99
# The op's device time (us; the median of PERF_RUNS calls) by case id, on one chip of a Blackhole Galaxy - gated there
# only (a p150's chip runs at its own clock: its numbers are logged, not checked).
FLAT_US = {
    "dsv41_flash-8x4-10240-uniform": 730.4,
    "dsv41_flash-8x4-5120-hot": 1736.5,
    "dsv41_flash-8x4-5120-uniform": 641.9,
    "dsv41_flash-8x4-5120-zipf": 684.8,
    "glm53-4x4-5120-uniform": 1005.8,
    "glm53-4x4-7680-uniform": 1115.4,
    "glm53-8x4-10240-uniform": 721.2,
    "glm53-8x4-10240-zipf": 714.5,
    "glm53-8x4-5120-hot": 1426.4,
    "glm53-8x4-5120-uniform": 529.4,
    "glm53-8x4-5120-zipf": 551.1,
    "glm53_flash-8x4-5120-uniform": 387.9,
    "k27-8x4-5120-uniform": 848.7,
    "k3-4x4-2560-uniform": 2606.5,
    "k3-8x4-10240-uniform": 1446.8,
    "k3-8x4-5120-hot": 1860.7,
    "k3-8x4-5120-uniform": 1348.8,
    "k3-8x4-5120-zipf": 1460.9,
    "m3-8x4-5120-uniform": 415.5,
}


# ---------------------------------------------------------------------------------------------------------------------
# Routing: how a chip's tokens spread over its experts. Each returns the per-expert row counts (each <= capacity).
# ---------------------------------------------------------------------------------------------------------------------


def _uniform(md, pc, chunk, seed):
    return cases.uniform_counts(md["E"], md["K"], pc["epc"], chunk, seed)


def _hot(md, pc, chunk, seed):
    """Expert 0 takes every token of the chunk (the capacity), the rest a uniform share: the slowest expert's worst."""
    return [chunk] + _uniform(md, pc, chunk, seed)[1:]


def _zipf(md, pc, chunk, seed):
    """The uniform total, spread by a Zipf(1.2) over a random order of the experts (hot and cold experts)."""
    total, E = sum(_uniform(md, pc, chunk, seed)), pc["epc"]
    g = torch.Generator().manual_seed(seed)
    w = 1.0 / torch.arange(1, E + 1, dtype=torch.float64) ** 1.2
    w = w[torch.randperm(E, generator=g)]
    return [min(chunk, int(v)) for v in (w / w.sum() * total).round()]


EDGE_COUNTS = (1, 31, 32, 33, 63, 64, 255, 256, 257, 0)


def _edges(md, pc, chunk, seed):
    """Counts at the tile (32) and helper-relay (256) edges, plus empty experts."""
    return [EDGE_COUNTS[e % len(EDGE_COUNTS)] for e in range(pc["epc"])]


def _sparse(md, pc, chunk, seed):
    """Every other expert empty (a chip whose routing skips half its experts)."""
    return [c if e % 2 else 0 for e, c in enumerate(_uniform(md, pc, chunk, seed))]


def _single(md, pc, chunk, seed):
    """One token on the last expert, the rest empty."""
    return [0] * (pc["epc"] - 1) + [1]


ROUTINGS = {"uniform": _uniform, "hot": _hot, "zipf": _zipf, "edges": _edges, "sparse": _sparse, "single": _single}


# ---------------------------------------------------------------------------------------------------------------------
# Test configs
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FlatCase:
    model: str  # flat_cases.MODELS key
    stage: str  # flat_cases.STAGES key: the mesh the per-chip load is taken from
    chunk: int  # tokens a chunk (the capacity per expert: an expert can take every token)
    routing: str  # ROUTINGS key
    perf_margin: float = 0.05  # (over the baseline in FLAT_US)
    seed: int = 1
    marks: tuple = field(default=())

    @property
    def id(self):
        return f"{self.model}-{self.stage}-{self.chunk}-{self.routing}"


CASES = [
    # GLM-5.3: the Galaxy block's stages and chunks
    *(FlatCase("glm53", "8x4", 5120, r) for r in ROUTINGS),
    FlatCase("glm53", "8x4", 10240, "uniform"),
    FlatCase("glm53", "8x4", 10240, "zipf"),
    FlatCase("glm53", "4x4", 5120, "uniform"),
    FlatCase("glm53", "4x4", 7680, "uniform"),
    # (16 experts a chip at M 320: the 4x4 stage at a 10240 chunk)
    FlatCase("glm53", "4x4", 10240, "uniform"),
    FlatCase("glm53", "4x4", 10240, "zipf"),
    # Kimi K3
    *(FlatCase("k3", "8x4", 5120, r) for r in ("uniform", "hot", "zipf", "edges")),
    FlatCase("k3", "8x4", 10240, "uniform"),
    FlatCase("k3", "4x4", 2560, "uniform"),
    # DeepSeek V4.1 Flash
    *(FlatCase("dsv41_flash", "8x4", 5120, r) for r in ("uniform", "hot", "zipf", "edges")),
    FlatCase("dsv41_flash", "8x4", 10240, "uniform"),
    # the other activations, one case each
    FlatCase("glm53_flash", "8x4", 5120, "uniform"),
    FlatCase("k27", "8x4", 5120, "uniform"),
    FlatCase("m3", "8x4", 5120, "uniform"),
]
# (the perf test runs the uniform and hot loads; the other routings are accuracy / determinism shapes)
PERF_ROUTINGS = ("uniform", "hot", "zipf")


def _params(cases_, *, routings=None):
    return [pytest.param(c, id=c.id, marks=list(c.marks)) for c in cases_ if routings is None or c.routing in routings]


# ---------------------------------------------------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------------------------------------------------


def _skip_unless_supported(device):
    if ttnn.get_arch_name() != "blackhole":
        pytest.skip("Blackhole only")
    if device.compute_with_storage_grid_size().y < 10:
        pytest.skip("laid out for a 10-row Blackhole grid")


def _rm(t, dt, device):
    return ttnn.from_torch(
        t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _inputs(case):
    """(x [rows, H] float32, counts [1, NG], regions [1, NG], gids, spans [(offset, count)] a local expert)."""
    md, pc = cases.MODELS[case.model], cases.per_chip(case.model, case.stage, case.chunk)
    E, NG, H = pc["epc"], md["E"], md["H"]
    counts = ROUTINGS[case.routing](md, pc, case.chunk, case.seed)
    assert len(counts) == E and all(0 <= c <= case.chunk for c in counts), counts
    gids = [(NG // E) * e + 1 for e in range(E)]
    offs, o = [], 0
    for c in counts:
        offs.append(o)
        o += -(-c // 32) * 32
    rows = o + 64
    g = torch.Generator().manual_seed(1000 + case.seed)
    x = torch.zeros(rows, H)
    c_ = torch.zeros(1, NG, dtype=torch.int32)
    r_ = torch.zeros(1, NG, dtype=torch.int32)
    for e, gid in enumerate(gids):
        x[offs[e] : offs[e] + counts[e]] = torch.randn(counts[e], H, generator=g)
        c_[0, gid], r_[0, gid] = counts[e], offs[e]
    return x, c_, r_, gids, list(zip(offs, counts))


# (MEASUREMENT: FLAT_BLOCK_CFG=1 - the flat expert as routed_experts_combine configures it: fp32 down DEST, no x ring
# fill; y still written to DRAM - FLAT_ISO=256 drops those writes)
BLOCK_CFG = os.environ.get("FLAT_BLOCK_CFG") == "1"


class _BlockCfg:
    def __init__(self, op):
        self.op = op

    def __call__(self, *a, **k):
        return self.op(*a, down_fp32=True, y_row_major=os.environ.get("FLAT_YRM") == "1", **k)

    def close(self):
        self.op.close()


# The host-side work of a test is most of its time (GLM-5.3 4x4 M 320: ~1.4 s the weight sets, ~4.6 s packing them in
# the plan's bank layout, the device call a few ms): the weight sets and their bfp4 images are made once a shape, the
# packed weights once a case - the module-scoped `case` fixture keeps a case's tests together, so only the current
# case's packed weights are held - and the perf test uploads uninitialized weights (bfp matmuls take the same time
# whatever the bytes are; it checks no output).
@functools.lru_cache(maxsize=2)
def _weight_sets(H, I):
    return cases.weight_sets(H, I)


@functools.lru_cache(maxsize=2)
def _quantized_sets(H, I):
    q = lambda w: ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()  # noqa: E731
    return [tuple(q(w) for w in ws) for ws in _weight_sets(H, I)]


_PACKED = {"key": None, "packed": None}  # (the current case's PackedFlatWeights)


def _packed_weights(case, device, layout, E):
    md = cases.MODELS[case.model]
    key = (case.id, BLOCK_CFG)
    if _PACKED["key"] != key:
        _PACKED["key"], _PACKED["packed"] = None, None  # (the previous case's go first)
        plan = weights_py.moe_block_utils.flat_routed_expert_plan(
            device, md["H"], md["I"], E, md["E"], case.chunk, weights_bf8=False, pin=1, layout=layout
        )
        wsets = _weight_sets(md["H"], md["I"])
        _PACKED["packed"] = weights_py.pack_flat_weights(
            [wsets[e % cases.N_W] for e in range(E)], plan.as_dict(), weights_py.W_DTYPES["bf4"]
        )
        _PACKED["key"] = key
    return _PACKED["packed"]


@pytest.fixture(scope="module")
def case(request):
    """(module-scoped: pytest then runs a case's accuracy, determinism and perf tests together - one packing a case)"""
    return request.param


def _setup(case, device, weights="packed"):
    """(op, device inputs, host inputs, weight sets); weights "uninitialized": no packing, garbage outputs (perf)."""
    md = cases.MODELS[case.model]
    x, c_, r_, gids, spans = _inputs(case)
    wsets = _weight_sets(md["H"], md["I"])
    layout = weights_py.flat_layout({"x_ring_fill": False} if BLOCK_CFG else None)
    op = weights_py.FlatRoutedExpert(
        device,
        "uninitialized" if weights == "uninitialized" else _packed_weights(case, device, layout, len(gids)),
        m=case.chunk,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act=md["act"],
        pin=1,
        layout=layout,
    )
    if BLOCK_CFG:
        op = _BlockCfg(op)
    args = (_rm(x, ttnn.bfloat16, device), _rm(c_, ttnn.uint32, device), _rm(r_, ttnn.uint32, device))
    logger.info(f"{case.id}: {len(gids)} experts, rows {[c for _, c in spans]} (total {sum(c for _, c in spans)})")
    return op, args, (x, spans), wsets


DEVICE_PARAMS = [{"l1_small_size": 0}]


# ---------------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", _params(CASES), indirect=True)
def test_flat_expert_accuracy(device, case):
    _skip_unless_supported(device)
    md = cases.MODELS[case.model]
    op, args, (x, spans), wsets = _setup(case, device)
    y = ttnn.to_torch(op(*args)).float()
    wq = _quantized_sets(md["H"], md["I"])
    worst = (1.0, None)
    for e, (o, c) in enumerate(spans):
        if not c:
            continue
        xe = x[o : o + c].to(torch.bfloat16).float()
        wg, wu, wd = wq[e % cases.N_W]
        ref = weights_py.act_ref(xe @ wg, xe @ wu, md["act"]) @ wd
        got = y[o : o + c]
        assert torch.isfinite(got).all(), f"{case.id}: expert {e} ({c} rows) has non-finite outputs"
        if c == 1:  # (one row: PCC over its H values)
            ref, got = ref.reshape(1, -1), got.reshape(1, -1)
        ok, pcc = comp_pcc(ref, got, PCC)
        worst = min(worst, (float(pcc), e)) if isinstance(pcc, float) else worst
        assert ok, f"{case.id}: expert {e} ({c} rows at {o}): pcc {pcc}"
    logger.info(f"ACCURACY {case.id}: worst expert pcc {worst[0]:.5f} (expert {worst[1]})")
    op.close()


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", _params(CASES), indirect=True)
def test_flat_expert_determinism(device, case):
    _skip_unless_supported(device)
    op, args, (x, spans), _ = _setup(case, device)
    det = DeterminismMarker(device)
    # (compare the routed experts' token rows only: the rows past an expert's token count in its last row tile are
    # padding - the x reader skips them, so they are computed from whatever the x ring held (earlier experts' or the
    # last program's rows); the rest of y is whatever its allocation held)
    rows = [(o, o + c) for o, c in spans if c]
    for _ in range(CALLS):
        y = op(*args)
        det.add({f"r{a}": ttnn.slice(y, [a, 0], [b, y.shape[-1]]) for a, b in rows})
        ttnn.deallocate(y)
    det.assert_identical(f"flat expert {case.id}")
    op.close()


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", _params(CASES, routings=PERF_ROUTINGS), indirect=True)
def test_flat_expert_perf(device, case):
    _skip_unless_supported(device)
    op, args, _, _ = _setup(case, device, weights="uninitialized")
    ttnn.deallocate(op(*args))  # (warm: program build)

    def run():
        for _ in range(PERF_RUNS):
            ttnn.deallocate(op(*args))

    times = op_device_times(device, run, FLAT_OPS)
    t, other = times["flat_routed_expert"], times["other"]
    if other:
        logger.info(f"PERF {case.id}: {len(other)} other programs (the lead's), {sum(other) / 1e3:.0f} us in all")
    # (the profiler window can also catch the warm call's record: keep the last PERF_RUNS)
    assert len(t) >= PERF_RUNS, f"{case.id}: {len(t)} flat_routed_expert programs profiled, expected {PERF_RUNS}"
    t = t[-PERF_RUNS:]
    us = median_us(t)
    logger.info(
        f"PERF {case.id}: flat_routed_expert median {us:.1f} us (min {min(t) / 1e3:.1f}, max {max(t) / 1e3:.1f})"
    )
    op.close()
    baseline = FLAT_US.get(case.id) if machine() == "BLACKHOLE_GALAXY" else None
    check_perf(f"flat expert {case.id}", us, baseline, case.perf_margin, where=f'FLAT_US["{case.id}"]')
