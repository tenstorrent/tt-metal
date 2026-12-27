# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The whole MoE block (MoE head -> sparse dispatch -> flat experts + combine -> MoE tail) for every model it runs:
accuracy, determinism and per-op device time. PERF_ONLY adds timing cases without another host reference.

* A model config (BlockModel, MODELS) is what a model brings: its block dims (through TtMoEBlockFfn), seeded random
  weights, the host reference on them, and - Kimi-K3 - its real layers and golden activations on Weka.
* A test config (BlockCase, CASES) is one run of a model: the mesh (8x4 torus, 4x4 SP ring / TP line, 4x4 torus), the
  chunk, random or Weka weights, and the expected numbers - the accuracy floor and each op's traced device time.

test_moe_block_accuracy: the block's output vs the model's host reference (random weights) or the golden trace's MoE
    output (Weka), PCC at least the case's floor.
test_moe_block_determinism: `calls` eager calls, then `calls` replays of a captured trace, every output bit-identical to
    the first - compared on the device, one scalar a chip read back (op_checks.DeterminismMarker). Runs with the
    combine's snap (q 2^-14: int32 sums of whole q's): without it the combine's fp32 sums depend on the rows' arrival
    order.
test_moe_block_perf: traced replays on the real-time program profiler, each op's device time (its slowest chip,
    the median over op_checks.PERF_RUNS (5) replays) no slower than its baseline + margin; baselines in BLOCK_US by
    case (a case without them runs and logs its numbers with a reminder to add them). Cases in BAND_MARGINS get a
    two-sided gate for each op.

4x4 cases run on half a Galaxy: TT_MESH_GRAPH_DESC_PATH (the sub-torus descriptor) and TT_VISIBLE_DEVICES set as for
test_k3_moe_block's 4x4 runs. Kimi-K3 Weka cases need $KIMI_K3_CKPT and the golden trace ($KIMI_K3_GOLDEN_TRACE or the
default) - they skip without them, and fail in CI."""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import pytest
import torch
from loguru import logger

import ttnn
from models.common.ci_failure import assert_perf_gate
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import check_worker_l1, flash_checkpoint
from models.demos.deepseek_v3_d_p.tests.measure.gate import band_failure
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_replays
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MESHES, MODELS
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.measure.accuracy import measure_accuracy
from tt_py_test_utils_common.moe_block_op_checks import (
    BLOCK_OPS,
    PERF_RUNS,
    DeterminismMarker,
    MeshBarrier,
    assert_no_perf_failures,
    machine,
    median_us,
    op_device_times,
    perf_failure,
    traced_block_device_times,
    traced_op_device_times,
)
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block


@dataclass(frozen=True)
class BlockCase:
    """One run of a model and its expected numbers."""

    model: str
    mesh: str = "8x4"
    chunk: int = 5120
    weights: str = "random"  # random | weka (Kimi-K3) | checkpoint (Flash)
    layer: int = 1  # model layer for real weights
    pcc: Optional[float] = None  # (None: the model's floor; weka: K3_GOLDEN_PCC)
    perf_margin: float = 0.05  # (over the baselines in BLOCK_US)
    calls: int = 10
    # a padded chunk (actual_start, actual_end): main's chunked-prefill metadata - the chunk's real tokens, in main's
    # rotated layout over the SP rows (chunk_layout.rotated_chunk_positions); None: every row real
    pad: Optional[tuple] = None
    packing: str = ""  # (the id's label of the production packing the chunk stands for)
    # a packed forward through the model adapter: each chunk's (slot, actual_start, actual_end), the forward's metadata
    # words read on device (common/prefill/prefill_chunk.py; each SP row holds every chunk's rows back to back)
    chunks: Optional[tuple] = None

    @property
    def id(self) -> str:
        w = "" if self.weights == "random" else f"-{self.weights}-L{self.layer}"
        p = f"-{self.packing}" if self.packing else ""
        pad = f"-real{self.pad[1] - self.pad[0]}@{self.pad[0]}" if self.pad else ""
        if self.chunks:
            pad += "-packed-" + "-".join(f"{e - s0}@{s0}" for _, s0, e in self.chunks)
        return f"{self.model}-{self.mesh}-{self.chunk}{w}{p}{pad}"


# MiniMax-M3 / M3.1 in production: the 16-stage pipeline (4 Galaxies) / 4-stage intra-Galaxy pipeline, every stage a
# [2, 4] tray (SP 2 x TP 4, Fabric2D, no wrap). The packings its runner runs (models/demos/minimax_m3:
# scripts/prefill_matrix, tt/runners/manifests):
# - one 5120-token chunk a forward (every binding and the perf matrix: PREFILL_CHUNK_SIZE 5120), full;
# - 5120 with the last chunk partial: the perf matrix's new-token sizes 640 / 1600 / 3072 (p25 / p50 / p75) and
#   6900's (p90) second chunk 1780, after a chunk-aligned cached prefix (61440, its p25);
# - a multi-turn resume mid-chunk (any 32-token boundary: PREFILL_PRODUCER_MULTI_TURN_PROB) - the chunk starts mid-slab,
#   its tokens rotated over the SP rows: full and partial;
# - four 1024-token chunks packed in one 4096-token forward (manifests/*_packed_*: PREFILL_FORWARD_TOKENS_BUDGET 4096),
#   all real (each SP row holds every chunk's 512 rows back to back - for the MoE one 4096-token chunk). A packed forward
#   with a partial chunk is not expressible: the block takes one padded range a call;
# - 2048-token chunks (the perf matrix's smallest CHUNK).
M3_PREFIX = 61440
M3_RESUME = M3_PREFIX + 1600  # (a resume after the p50 request: mid-slab, 32-aligned)
M3_PRODUCTION = [
    BlockCase("minimax_m3", "2x4", 5120, packing="c5120"),
    *(
        BlockCase("minimax_m3", "2x4", 5120, packing="c5120", pad=(M3_PREFIX, M3_PREFIX + n))
        for n in (640, 1600, 3072, 1780)
    ),
    BlockCase("minimax_m3", "2x4", 5120, packing="c5120-resume", pad=(M3_RESUME, M3_RESUME + 5120)),
    BlockCase("minimax_m3", "2x4", 5120, packing="c5120-resume", pad=(M3_RESUME, M3_RESUME + 1780)),
    BlockCase("minimax_m3", "2x4", 4096, packing="4xc1024"),
    BlockCase("minimax_m3", "2x4", 2048, packing="c2048"),
]

CASES = [
    BlockCase("glm53", "8x4", 5120),
    BlockCase("glm53", "8x4", 10240),
    BlockCase("glm53", "4x4-y", 5120),
    BlockCase("glm53", "4x4-y", 10240),  # (local baselines: the SP-ring 10240 point, K3 past the old head L1 limit)
    BlockCase("kimi_k3", "8x4", 10240),
    BlockCase("kimi_k3", "4x4-y", 5120),
    BlockCase("kimi_k3", "4x4-y", 7680),
    BlockCase("kimi_k3", "4x4-y", 10240),
    BlockCase("glm53", "4x4-xy", 7680),
    BlockCase("kimi_k3", "8x4", 5120),
    BlockCase("kimi_k3", "4x4-y", 2560),
    BlockCase("kimi_k3", "8x4", 5120, weights="weka", layer=1),
    BlockCase("dsv41_flash", "8x4", 5120),
    *M3_PRODUCTION,
    # padding / packed forwards through the model adapter (TtMoEBlockFfn: main's metadata, or the forward's words)
    BlockCase("glm53", "8x4", 5120, pad=(1000, 4100)),
    BlockCase("kimi_k3", "8x4", 5120, pad=(5120, 5120 + 2000)),
    BlockCase("glm53", "8x4", 5120, chunks=((0, 0, 2560), (1, 300, 2000))),
    # the 4x4 tray-half stage (#61481): SP on the axis-0 line, TP on the axis-1 ring
    # (Kimi-K3 runs its 4x4 stage on the carve below)
    BlockCase("glm53", "4x4", 2560),
    BlockCase("glm53", "4x4", 5120),
    BlockCase("glm53", "4x4", 5120, pad=(1000, 3100)),
    BlockCase("glm53", "4x4", 5120, chunks=((0, 0, 2560), (1, 700, 1900))),
    # batching as the 4x4 stage runs it (#63276 / #63937: 2,560-token chunks, PREFILL_FORWARD_TOKENS_BUDGET 5120 /
    # 10240): two full chunks a forward, and four with partial ones (p25 / p50 new-token sizes, a resume mid-slab)
    BlockCase("glm53", "4x4", 5120, chunks=((0, 0, 2560), (1, 2560, 5120))),
    BlockCase("glm53", "4x4", 10240, chunks=((0, 0, 2560), (1, 2560, 4160), (2, 0, 640), (3, 6400, 7680))),
    BlockCase("glm53", "4x4", 10240),
    BlockCase("glm53", "4x4", 2560, pad=(2560, 2560 + 1600)),
    # GLM-5.3's 4x4 stage on the [RING, RING] carve (run_subtorus_4x4_tests.sh): forwards of one, two and four full
    # 2,560-token chunks, the packed ones with their metadata words (test_moe_block_host_perf's carve cases)
    BlockCase("glm53", "xy4", 2560),
    BlockCase("glm53", "xy4", 5120, chunks=((0, 0, 2560), (1, 2560, 5120))),
    BlockCase("glm53", "xy4", 10240, chunks=((0, 0, 2560), (1, 2560, 5120), (2, 5120, 7680), (3, 7680, 10240))),
    # Kimi-K3 and K3.1 on the Ring × Ring carve. Each model sets its own L1_SMALL_SIZE.
    BlockCase("kimi_k3", "xy4", 2560),
    BlockCase("kimi_k3", "xy4", 5120),
    BlockCase("kimi_k3", "xy4", 2560, pad=(3 * 2560, 3 * 2560 + 1500)),
    BlockCase("kimi_k3", "xy4", 5120, chunks=((0, 0, 1800), (1, 2560, 5120))),
    BlockCase("kimi_k3", "xy4", 5120, chunks=((0, 0, 2560), (1, 2560, 5120))),
    BlockCase("kimi_k3", "xy4", 10240, chunks=((0, 0, 2560), (1, 2560, 5120), (2, 5120, 7680), (3, 7680, 10240))),
    BlockCase("kimi_k3", "xy4", 10240, chunks=((0, 0, 2560), (1, 2560, 4160), (2, 0, 640), (3, 6400, 7680))),
    BlockCase("kimi_k3", "xy4", 10240),
    BlockCase("kimi_k3_1", "xy4", 2560),
    # Mistral Large 4 on its 4x4 tray-half stage (SP on the axis-0 line, TP on the axis-1 ring; 8 routed experts a
    # chip): the softmax router and I 6144 at H 6144 - one 2,560-token chunk a forward (its manifest's chunk; it has no
    # packed forward), full and a partial chunk resumed mid-slab
    BlockCase("mistral_large_4_stage", "4x4", 2560),
    BlockCase("mistral_large_4_stage", "4x4", 2560, pad=(2560, 2560 + 1600)),
    # Flash uses two different activations for its router and its shared expert.
    BlockCase("mistral_5_flash", "4x4", 2560),
    BlockCase("mistral_5_flash", "4x4", 2560, pad=(1600, 1600 + 1025)),
    BlockCase(
        "mistral_5_flash",
        "4x4",
        10240,
        chunks=((0, 0, 2560), (0, 2560, 4160), (1, 640, 1280), (15, 2528, 2560)),
    ),
    # Whole-Galaxy block benchmarks (independent of the stage layout).
    # 320 rows per SP rank use ten matrix tile rows and twelve TP routing slots.
    BlockCase("mistral_large_4", "8x4", 2560),
    BlockCase("mistral_large_4", "8x4", 5120),
    BlockCase("minimax_m4", "8x4", 5120),
    BlockCase("mistral_large_4", "8x4", 5120, pad=(9024, 9024 + 3000)),
]


# Measure the long packed K3.1 schedules without duplicating the full CPU reference
# suite. The switch test below checks a long call against a freshly packed adapter.
PERF_ONLY = [
    BlockCase("kimi_k3_1", "xy4", 5120, chunks=((0, 0, 2560), (1, 2560, 5120))),
    BlockCase("kimi_k3_1", "xy4", 10240, chunks=((0, 0, 2560), (1, 2560, 5120), (2, 5120, 7680), (3, 7680, 10240))),
]


def _params(cases):
    out = []
    for c in cases:
        shape, make_params, topology = MESHES[c.mesh]
        out.append(
            pytest.param(
                c,
                shape,
                make_params(**MODELS[c.model].mesh_params()),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
                id=c.id,
            )
        )
    return out


pytestmark = pytest.mark.usefixtures("moe_block_mesh_reset")


def _parametrize(cases):
    return pytest.mark.parametrize(
        "case, mesh_device, device_params", _params(cases), indirect=["mesh_device", "device_params"]
    )


PARAMS = _parametrize(CASES)


# ---------------------------------------------------------------------------------------------------------- the runs
COMBINE_SNAP = 2.0**-14  # (the determinism test's combine snap q)
K3_GOLDEN_PCC = float(os.environ.get("K3_GOLDEN_PCC", "0.97"))
K3_GOLDEN_START = int(os.environ.get("K3_GOLDEN_START", str(4 * 5120)))  # (the chunk's first token in the trace)


def _require(ok: bool, what: str):
    if ok:
        return
    if os.environ.get("GITHUB_ACTIONS"):
        pytest.fail(f"CI runs this case: {what}")
    pytest.skip(what)


@dataclass
class _Run:
    ffn: object
    x_tt: object
    want: Optional[torch.Tensor]  # [S, H] fp32: the reference or the golden output
    pcc: float
    pad: Optional[tuple] = None  # (a padded chunk: (actual_start, actual_end))
    pad_words: Optional[tuple] = None  # (... and the block's actual_start / actual_end device words: traceable)
    meta: Optional[object] = None  # (a packed forward: its metadata words, one uint32 device tensor)
    F: int = 1
    shared_tt: Optional[object] = None

    def __call__(self, eager: bool = False):
        """One call through the model adapter (TtMoEBlockFfn) on the case's input, its padding as the model passes it:
        main's one-chunk contract - eager, actual_isl / actual_start (host-written words); else the metadata tuple of
        device scalars (traceable) - or a packed forward's metadata words."""
        if self.meta is not None:
            return self.ffn(self.x_tt, shared_input=self.shared_tt, forward_metadata=self.meta, forward_chunks=self.F)
        if self.pad is None:
            return self.ffn(self.x_tt, shared_input=self.shared_tt)
        start, end = self.pad
        if eager:
            return self.ffn(self.x_tt, shared_input=self.shared_tt, actual_isl=end - start, actual_start=start)
        return self.ffn(
            self.x_tt, shared_input=self.shared_tt, actual_isl=end - start, metadata=(None, *self.pad_words)
        )


def _real_rows(case: BlockCase, R: int) -> torch.Tensor:
    """[S] bool: the case's real rows in the host x's order (SP row r's rows r S/R ..: a prefix of each, as main's
    rotated layout puts them; a packed forward: each chunk's block of B = S / (R F) rows of each SP row)."""
    from models.demos.common.prefill.chunk_layout import rotated_chunk_real_counts

    local = case.chunk // R
    real = torch.ones(case.chunk, dtype=torch.bool)
    if case.pad is not None:
        start, end = case.pad
        for r, n in enumerate(rotated_chunk_real_counts(start, end - start, R, local)):
            real[r * local + n : (r + 1) * local] = False
    if case.chunks:
        F = len(case.chunks)
        B = local // F
        real[:] = False
        for k, (_, start, end) in enumerate(case.chunks):
            for r, n in enumerate(rotated_chunk_real_counts(start, end - start, R, B)):
                real[r * local + k * B : r * local + k * B + n] = True
    return real


def _sp(case: BlockCase, mesh_device) -> int:
    return tuple(mesh_device.shape)[0]


def _mesh_dims(case: BlockCase) -> tuple:
    """ShardTensor2dMesh / ConcatMesh2dToTensor dims: tokens (dim 2) over the SP axis, hidden (dim 3) over TP"""
    return (2, 3)


# the combine's landing for a landing study run (rings / shared / flat_cores / shared_flat_cores); unset: the planner's.
# A run with it set measures, never gates or records the perf baselines.
TEST_LANDING = os.environ.get("MOE_TEST_LANDING") or None


def _setup(
    case: BlockCase,
    mesh_device,
    combine_snap: Optional[float] = None,
    landing: Optional[str] = TEST_LANDING,
    sd: Optional[dict] = None,
) -> _Run:
    """The block for the case (weights loaded on its first call) and its input on the device. combine_snap: the
    combine's snap q (None: production's, 2^-14); landing: the combine's landing (None: the planner's); sd: the model's
    random state dict, when the caller already made it (random-weight cases)."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import MoEBlockFfnOptions, TtMoEBlockFfn

    m = MODELS[case.model]
    opts = MoEBlockFfnOptions(
        combine_snap=combine_snap, combine_landing=landing, align_head_to_chunks=case.model == "mistral_5_flash"
    )
    R, C = tuple(mesh_device.shape)
    H = m.cfg.EMB_SIZE
    if case.weights == "weka":
        assert m.weka, f"{m.name}: no Weka weights / goldens in these tests"
        from models.demos.deepseek_v3_d_p.tests.kimi_k3.golden import TRACE_100K, resolve_checkpoint, resolve_trace

        trace = resolve_trace(TRACE_100K)
        L = case.layer
        _require(trace is not None, f"no K3 golden trace at {TRACE_100K} ($KIMI_K3_GOLDEN_TRACE)")
        _require(
            trace.has("moe_io", f"moe_input_layer_{L}") and trace.has("moe_io", f"moe_output_layer_{L}"),
            f"{trace.path.name} has no moe_io for layer {L}",
        )
        _require(resolve_checkpoint() is not None, "no K3 checkpoint ($KIMI_K3_CKPT)")
        s0, s1 = K3_GOLDEN_START, K3_GOLDEN_START + case.chunk
        x = trace.rows("moe_io", f"moe_input_layer_{L}", s0, s1).to(torch.bfloat16)
        want = trace.rows("moe_io", f"moe_output_layer_{L}", s0, s1).float()
        ffn = TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=L, options=opts)
        pcc = case.pcc if case.pcc is not None else K3_GOLDEN_PCC
    else:
        sd = sd if sd is not None else m.state_dict(R * C)
        x = (torch.randn(case.chunk, H, generator=torch.Generator().manual_seed(7)) * m.x_scale).to(torch.bfloat16)
        want = None  # (computed only by the accuracy test: the host reference costs minutes)
        ffn = TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=m.layer, state_dict=sd, options=opts)
        ffn._test_sd = sd
        pcc = case.pcc if case.pcc is not None else m.pcc

    def upload(rows):
        return ttnn.from_torch(
            rows.reshape(1, 1, case.chunk, H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=_mesh_dims(case)),
        )

    ffn._test_x = x
    run = _Run(ffn, upload(x), want, pcc)
    if m.shared_input is not None:
        run.shared_tt = upload(m.shared_input(x))
    if case.pad is not None:
        assert case.weights == "random", "padded cases: random weights only"
        block = ffn._block(case.chunk)
        run.pad = case.pad
        run.pad_words = block.chunk_scalars(*case.pad)  # (written now, before any trace: replays read them)
    if case.chunks:
        assert case.weights == "random" and case.pad is None, "packed cases: random weights, no one-chunk span"
        run.F = len(case.chunks)
        block = ffn._block(case.chunk, run.F)
        run.meta = block._meta_tensor(forward_words(list(case.chunks), run.F))  # (before any trace)
    return run


def _to_host(y_tt, mesh_device, chunk, H, case: Optional[BlockCase] = None):
    R, C = tuple(mesh_device.shape)
    dims = _mesh_dims(case) if case is not None else (2, 3)
    comp = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(R, C), dims=dims)
    return ttnn.to_torch(y_tt, mesh_composer=comp).float().reshape(chunk, H)


# ---------------------------------------------------------------------------------------------------------- the tests
ACCURACY_CASES = CASES.copy()
if os.getenv("M5_CHECKPOINT"):
    ACCURACY_CASES.append(BlockCase("mistral_5_flash", "4x4", 2560, weights="checkpoint", layer=5, pad=(0, 8)))


@_parametrize(ACCURACY_CASES)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_moe_block_accuracy(case, mesh_device, device_params, request):
    m = MODELS[case.model]
    if case.weights == "checkpoint":
        from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import checkpoint_case

        ffn, x, shared, want, check = checkpoint_case(mesh_device, case, request)
        run = _Run(ffn, x, want, m.pcc, pad=case.pad, shared_tt=shared)
    else:
        run = _setup(case, mesh_device)
    H = m.cfg.EMB_SIZE
    y = _to_host(run(eager=True), mesh_device, case.chunk, H, case)
    # (a padded chunk: its real rows against the reference; the padding rows carry the shared expert's output only and
    # are discarded by the model - finite is all they need be)
    real = _real_rows(case, _sp(case, mesh_device))
    assert torch.isfinite(y).all(), f"{case.id}: non-finite outputs"
    x = run.ffn._test_x if run.want is None else None
    want = run.want[real] if run.want is not None else m.reference(x[real], run.ffn._test_sd)
    result = measure_accuracy(
        want.reshape(-1, H).float(),
        y[real].float(),
        name=f"{case.id}: the block vs the reference:",
        pcc_threshold=run.pcc,
        nrmse_threshold=m.nrmse,
    )
    logger.info(
        f"ACCURACY {case.id}: PCC {result.pcc:.6f}, NRMSE {result.nrmse:.5f} over "
        f"{int(real.sum())} real rows (PCC floor {run.pcc}, NRMSE bar {m.nrmse})"
    )
    assert result.ok, "\n".join(result.failures)
    if case.weights == "checkpoint":
        check(y[real], lambda out: _to_host(out, mesh_device, -1, H, case))


# ------------------------------------------------------------------------------------------------------ skewed routing
SKEW_ROUTINGS = ("skewed", "two_hot_idle")
SKEW_ALL_ROUTINGS = ("uniform", *SKEW_ROUTINGS)
SKEW_REF_SAMPLES = 64  # strided real rows checked against the host reference per routing
SKEW_DET_REPLAYS = 3  # extra traced replays checked bit-identical against the eager output per routing
SKEW_PERF_MARGIN = 0.03
# Longest chip-local head-to-tail traced device time (us; median of PERF_RUNS replays) by case id, from Blaze
# prefill CI run 51096962305 (bh_sc1, 1350 MHz AICLK): (uniform, skewed, two_hot_idle).
SKEW_E2E_US = {
    "dsv41_flash-8x4-5120": (931.2, 1065.6, 975.7),
    "glm53-8x4-5120": (889.8, 1161.0, 905.1),
    "glm53-8x4-5120-packed-2560@0-1700@300": (882.9, 1211.7, 892.4),
    "glm53-8x4-5120-real3100@1000": (872.4, 1017.9, 861.5),
    "glm53-xy4-10240-packed-2560@0-2560@2560-2560@5120-2560@7680": (2410.6, 2847.8, 2501.3),
    "glm53-xy4-5120-packed-2560@0-2560@2560": (1488.2, 1631.5, 1513.0),
    "kimi_k3-8x4-5120": (1859.2, 1960.3, 1930.3),
    "kimi_k3-8x4-5120-real2000@5120": (1810.4, 1782.7, 1874.3),
    "kimi_k3-xy4-5120-packed-2560@0-2560@2560": (3277.7, 3358.0, 3376.2),
    "kimi_k3_1-xy4-2560": (2823.0, 2860.8, 2879.3),
    "minimax_m4-8x4-5120": (2236.5, 2621.0, 2429.5),
    "mistral_large_4-8x4-5120": (1167.7, 1824.8, 1273.4),
}


def _skew_target_z(preset: str, num_experts: int, chips: int, seed: int = 7) -> torch.Tensor:
    """Target mean router-logit shift (in units of noise-logit std) over experts in block order."""
    if preset == "skewed":
        # Realistic power-law skew across a random permutation of experts (~10-20x max expert, ~1.5-3x hottest chip).
        g = torch.Generator().manual_seed(seed + 100)
        rank = torch.empty(num_experts, dtype=torch.float32)
        rank[torch.randperm(num_experts, generator=g)] = torch.arange(1, num_experts + 1, dtype=torch.float32)
        return 1.6 * rank**-0.55
    if preset == "two_hot_idle":
        # Two long expert runs on every active chip and one completely idle chip (0 tokens).
        t2 = torch.zeros(chips, num_experts // chips, dtype=torch.float32)
        t2[:-1, 0] = 2.0
        t2[:-1, 1] = 1.8
        t2[-1, :] = -6.0
        return t2.reshape(-1)
    raise ValueError(f"unknown skew routing preset: {preset!r}")


def _skewed_x(
    preset: str,
    base_x_f32: torch.Tensor,
    gate_weights: dict,
    score_func: str,
    chips: int,
    seed: int = 7,
) -> torch.Tensor:
    """Shift base_x along the minimum-norm pseudoinverse of router_weight so W @ u == target.

    Works uniformly across sigmoid, sqrtsoftplus and bias-free softmax routers without changing weights or biases, so
    every skewed routing reuses the exact same compiled programs, weights and captured trace.
    """
    W = gate_weights["weight"].float()  # [E, H]
    E = W.shape[0]
    sigma = (base_x_f32[: min(256, base_x_f32.shape[0])] @ W.T).std().item()
    target = sigma * _skew_target_z(preset, E, chips, seed=seed)
    bias = gate_weights.get("e_score_correction_bias")
    if bias is not None and score_func == "sigmoid":
        # Cancel small random bias jitter in sigmoid space so every active chip's hot experts stay balanced.
        desired = torch.sigmoid(target)
        target = torch.logit((desired - bias.float()).clamp(1e-4, 1.0 - 1e-4))
    elif bias is not None and score_func == "sigmoid_logit_bias":
        target = target - bias.float()
    # E << H (128..1024 << 4096..7168): solve the small E x E Gram system for the minimum-norm preimage u = W^T (W W^T)^-1 t.
    u = W.T @ torch.linalg.solve(W @ W.T, target)
    return (base_x_f32 + u.unsqueeze(0)).to(torch.bfloat16)


def _copy_x(x: torch.Tensor, run: _Run, mesh_device, case: BlockCase, H: int):
    _copy_rows(x, run.x_tt, mesh_device, case, H)
    if run.shared_tt is not None:
        _copy_rows(MODELS[case.model].shared_input(x), run.shared_tt, mesh_device, case, H)


def _copy_rows(x: torch.Tensor, x_tt, mesh_device, case: BlockCase, H: int):
    R, C = tuple(mesh_device.shape)
    x_host = ttnn.from_torch(
        x.reshape(1, 1, case.chunk, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=_mesh_dims(case)),
    )
    ttnn.copy_host_to_device_tensor(x_host, x_tt)


def _routing_counts(head, num_experts: int, chips: int) -> torch.Tensor:
    """Per-(chip, local_expert) planned real-token counts from moe_head.counts."""
    epc = num_experts // chips
    return torch.stack(
        [
            ttnn.to_torch(d).reshape(-1)[i * epc : (i + 1) * epc].to(torch.int64)
            for i, d in enumerate(ttnn.get_device_tensors(head.counts))
        ]
    )


def _check_skew_counts(preset: str, counts: torch.Tensor, label: str):
    per_e = counts.flatten().float()
    per_c = counts.sum(dim=1).float()
    mean_e = per_e.mean().item()
    mean_c = per_c.mean().item()
    max_e = int(per_e.max().item())
    zero_e = int((counts == 0).sum().item())
    max_c, min_c = int(per_c.max().item()), int(per_c.min().item())
    zero_c = int((per_c == 0).sum().item())
    logger.info(
        f"SKEW {label}: max_e {max_e} / mean {mean_e:.1f} ({max_e / max(mean_e, 1e-6):.1f}x), "
        f"zero_e {zero_e}/{counts.numel()} | chip max {max_c} / min {min_c} "
        f"({max_c / max(mean_c, 1e-6):.1f}x), idle_chips {zero_c}/{counts.shape[0]}"
    )
    if preset == "skewed":
        assert max_e > 4.0 * mean_e, f"{label}: skewed routing did not skew max expert ({max_e} vs mean {mean_e:.1f})"
    elif preset == "two_hot_idle":
        assert not counts[-1].any(), f"{label}: expected final chip idle, got {int(counts[-1].sum())} rows"
        if counts.shape[1] > 2:
            assert (
                counts[:-1, :2] > counts[:-1, 2:].amax(dim=1, keepdim=True)
            ).all(), f"{label}: two hot experts did not dominate every active chip"


SKEW_CASES = [c for c in CASES if c.weights == "random"]


@_parametrize(SKEW_CASES)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(600)
def test_moe_block_skew(case, mesh_device, device_params):
    """Skewed routing suite via router-matrix pseudoinverse on one block and one captured trace:

    Phase 1 (eager, no active trace): generates skewed inputs via W_router pseudoinverse, verifies
    zero kernel recompilation (program cache entries unchanged), checks achieved routing skew on
    device, and verifies sampled accuracy against the host reference.
    Phase 2 (single captured trace): replays all routings in-place via copy_host_to_device_tensor,
    checks bit-exact determinism (traced == eager across replays) and reroute recovery
    (uniform -> skewed presets -> uniform), and logs longest chip-local head-to-tail span
    max_chip(tail_end - head_start), per-op critical-path times, observed AICLK, and wall-clock time.
    """
    t_total = time.perf_counter()
    m = MODELS[case.model]
    R, C = tuple(mesh_device.shape)
    chips = R * C
    H = m.cfg.EMB_SIZE
    E = m.cfg.NUM_ROUTED_EXPERTS

    t0 = time.perf_counter()
    run = _setup(case, mesh_device, combine_snap=COMBINE_SNAP)
    sd = run.ffn._test_sd
    x_by_routing = {"uniform": run.ffn._test_x}
    base_x_f32 = torch.randn(case.chunk, H, generator=torch.Generator().manual_seed(7)) * m.x_scale
    gate_w = sd["gate_weights"]
    score_func = getattr(m.cfg, "SCORE_FUNC", "sigmoid")

    # Warm program cache on uniform before checking cache stability across routings.
    ttnn.deallocate(run())
    base_cache_entries = mesh_device.num_program_cache_entries()
    t_setup = time.perf_counter() - t0

    real = _real_rows(case, _sp(case, mesh_device))
    real_idx = real.nonzero(as_tuple=True)[0]
    sample_idx = real_idx[torch.linspace(0, len(real_idx) - 1, min(SKEW_REF_SAMPLES, len(real_idx))).long()]
    head_block = run.ffn._block(case.chunk, run.F)

    # Phase 1: eager forward, zero-recompile check, routing verification, and sampled accuracy.
    det = {preset: DeterminismMarker(mesh_device) for preset in SKEW_ALL_ROUTINGS}  # (each: eager output first)
    wall_eager = {}

    t_u0 = time.perf_counter()
    y_u = run()
    det["uniform"].add({"y": y_u})
    ttnn.deallocate(y_u)
    assert mesh_device.num_program_cache_entries() == base_cache_entries
    wall_eager["uniform"] = (0.0, time.perf_counter() - t_u0, 0.0)

    for preset in SKEW_ROUTINGS:
        t_g0 = time.perf_counter()
        x_skew = _skewed_x(preset, base_x_f32, gate_w, score_func, chips)
        x_by_routing[preset] = x_skew
        t_gen = time.perf_counter() - t_g0

        t_e0 = time.perf_counter()
        _copy_x(x_skew, run, mesh_device, case, H)
        y_tt = run()
        y_host = _to_host(y_tt, mesh_device, case.chunk, H, case)
        det[preset].add({"y": y_tt})
        ttnn.deallocate(y_tt)
        assert torch.isfinite(y_host).all(), f"{case.id} {preset}: non-finite outputs"

        cache_entries = mesh_device.num_program_cache_entries()
        assert (
            cache_entries == base_cache_entries
        ), f"{case.id} {preset}: program cache grew from {base_cache_entries} to {cache_entries} (recompiled!)"
        counts = _routing_counts(head_block.last_head, E, chips)
        _check_skew_counts(preset, counts, f"{case.id} {preset}")
        t_eag = time.perf_counter() - t_e0

        t_r0 = time.perf_counter()
        want = m.reference(x_skew[sample_idx].contiguous(), sd)
        acc = measure_accuracy(
            want.reshape(-1, H).float(),
            y_host[sample_idx].float(),
            name=f"{case.id} {preset} ({len(sample_idx)} real rows):",
            pcc_threshold=run.pcc,
            nrmse_threshold=m.nrmse,
        )
        t_ref = time.perf_counter() - t_r0
        logger.info(
            f"SKEW_ACC {case.id} {preset}: PCC {acc.pcc:.6f}, NRMSE {acc.nrmse:.5f} "
            f"over {len(sample_idx)} rows [ref {t_ref:.2f}s]"
        )
        assert acc.ok, "\n".join(acc.failures)
        wall_eager[preset] = (t_gen, t_eag, t_ref)

    # Phase 2: capture one trace (with MeshBarrier for clean device timings) and replay all routings in place.
    t_tc0 = time.perf_counter()
    _copy_x(x_by_routing["uniform"], run, mesh_device, case, H)
    barrier = MeshBarrier(mesh_device) if os.environ.get("MOE_PERF_BARRIER", "1") == "1" else None
    tid = None
    y_tr = None
    try:
        if barrier is not None:
            barrier()
        ttnn.synchronize_device(mesh_device)
        pre_capture_cache = mesh_device.num_program_cache_entries()
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        if barrier is not None:
            barrier()
        y_tr = run()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        trace_cache_entries = mesh_device.num_program_cache_entries()
        assert (
            trace_cache_entries == pre_capture_cache
        ), f"{case.id}: trace capture grew program cache from {pre_capture_cache} to {trace_cache_entries}"
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        t_trace_cap = time.perf_counter() - t_tc0

        measured_e2e = {}
        for preset in SKEW_ALL_ROUTINGS:
            t_pf0 = time.perf_counter()
            if preset != "uniform":
                _copy_x(x_by_routing[preset], run, mesh_device, case, H)
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)  # warm replay on new x
            e2e_ns, t_ops, min_freq = traced_block_device_times(mesh_device, tid, PERF_RUNS)
            for rep in range(SKEW_DET_REPLAYS):
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                det[preset].add({"y": y_tr})
                assert not det[preset].differ, f"{case.id} {preset}: traced replay {rep} differs from eager output"
            t_perf = time.perf_counter() - t_pf0
            e2e_us = median_us(e2e_ns)
            measured_e2e[preset] = e2e_us
            ops_us = {op: median_us(t_ops[op]) for op in BLOCK_OPS}
            t_gen, t_eag, t_ref = wall_eager[preset]
            logger.info(
                f"SKEW_PERF {case.id} {preset:12s}: e2e {e2e_us:6.1f} us "
                + f"(min {min(e2e_ns) / 1e3:.1f}, max {max(e2e_ns) / 1e3:.1f}, aiclk {min_freq * 1e3:.0f} MHz) | "
                + " | ".join(f"{op} {ops_us[op]:6.1f}" for op in BLOCK_OPS)
                + f" us [wall: gen {t_gen:.2f}s, eager {t_eag:.2f}s, ref {t_ref:.2f}s, traced {t_perf:.2f}s]"
            )

        # Reroute recovery: uniform again on the same captured trace must be bit-identical to initial uniform.
        t_rr0 = time.perf_counter()
        _copy_x(x_by_routing["uniform"], run, mesh_device, case, H)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        det["uniform"].add({"y": y_tr})
        assert not det[
            "uniform"
        ].differ, f"{case.id}: uniform replay after skewed routings differs from initial uniform output"
        t_reroute = time.perf_counter() - t_rr0
    finally:
        if tid is not None:
            ttnn.release_trace(mesh_device, tid)
        if y_tr is not None:
            ttnn.deallocate(y_tr)
        if barrier is not None:
            barrier.close()

    t_all = time.perf_counter() - t_total
    logger.info(
        f"SKEW_TIME {case.id}: total {t_all:.2f}s (setup {t_setup:.2f}s, trace_cap {t_trace_cap:.2f}s, "
        f"reroute {t_reroute:.2f}s, eager_cache {base_cache_entries}, trace_cache {trace_cache_entries})"
    )
    if TEST_LANDING is not None:
        logger.info(f"SKEW_PERF {case.id} landing {TEST_LANDING}: measured only")
        return
    baselines = dict(zip(SKEW_ALL_ROUTINGS, SKEW_E2E_US[case.id])) if case.id in SKEW_E2E_US else {}
    assert_no_perf_failures(
        perf_failure(
            f"{case.id} {preset} e2e",
            measured_e2e[preset],
            baselines.get(preset),
            SKEW_PERF_MARGIN,
            where=f'SKEW_E2E_US["{case.id}"] ({", ".join(SKEW_ALL_ROUTINGS)})',
        )
        for preset in SKEW_ALL_ROUTINGS
    )


@PARAMS
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_moe_block_determinism(case, mesh_device, device_params):
    # (with the combine's snap: every routed term an int32 count of q, so its integer sums do not depend on the order
    # the rows land in - without it they do, and runs differ in the last bits)
    run = _setup(case, mesh_device, combine_snap=COMBINE_SNAP)
    ttnn.deallocate(run())  # (weights, programs)
    det = DeterminismMarker(mesh_device)
    for _ in range(case.calls):
        y = run()
        det.add({"y": y})
        ttnn.deallocate(y)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    y_tr = run()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    for _ in range(case.calls):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        det.add({"y": y_tr})
    ttnn.release_trace(mesh_device, tid)
    det.assert_identical(f"{case.id}: {case.calls} eager calls + {case.calls} traced replays")


# Each op's traced device time (us; the slowest chip, median of PERF_RUNS replays) by case id, on a Blackhole Galaxy:
# (moe_head, sparse_dispatch_2d, routed_experts_combine, moe_tail) - op_checks.BLOCK_OPS's order.
BLOCK_US = {
    # (carve moe_head of the rows below: scaled by the local b07u02 A/B of port groups by packet headers, mean of 2)
    # (carve moe_head of the rows below: scaled by the local b07u02 A/B of deferred relay finishes, mean of 2)
    # (carve moe_head of the rows below: scaled by the local b07u02 A/B of half-sync DEST, mean of 2)
    "dsv41_flash-8x4-5120": (221.5, 178.7, 687.2, 43.8),
    "glm53-4x4-10240": (1068.8, 613.9, 1910.4, 193.2),
    "glm53-4x4-2560": (317.3, 182.6, 998.2, 73.1),
    "glm53-4x4-5120": (533.4, 323.1, 1158.5, 117.1),
    "glm53-4x4-xy-7680": (625.5, 343.1, 1294.5, 98.6),
    "glm53-4x4-y-10240": (1232.1, 607.3, 2015.9, 190.0),
    "glm53-4x4-y-5120": (534.4, 320.2, 1178.1, 100.8),
    "glm53-8x4-10240": (343.0, 385.8, 1273.6, 78.2),  # (moe_head: a local run)
    # Streaming tail medians on Blackhole Galaxy (Blaze 51801096869 for Kimi, local for GLM).
    # GLM-5.3 and Kimi K3 8x4 5k dispatch medians are from Blaze prefill CI run 49167290917.
    # Other GLM-5.3 8x4 5k timings are the mean of two runs on a 14 kW Galaxy.
    "glm53-8x4-5120": (189.8, 165.7, 689.3, 49.0),
    # GLM packed 4x4 head medians from five traced replays on a 14 kW Galaxy.
    "glm53-xy4-10240-packed-2560@0-2560@2560-2560@5120-2560@7680": (598.0, 446.4, 1382.6, 97.0),
    "glm53-xy4-2560": (160.4, 135.3, 871.6, 35.0),
    "glm53-xy4-5120-packed-2560@0-2560@2560": (301.0, 241.7, 970.1, 71.0),
    "kimi_k3-4x4-y-10240": (1180.0, 520.2, 3100.7, 248.5),
    "kimi_k3-4x4-y-2560": (578.7, 155.3, 2727.1, 152.3),
    "kimi_k3-4x4-y-5120": (1177.8, 287.5, 2772.4, 251.5),
    "kimi_k3-4x4-y-7680": (585.4, 363.5, 2867.4, 143.9),
    "kimi_k3-8x4-10240": (870.3, 324.8, 1686.2, 248.0),
    "kimi_k3-8x4-5120": (414.4, 127.5, 1274.9, 75.0),
    "kimi_k3-8x4-5120-weka-L1": (427.1, 203.2, 1542.2, 163.3),
    # K3 packed 4x4 head medians from five traced replays on a 14 kW Galaxy.
    "kimi_k3-xy4-10240": (1350.7, 357.6, 3163.6, 394.3),
    # (K3 packed 10k combine: the mean of three CI hosts, 2783 - 3059 us)
    "kimi_k3-xy4-10240-packed-2560@0-2560@2560-2560@5120-2560@7680": (994.0, 278.0, 2957.4, 185.0),
    "kimi_k3-xy4-2560": (374.9, 118.0, 2755.0, 127.0),
    "kimi_k3-xy4-5120": (650.3, 199.4, 2810.7, 216.4),
    "kimi_k3-xy4-5120-packed-2560@0-2560@2560": (486.0, 145.7, 2432.6, 115.0),
    # Mistral Large 4 dispatch: 35 BFP8 replays on Blackhole 4x4 line x ring, 6,208-byte payload.
    # Mistral Large 4 head and tail: medians of 35 traced replays on Blackhole 4x4 line x ring, 2026-12-19.
    # (Other ops: midpoints of 14 runs on one 130 W Galaxy (14 kW class), 7 per 4x4 tray half,
    # 2026-12-11 (see BAND_MARGINS). Host-bound: routed_experts_combine read 1287.4 us on another Galaxy (2026-12-07)
    # and GLM-5.3's combine +8.4% between the same two hosts, with no MoE block change)
    "mistral_large_4_stage-4x4-2560": (248.7, 94.9, 1400.4, 41.2),
    # Flash median of 14 five-replay runs, seven per line × ring half, 2026-12-26.
    "mistral_5_flash-4x4-2560": (234.1, 64.0, 1055.2, 48.0),
    "kimi_k3_1-xy4-2560": (274.7, 78.8, 2308.5, 71.0),
    "kimi_k3_1-xy4-5120-packed-2560@0-2560@2560": (490.2, 190.6, 2691.2, 216.8),
    "kimi_k3_1-xy4-10240-packed-2560@0-2560@2560-2560@5120-2560@7680": (1003.5, 361.2, 2973.0, 392.2),
    "minimax_m4-8x4-5120": (302.2, 194.3, 1746.7, 66.9),
    "mistral_large_4-8x4-2560": (193.1, 125.6, 711.6, 53.0),
    "mistral_large_4-8x4-5120": (295.6, 169.0, 771.7, 55.8),
    "minimax_m3-2x4-2048-c2048": (564.8, 195.7, 1345.9, 85.6),
    "minimax_m3-2x4-4096-4xc1024": (1107.0, 345.0, 1440.9, 153.0),
    "minimax_m3-2x4-5120-c5120": (1292.0, 431.8, 1483.2, 185.9),
    "minimax_m3-2x4-5120-c5120-real1600@61440": (1094.2, 1086.2, 1525.2, 205.2),
    "minimax_m3-2x4-5120-c5120-real1780@61440": (1127.3, 1120.0, 1529.4, 205.2),
    "minimax_m3-2x4-5120-c5120-real3072@61440": (1297.1, 773.7, 1461.6, 186.8),
    "minimax_m3-2x4-5120-c5120-real640@61440": (870.6, 798.3, 1379.8, 245.8),
    "minimax_m3-2x4-5120-c5120-resume-real1780@63040": (948.5, 322.6, 1425.3, 208.2),
    "minimax_m3-2x4-5120-c5120-resume-real5120@63040": (1298.1, 420.0, 1485.5, 186.6),
}


# Cases gated two-sided (measure/gate.py's band: faster than baseline - margin fails too, "re-centre it"), each op at its
# own margin, from the measured run-to-run spread: (moe_head, sparse_dispatch_2d, routed_experts_combine, moe_tail).
# Every other case keeps perf_failure's one-sided limit (baseline + perf_margin + SLACK_US).
BAND_MARGINS = {
    # Dispatch round medians were 92.8-95.9 us with BFP8 (seven rounds of five replays).
    # On the original 130 W Galaxy, 14 runs across both tray halves gave head 288.8-292.7,
    # combine 1383.8-1417.1 and tail 54.8-61.4 us. Host differences can exceed these bands.
    "mistral_large_4_stage-4x4-2560": (0.05, 0.05, 0.05, 0.10),
    "mistral_5_flash-4x4-2560": (0.05, 0.10, 0.05, 0.10),
}
# Gate the calibrated synthetic stage cases here. Real checkpoint inputs are gated by test_moe_block_checkpoint_perf.
PERF_CASES = [c for c in CASES if c.model not in ("mistral_large_4_stage", "mistral_5_flash") or c.id in BLOCK_US]


def _spread(t):
    """{op: [ns]} -> 'op median (min-max) us | ...'"""
    return " | ".join(
        f"{op} {median_us(v):.0f} ({min(v) / 1e3:.0f}-{max(v) / 1e3:.0f}) us x{len(v)}"
        for op, v in t.items()
        if v and op != "other"
    ) + (f" | other {len(t['other'])} programs {sum(t['other']) / 1e3:.0f} us" if t.get("other") else "")


def _traced_times(run: _Run, mesh_device, out=None, *, report_span=False) -> dict:
    """{op: [ns]} of PERF_RUNS replays of one captured call, each op's slowest chip. A barrier ahead of the block in
    the trace (op_checks.MeshBarrier): every chip starts the head together - with it the head is 202 (199-204) us, with
    or without a long device lead ahead. MOE_PERF_BARRIER=0 measures without it. out: a list the captured call's output
    is appended to (read after the replays). report_span also times the longest chip-local head-to-tail span."""
    barrier = MeshBarrier(mesh_device) if os.environ.get("MOE_PERF_BARRIER", "1") == "1" else None

    def sync():
        if barrier is not None:
            barrier()

    sync()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    sync()
    y = run()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    try:
        if report_span:
            # Device completion can precede the last profiler callbacks. Drain warm-up in its own
            # window so a late tail cannot be paired with a measured head.
            profile_realtime_program(
                mesh_device, lambda: ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False), collect_all=True
            )
            span, t, _ = traced_block_device_times(mesh_device, tid, PERF_RUNS)
            t["moe_span"] = span
        else:
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            t = traced_op_device_times(mesh_device, tid, PERF_RUNS)
    finally:
        ttnn.release_trace(mesh_device, tid)
        if barrier is not None:
            barrier.close()
    if out is not None:
        out.append(y)
    return t


@_parametrize(PERF_CASES + PERF_ONLY)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_moe_block_perf(case, mesh_device, device_params):
    if case.mesh == "xy4":
        require_high_power("[RING, RING] 4x4 MoE block perf")
    run = _setup(case, mesh_device)
    ttnn.deallocate(run())  # (weights, programs)

    def eager():
        for _ in range(PERF_RUNS):
            ttnn.deallocate(run())

    # (eager, logged only: a chip's program that starts late on host dispatch shows the wait as device time)
    te = op_device_times(mesh_device, eager)
    logger.info(f"PERF {case.id} eager: " + _spread(te))
    t = _traced_times(run, mesh_device)
    measured = {op: median_us(t[op]) for op in BLOCK_OPS}
    logger.info(f"PERF {case.id} traced: " + _spread(t))
    if TEST_LANDING is not None:
        logger.info(f"PERF {case.id} landing {TEST_LANDING}: measured only")
        return
    baselines = dict(zip(BLOCK_OPS, BLOCK_US[case.id])) if case.id in BLOCK_US else {}
    if case.id in BAND_MARGINS:
        margins = dict(zip(BLOCK_OPS, BAND_MARGINS[case.id]))
        failures = []
        for op in BLOCK_OPS:
            if not t[op]:
                failures.append(f"PERF {case.id} {op}: no traced samples")
                continue
            lower, upper = baselines[op] * (1 - margins[op]), baselines[op] * (1 + margins[op])
            print(
                f"PERF {case.id} {op}: {measured[op]:.1f} us, baseline {baselines[op]:.1f} us "
                f"[{lower:.1f}, {upper:.1f}] (±{margins[op]:.0%}) on {machine()}"
            )
            failures.append(band_failure(f"PERF {case.id} {op}", measured[op], baselines[op], margins[op], unit="us"))
        failures = [f for f in failures if f]
        assert_perf_gate(
            not failures,
            f'{len(failures)} perf number(s) missing or outside their band (BLOCK_US["{case.id}"], '
            f"BAND_MARGINS):\n" + "\n".join(failures),
        )
        return
    assert_no_perf_failures(
        perf_failure(
            f"{case.id} {op}",
            measured[op],
            baselines.get(op),
            case.perf_margin,
            where=f'BLOCK_US["{case.id}"] ({", ".join(BLOCK_OPS)})',
        )
        for op in BLOCK_OPS
        if t[op]  # (an op the block did not run: none)
    )


# ------------------------------------------------------------------------------------------------- eager (untraced) time
EAGER_LOOPS = (1, 8, 32)  # (forwards back to back before one sync)
EAGER_RUNS = 5
EAGER_FLUSH_BYTES = 256 << 20  # (past the host's last-level cache: a cold forward, as one between other layers' ops)


@_parametrize([c for c in CASES if c.model not in ("mistral_large_4_stage", "mistral_5_flash")])
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_moe_block_eager_time(case, mesh_device, device_params):
    """An untraced forward through the model adapter, as a model's untraced layer runs it: host time to issue (enqueue)
    and wall time to the sync after, a forward - n forwards back to back (the host's caches warm), and one forward after
    the host's caches are flushed (cold: what a layer between other layers' ops sees). Measured, not gated (host time is
    the machine's); compare two builds on one Galaxy."""
    import time

    run = _setup(case, mesh_device)
    for _ in range(2):
        ttnn.deallocate(run(eager=True))  # (weights, programs: every op's cache hit from here)
    ttnn.synchronize_device(mesh_device)
    junk = torch.empty(EAGER_FLUSH_BYTES // 4, dtype=torch.float32)

    def med(v):
        return sorted(v)[len(v) // 2]

    out = []
    for n in EAGER_LOOPS:
        enq, wall = [], []
        for _ in range(EAGER_RUNS):
            ttnn.synchronize_device(mesh_device)
            spin = time.perf_counter() + 0.05  # (the core's clock up: schedutil)
            while time.perf_counter() < spin:
                pass
            t0 = time.perf_counter()
            for _ in range(n):
                ttnn.deallocate(run(eager=True))
            t1 = time.perf_counter()
            ttnn.synchronize_device(mesh_device)
            t2 = time.perf_counter()
            enq.append((t1 - t0) / n * 1e6)
            wall.append((t2 - t0) / n * 1e6)
        out.append(f"n={n} enqueue {med(enq):.0f} wall {med(wall):.0f}")
    cold = []
    for _ in range(EAGER_RUNS):
        ttnn.synchronize_device(mesh_device)
        junk.add_(1.0)  # (every line of 256 MB written: the host's caches hold none of the forward's state)
        t0 = time.perf_counter()
        y = run(eager=True)
        cold.append((time.perf_counter() - t0) * 1e6)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(y)
    out.append(f"cold enqueue {med(cold):.0f} (min {min(cold):.0f})")
    logger.info(f"EAGER {case.id}: " + " | ".join(out) + " us a forward")


# ------------------------------------------------------------------------------------------------- combine landing fit
# Which CombineLanding modes plan (fit L1) for each model, stage and chunk, and what the planner picks by default
# (rings or flat_cores, combine_choice_key): plans only - no weights, no forward. One mesh a test, every chunk and
# landing inside it.
LANDINGS = (None, "rings", "shared", "flat_cores", "shared_flat_cores")
LANDING_CHUNKS = {
    "glm53": (2560, 5120, 7680, 10240),
    "kimi_k3": (2560, 5120, 7680, 10240),
    "dsv41_flash": (2560, 5120, 7680, 10240),
    "minimax_m3": (2048, 2560, 4096, 5120, 7680, 10240),
}
LANDING_MESHES = {
    "glm53": ("8x4", "4x4-y", "4x4"),
    "kimi_k3": ("8x4", "4x4-y", "4x4"),
    "dsv41_flash": ("8x4", "4x4-y", "4x4"),
    "minimax_m3": ("8x4", "4x4-y", "4x4", "2x4", "4x2"),
}


def _landing_params(stages=None):
    out = []
    for model, meshes in (stages or LANDING_MESHES).items():
        for mesh in meshes:
            shape, make_params, topology = MESHES[mesh]
            out.append(
                pytest.param(
                    model,
                    mesh,
                    shape,
                    make_params(**MODELS[model].mesh_params()),
                    marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
                    id=f"{model}-{mesh}",
                )
            )
    return out


@_parametrize(
    [BlockCase(m, "4x4", 2560) for m in ("glm53", "kimi_k3_1", "mistral_large_4_stage")]
    + [c for c in CASES if c.model == "mistral_5_flash" and c.pad is None]
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
def test_head_plan_weight_traffic(case, mesh_device, device_params):
    """Read the actual 4x4 shared-engine packing without running any kernels."""
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf

    model = case.model
    m = MODELS[model]
    flash = model == "mistral_5_flash"
    width = len(case.chunks) if case.chunks else 1
    try:
        opts = mbf.MoEBlockFfnOptions(align_head_to_chunks=flash)
        ffn = mbf.TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=m.layer, options=opts)
        block = ffn._block(case.chunk, width)
        plan = block.head_fit.planned[0]
        d = ffn.dims
        assert plan.parts["engine_weight_reads"] in (1, plan.layout.row_chunks)
        assert plan.parts["shared_input_step_bytes"] == (2 * 11 * 2048 if flash and width == 1 else 0)
        if flash:
            assert block.resources.config.forward_chunks == block.row_blocks == width
            assert block.splits == plan.layout.row_chunks == plan.parts["engine_weight_reads"] == 1
            from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import check_routed_traffic

            layout = ffn._routed_layout(block)
            check_routed_traffic(layout)
            assert layout["down_k_tiles"] == 28 and layout["down_columns_per_core"] == [8] * 48
            assert sorted(zip(layout["down_k_first"], layout["down_first_columns"], strict=True)) == [
                (k, c) for k in range(0, 224, 28) for c in range(0, 48, 8)
            ]
            writers = [c for k, c in zip(layout["down_k_first"], layout["down_out_first"], strict=True) if k < 112]
            assert sorted(writers) == list(range(0, 48, 2))
        assert block.dtypes.shared_weights == ttnn.bfloat8_b
        assert block.dtypes.shared_fidelity == ttnn.MathFidelity.HiFi2
        assert block.dtypes.routed_weights == ttnn.bfloat4_b
        # Up and down, plus gate on the gated models. Count the TP shard
        # of the latent projection. K3.1 has padded passes in this layout.
        matrices = 2 if flash else 3
        width = matrices * d.shared_expert_hidden_dim + (d.latent_dim or 0)
        logical_bytes = (d.emb_dim // 32) * (width // 4 // 32) * 1088
        packed_bytes = plan.parts["engine_weight_bytes"]
        if model == "kimi_k3_1":
            assert packed_bytes >= logical_bytes
        else:
            assert packed_bytes == logical_bytes
        assert all(plan.parts[k + "_tile_products"] > 0 for k in ("up", "down", "router"))
    finally:
        _release_blocks(mesh_device)


@pytest.mark.parametrize(
    "model, mesh, mesh_device, device_params", _landing_params(), indirect=["mesh_device", "device_params"]
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
def test_combine_landing_fit(model, mesh, mesh_device, device_params):
    """Each landing's plan (fits or why not; accumulators, landing depth, injection / local rings, accumulators on the
    ports, the flat expert cores' pool) for every chunk: LANDING lines, one per (chunk, landing). Fails only if
    production's planner choice (landing None) does not fit a chunk the model runs at on this stage."""
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf

    m = MODELS[model]
    no_fit = []
    for chunk in LANDING_CHUNKS[model]:
        if chunk % (tuple(mesh_device.shape)[0] * 32):
            continue
        for landing in LANDINGS:
            opts = mbf.MoEBlockFfnOptions(combine_landing=landing)
            ffn = mbf.TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=m.layer, options=opts)
            tag = f"LANDING {model} {mesh} {chunk} {landing or 'auto'}:"
            try:
                block = ffn._block(chunk)
                kw = block.expert_kw
                d = moe_block_utils.routed_experts_combine_l1_plan(
                    block.resources,
                    max_tokens_per_expert=kw["max_tokens_per_expert"],
                    layout=kw["layout"],
                    combine=block.combine,
                    dispatch_group=block.plan.l1.dispatch_group,
                    head_port_cb=block.plan.l1.head_port_cb,
                )
                used = ("shared_" if d["shared_landing"] else "") + (
                    "flat_cores" if d["landing_on_flat_expert_cores"] else "rings"
                )
                used = {"shared_rings": "shared"}.get(used, used)
                logger.info(
                    f"{tag} FITS used {used} accumulators {d['accumulator_count']} landing slots a source "
                    f"{d['landing_slots_per_source']} injection ring {d['injection_ring_slots']} local ring "
                    f"{d['local_ring_slots']} accumulators_on_ports {int(d['accumulators_on_ports'])} landing slots an "
                    f"accumulator {d['landing_slots_per_accumulator']} pool_slots {d['pool_slots']} arena "
                    f"{d['arena_bytes'] >> 10} KB static {d['static_bytes'] >> 10} KB row blocks x splits "
                    f"{block.row_blocks}x{block.splits}"
                )
            except Exception as e:  # (a plan that does not fit raises: the reason is the first line)
                why = str(e).strip().splitlines()
                why = next(
                    (w for w in why if "does not fit" in w or "TT_FATAL" in w or "fit" in w), why[0] if why else ""
                )
                logger.info(f"{tag} NO-FIT {why[:300]}")
                if landing is None:
                    no_fit.append(chunk)
            finally:
                _release_blocks(mesh_device)
    assert not no_fit, f"{model} {mesh}: the planner's choice does not fit chunks {no_fit}"


def _release_blocks(mesh_device):
    """Drop the model adapter's cached blocks on this mesh and release their resources (arena, words)."""
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf

    mbf.release_blocks(mesh_device)


# ------------------------------------------------------------------------------------------------- combine landing perf
LANDING_MODES = ("rings", "shared", "flat_cores", "shared_flat_cores")
# Rounds a chunk's landings are measured in, each round in a rotated order: a drift over the sweep (clock, power)
# falls on every landing alike, and the planner's choice next to the landing it picks is the run's noise.
LANDING_ROUNDS = 3
# The planner's refusal of a landing: MoEBlock's plan (MoEBlock._plan_splits, at the block's build) raises the first
# plan's TT_FATAL as a RuntimeError - routed_experts_combine's "does not fit (N cores, K KB): why" / "FlatCores landing -
# no free slot on the flat expert cores", or, at the landing's accumulators, "moe_block: the MoE head does not fit".
_REFUSAL = re.compile(r"does not fit|no free slot on the flat expert cores")


def _plan_refusal(e: BaseException) -> Optional[str]:
    """The planner's refusal line in e (a RuntimeError from the block's plans), else None."""
    if not isinstance(e, RuntimeError):
        return None
    return next((w for w in str(e).strip().splitlines() if _REFUSAL.search(w)), None)


@pytest.mark.parametrize(
    "model, mesh, mesh_device, device_params", _landing_params(), indirect=["mesh_device", "device_params"]
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(7200)
def test_combine_landing_sweep(model, mesh, mesh_device, device_params):
    """Each landing's traced device time for every chunk the model runs at on this stage (random weights, a full chunk):
    a LANDINGPERF line per (round, chunk, landing) - each op's median over PERF_RUNS replays (MeshBarrier ahead), and
    the output bit-compared with the planner's choice's (the combine's snap makes the sum independent of the landing
    order: a landing whose output differs is wrong, not merely slower). LANDING_ROUNDS rounds a chunk, each in a
    rotated landing order. A landing the planner refuses (_plan_refusal) logs NO-FIT with the reason and the sweep goes
    on. Measures only; fails if the planner's choice does not plan or run at a chunk, if any landing that planned fails
    to run or be profiled, or if a landing that ran gives a different output."""
    import gc

    m = MODELS[model]
    R, C = tuple(mesh_device.shape)
    sd = m.state_dict(R * C)
    wrong = []
    landings = (None, *LANDING_MODES)
    for chunk in LANDING_CHUNKS[model]:
        if chunk % (tuple(mesh_device.shape)[0] * 32):
            continue
        case = BlockCase(model, mesh, chunk)
        ref = None  # (the planner's choice's output: round 0 runs it first)
        order = [(r, landings[(r + i) % len(landings)]) for r in range(LANDING_ROUNDS) for i in range(len(landings))]
        for rnd, landing in order:
            tag = f"LANDINGPERF {model} {mesh} {chunk} {landing or 'auto'}: round {rnd}"
            run = None
            try:
                run = _setup(case, mesh_device, landing=landing, sd=sd)
                try:
                    block = run.ffn._block(chunk)  # (the block's plans: where a landing that does not fit is refused)
                except RuntimeError as e:
                    why = _plan_refusal(e)
                    if landing is None or why is None:  # (the planner's own choice must plan; other errors are bugs)
                        raise
                    logger.info(f"{tag} NO-FIT {why[:300]}")
                    continue
                # (from here every failure - weights, programs, execution, the profiler - fails the test)
                ttnn.deallocate(run())  # (weights, programs)
                out = []
                t = _traced_times(run, mesh_device, out)
                y = _to_host(out[0], mesh_device, chunk, m.cfg.EMB_SIZE, case)
                ttnn.deallocate(out[0])
                if ref is None:
                    assert landing is None, f"{model} {mesh} {chunk}: {landing} ran before the planner's choice"
                    ref, same = y, "ref"
                else:
                    d = (y - ref).abs().max().item()
                    same = "bit-identical" if d == 0 else f"DIFFERS max |d| {d:.3g}"
                    if d != 0:
                        wrong.append(f"{chunk} {landing}")
                logger.info(
                    f"{tag} "
                    + " | ".join(f"{op} {median_us(t[op]):.1f}" for op in BLOCK_OPS if t[op])
                    + f" us | accumulators {block.accumulators} | output {same}"
                )
            finally:
                del run
                gc.collect()
                _release_blocks(mesh_device)
    assert not wrong, f"{model} {mesh}: landings whose output differs from the planner's choice: {wrong}"


# ------------------------------------------------------------------------------------------------------- chunk switch
SWITCH_STAGES = {
    "mistral_5_flash": ("4x4",),
    "glm53": ("8x4", "4x4", "xy4"),
    "kimi_k3": ("8x4", "4x4-y", "4x4"),
    "kimi_k3_1": ("xy4",),
}


@pytest.mark.parametrize(
    "model, mesh, mesh_device, device_params", _landing_params(SWITCH_STAGES), indirect=["mesh_device", "device_params"]
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_moe_block_chunk_switch(model, mesh, mesh_device, device_params):
    """Compare A/B/A with B/A/B. The first call of each order gives a cold reference for that length."""
    import gc

    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf

    m = MODELS[model]
    R, C = tuple(mesh_device.shape)
    H = m.cfg.EMB_SIZE
    sd = m.state_dict(R * C)
    try:
        if model == "mistral_5_flash":
            a, b = 2560, 10240
        elif mesh == "xy4":
            # Exercise a single head pack across different row chunk counts.
            a, b = 2560, 5120
        else:
            keys = {}
            for chunk in LANDING_CHUNKS[model]:
                if chunk % (R * 32):
                    continue
                opts = mbf.MoEBlockFfnOptions(combine_snap=COMBINE_SNAP)
                probe = mbf.TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=m.layer, state_dict=sd, options=opts)
                keys[chunk] = probe._packing(probe._block(chunk))
                _release_blocks(mesh_device)
            # Prefer a change in head layout, then a change in routed weights.
            pairs = [(a, b) for a in keys for b in keys if a < b]
            pick = next(((a, b) for i in (0, 1) for a, b in pairs if keys[a][i] != keys[b][i]), None)
            if pick is None:
                pytest.skip(f"{model} {mesh}: all chunks pack the layer's weights alike")
            a, b = pick

        cases = {c: BlockCase(model, mesh, c) for c in (a, b)}
        if mesh == "xy4" or model == "mistral_5_flash":
            cases[b] = replace(cases[b], chunks=tuple((i, i * a, (i + 1) * a) for i in range(b // a)))
        runs = {c: _setup(case, mesh_device, COMBINE_SNAP, landing=None, sd=sd) for c, case in cases.items()}
        outputs = {}
        for first, other in ((a, b), (b, a)):
            ffn = runs[first].ffn
            for c in (first, other, first):
                y = replace(runs[c], ffn=ffn)()
                host = _to_host(y, mesh_device, c, H, cases[c])
                ttnn.deallocate(y)
                assert torch.isfinite(host).all()
                if c in outputs:
                    torch.testing.assert_close(host, outputs[c], rtol=0, atol=0)
                else:
                    outputs[c] = host
            if mesh == "xy4":
                short, long = (ffn._weights(ffn._block(c, runs[c].F)).head for c in (a, b))
                assert short is long, "changing row chunks should reuse the prepared head"
                del short, long
            if first == b and runs[b].shared_tt is not None:
                # F4 reads each shared input independently. F1 updates the address at each K step.
                # Compare before the tail, using all four distinct lanes on every SP rank.
                def shared(c):
                    t = ffn._block(c, runs[c].F).last_head.shared_expert_output
                    return _to_host(t, mesh_device, c, H).reshape(R, -1, a // R, H)

                packed = shared(b)
                assert packed.abs().amax() > 0
                xs, ys = (ttnn.split(t, a // R, dim=2) for t in (runs[b].x_tt, runs[b].shared_tt))
                for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                    ttnn.deallocate(ffn(x, shared_input=y))
                    assert torch.equal(shared(a)[:, 0], packed[:, i])
            # Release the first adapter's routed experts before packing the next one.
            runs[first].ffn = None
            del ffn
            gc.collect()
    finally:
        gc.collect()
        _release_blocks(mesh_device)


def _check_compact_replay(run, block, mesh_device, chunk, capacity, n, width):
    """Reuse one metadata page across compact and full traces, changing ragged lengths and slots on replay."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words

    sp = mesh_device.shape[0]
    rows = chunk // sp
    x = ttnn.slice(run.x_tt, (0, 0, 0, 0), (1, 1, n * rows, run.x_tt.shape[-1]))
    first = [(i, 0, chunk) for i in range(n)]
    second = [(n - i, 0, chunk) for i in range(n)]
    first[0] = (0, 0, 705)
    second[-1] = (1, chunk, chunk + 129)
    meta = block._meta_tensor(forward_words(first, capacity))

    def compact():
        return run.ffn(x, forward_metadata=meta, forward_chunks=capacity, active_chunks=n, residual_chunks=n)

    def full():
        return run.ffn(run.x_tt, forward_metadata=meta, forward_chunks=capacity)

    def bounded():
        return run.ffn(run.x_tt, forward_metadata=meta, forward_chunks=capacity, active_chunks=n)

    def read(out, slots):
        return _to_host(out, mesh_device, slots * chunk, width).reshape(sp, slots, rows, width)

    # A caller retaining a full activation can still give the aligned plan a static bound.
    variants = (compact, full, bounded) if block.chunk_aligned else (compact, full)
    traces = []
    outputs = {}
    try:
        for issue in variants:
            ttnn.deallocate(issue())
        for issue in variants:
            tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            out = issue()
            ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
            traces.append(tid)
            outputs[issue] = out

        for chunks in (first, second, first):
            words = forward_words(chunks, capacity)
            host = ttnn.from_torch(
                torch.tensor([[[words]]], dtype=torch.int64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            ttnn.copy_host_to_device_tensor(host, meta)
            for tid in traces:
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
            got = read(outputs[compact], n)
            if bounded in outputs:
                padded = read(outputs[bounded], capacity)
                assert torch.equal(padded[:, :n], got)
                assert not torch.count_nonzero(padded[:, n:])
            ref = read(outputs[full], capacity)[:, :n]
            # Grouped full packs can have a different BF16 accumulation order.
            result = measure_accuracy(
                ref, got, name="full vs compact replay", pcc_threshold=0.999, nrmse_threshold=0.01
            )
            assert result.ok, "\n".join(result.failures)
            # An independent host record catches two traces both using the original metadata.
            eager = run.ffn(x, chunks=chunks, forward_chunks=capacity, active_chunks=n, residual_chunks=n)
            assert torch.equal(got, read(eager, n))
            ttnn.deallocate(eager)
        assert x.is_allocated()
    finally:
        for tid in traces:
            ttnn.release_trace(mesh_device, tid)
        for out in outputs.values():
            ttnn.deallocate(out)
        ttnn.deallocate(meta)
        ttnn.deallocate(x)


@_parametrize(
    [
        BlockCase("kimi_k3_1", "xy4", 8 * 2560),
        BlockCase("kimi_k3", "4x4", 4 * 2560),
        BlockCase("glm53", "4x4", 4 * 2560),
        BlockCase("glm53", "4x4", 3 * 2560),
        BlockCase("minimax_m3", "2x4", 4 * 1024),
    ]
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1200)
def test_moe_block_packed_prefix(case, mesh_device, device_params, monkeypatch):
    """Skip empty blocks for both tails, including whole idle splits at the metadata limit."""
    chunk = 1024 if case.model == "minimax_m3" else 2560
    capacity = case.chunk // chunk
    sp = mesh_device.shape[0]
    run = _setup(case, mesh_device)
    block = run.ffn._block(case.chunk, capacity)
    calls = []
    forward = block._forward

    def count(x, weights, span, split=0):
        out = forward(x, weights, span, split=split)
        calls.append((split, span["live_chunks"], block.last_head.row_blocks, block.last_head.active_blocks))
        return out

    def host(out, slots=capacity):
        value = _to_host(out, mesh_device, slots * chunk, MODELS[case.model].cfg.EMB_SIZE)
        ttnn.deallocate(out)
        return value.reshape(sp, slots, chunk // sp, -1)

    monkeypatch.setattr(block, "_forward", count)
    try:
        per_split = block.chunks_per_split
        assert block.chunk_aligned and per_split * block.splits == capacity
        # Allocate staging on a partial call first, then alternate schedules.
        for n in [1, *range(capacity, 0, -1), capacity]:
            chunks = [(i, 0, chunk) for i in range(n)] + [(0, 0, 0)] * (capacity - n)
            if 1 < n < capacity:
                chunks[0] = (0, 0, 705)
            calls.clear()
            # Eager infers the live count from host chunks. Only a trace supplies it explicitly.
            y = host(run.ffn(run.x_tt, chunks=chunks, forward_chunks=capacity))
            assert [(split, live) for split, live, _, _ in calls] == [
                (i // per_split, min(n - i, per_split)) for i in range(0, n, per_split)
            ]
            assert all(active * per_split == live * total for _, live, total, active in calls)
            grouped = any(total < block.row_blocks for _, _, total, _ in calls)
            if capacity == 8:
                assert block.splits == 2
                assert grouped == (n >= per_split or n == 2)
            if n == 2 and capacity == 4 and case.model == "kimi_k3":
                assert (block.last_head.active_blocks, block.last_head.row_blocks) == (1, 2)
            if n == capacity == 4:
                # The four-chunk production shapes can all reuse grouped full packs.
                assert block.splits == 1 and block.last_head.row_blocks < capacity
            # Check the last executed split before the control can clear stale routes.
            _, live, total, active = calls[-1]
            if live < per_split:
                for shard in ttnn.get_device_tensors(block.last_head.route_words):
                    routes = ttnn.to_torch(shard).reshape(total, -1)
                    assert not torch.count_nonzero(routes[active:].to(torch.int64))
            # Force the one-chunk layout for the reference, even for a full pack.
            ref = host(
                block(run.x_tt, run.ffn._weights(block), chunks=chunks, live_chunks=capacity, allow_grouping=False)
            )
            assert torch.isfinite(y).all()
            if grouped:
                # Grouping chunks changes the BF16 accumulation order.
                result = measure_accuracy(
                    ref[:, :n], y[:, :n], name="grouped vs chunk-aligned MoE", pcc_threshold=0.999, nrmse_threshold=0.01
                )
                assert result.ok, "\n".join(result.failures)
            else:
                assert torch.equal(ref[:, :n], y[:, :n])
            assert not torch.count_nonzero(y[:, n:])

            if n < capacity:
                # A compact caller can omit whole splits as well as the unused rows of the final split.
                x = ttnn.slice(run.x_tt, (0, 0, 0, 0), (1, 1, n * chunk // sp, run.x_tt.shape[-1]))
                compact = run.ffn(x, chunks=chunks, forward_chunks=capacity, active_chunks=n, residual_chunks=n)
                assert torch.equal(host(compact, n), y[:, :n])
                assert x.is_allocated()
                ttnn.deallocate(x)

        for n in (max(1, capacity // 2 - 1), capacity // 2 + 1):
            _check_compact_replay(run, block, mesh_device, chunk, capacity, n, MODELS[case.model].cfg.EMB_SIZE)
    finally:
        _release_blocks(mesh_device)


@_parametrize([BlockCase("glm53", "4x4", 2 * 5120)])
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1200)
def test_moe_block_packed_subdivisions(case, mesh_device, device_params, monkeypatch):
    """Exercise two blocks per chunk even on machines where the larger block would fit."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import moe_block_utils

    make_config = moe_block_utils.MoEBlockConfig

    def subdivided(**kwargs):
        config = make_config(**kwargs)
        config.force_head_row_blocks = 4
        return config

    monkeypatch.setattr(moe_block_utils, "MoEBlockConfig", subdivided)
    run = _setup(case, mesh_device)
    try:
        block = run.ffn._block(case.chunk, 2)
        assert block.chunk_aligned and block.chunks_per_split == 2 and block.row_blocks == 4
        y = run.ffn(run.x_tt, chunks=[(0, 0, 5120), (0, 0, 0)], forward_chunks=2)
        assert block.last_head.active_blocks == 2
        width = MODELS[case.model].cfg.EMB_SIZE
        got = _to_host(y, mesh_device, case.chunk, width).reshape(mesh_device.shape[0], 2, -1, width)
        assert not torch.count_nonzero(got[:, 1])
        ttnn.deallocate(y)
        _check_compact_replay(run, block, mesh_device, 5120, 2, 1, width)
    finally:
        _release_blocks(mesh_device)


@_parametrize([BlockCase("glm53", "4x4", 4 * 1920)])
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1200)
def test_moe_block_packed_unaligned(case, mesh_device, device_params):
    """480 rows/chunk/chip can compact the residual but cannot form a whole 128-row TP group."""
    run = _setup(case, mesh_device)
    capacity = 4
    chunk = case.chunk // capacity
    sp = mesh_device.shape[0]
    rows = chunk // sp
    width = MODELS[case.model].cfg.EMB_SIZE
    try:
        block = run.ffn._block(case.chunk, capacity)
        assert not block.chunk_aligned
        for n in (1, 3, 2):
            chunks = [(i, 0, chunk) for i in range(n)] + [(0, 0, 0)] * (capacity - n)
            full = run.ffn(run.x_tt, chunks=chunks, forward_chunks=capacity)
            ref = _to_host(full, mesh_device, case.chunk, width).reshape(sp, capacity, rows, width)
            ttnn.deallocate(full)
            x = ttnn.slice(run.x_tt, (0, 0, 0, 0), (1, 1, n * rows, run.x_tt.shape[-1]))
            y = run.ffn(x, chunks=chunks, forward_chunks=capacity, active_chunks=n, residual_chunks=n)
            value = _to_host(y, mesh_device, n * chunk, width).reshape(sp, n, rows, width)
            assert torch.isfinite(value).all() and torch.equal(value, ref[:, :n])
            ttnn.deallocate(y)
            ttnn.deallocate(x)
        for n in (1, 3):
            _check_compact_replay(run, block, mesh_device, chunk, capacity, n, width)
    finally:
        _release_blocks(mesh_device)


# ------------------------------------------------------- Recorded MoE inputs
def _checkpoint_forward(mesh, moe, layer, inputs, *, serving):
    """F1 and packed AAAB use the same inputs, clock and output checks. Keep uploads outside timing."""
    from models.demos.common.prefill.chunk_layout import pack_forward_tokens
    from models.demos.common.prefill.prefill_chunk import PrefillChunk, forward_metadata_words
    from models.demos.deepseek_v3_d_p.tests.moe_block import checkpoint as data
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import moe_forward_kwargs
    from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import ROUTED_CONVERSION

    width, chunk = len(inputs), data.CHUNK
    block = moe._block(width * chunk, width)
    layout = moe._routed_layout(block)
    assert block.dtypes.routed_weights == ttnn.bfloat4_b
    data.check_routed_traffic(layout)
    meta, kwargs, order = None, {}, slice(None)
    if width == 4:
        from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg

        starts = [start for start, *_ in inputs]
        assert starts == [0, chunk, 2 * chunk, 53760]
        chunks = [PrefillChunk(int(i == 3), start, start + chunk) for i, start in enumerate(starts)]
        order = torch.tensor(
            pack_forward_tokens([list(range(i * chunk, (i + 1) * chunk)) for i in range(4)], starts, 4)
        )
        meta = _metadata_msg(mesh, forward_metadata_words(chunks, 4))
        kwargs = moe_forward_kwargs(chunks, meta)

    def upload(key):
        x = torch.cat([v[key] for _, v, _, _ in inputs])[order].bfloat16()
        return chunk_to_device(mesh, x[None, None], (2, 3))

    a, b = upload("shortcut"), upload("ffn_norm")

    def run():
        return moe(a, shared_input=b, **kwargs)

    try:
        if serving:
            ttnn.synchronize_device(mesh)
            ttnn.distributed_context_barrier()
        outputs = []
        actual, row = measure_replays(
            mesh, run, profile_ops=lambda: _traced_times(run, mesh, outputs, report_span=True)
        )
        times = row.pop("op_ns")
        assert all(len(times[name]) == PERF_RUNS for name in BLOCK_OPS)
        torch.testing.assert_close(actual, _to_host(outputs[0], mesh, *actual.shape), atol=0, rtol=0)
        ttnn.deallocate(outputs[0])
    finally:
        for t in (a, b, meta):
            if t is not None:
                ttnn.deallocate(t)

    if width == 1:
        picks, weights = data.check_placement(block.last_head, return_weights=True)
        routes = torch.cat([picks, weights], dim=-1).unsqueeze(0)
    else:
        raw = [ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(block.last_head.routing_rows)]
        routes = data.packed_route_rows(torch.stack(raw), block.row_blocks)
        actual = actual[order.argsort()]
    ids = routes[..., :10]
    counts = data.expert_counts(ids[0] if width == 1 else ids)
    torch.testing.assert_close(counts, _routing_counts(block.last_head, counts.numel(), len(counts)), atol=0, rtol=0)
    op_us = {name: median_us(times[name]) for name in BLOCK_OPS}
    row.update(
        layer=layer,
        width=width,
        op_us=op_us,
        moe_span_us=[ns / 1000 for ns in times["moe_span"]],
        other_us=sum(times["other"]) / PERF_RUNS / 1000,
        routed_conversion=ROUTED_CONVERSION,
        routed_weight_format="bfloat4_b",
        remapped_slots=moe.dims.router.remap_experts,
        down_ksplit=layout["down_ksplit"],
        down_workers=layout["down_core_count"],
        combine_landing=moe.options.combine_landing or "default",
        **data.owner_loads(counts),
    )

    def digest(t):
        return hashlib.sha256(t.contiguous().numpy()).hexdigest()

    lanes, misses = [], []
    for (start, v, source, packed), out, picks, words in zip(inputs, actual.chunk(width), ids, routes, strict=True):
        logical = data.checkpoint_ids(moe)[picks]
        score = data.block_accuracy(out, v["shared_out"] + v["routed_out"], packed)
        for prefix in ["", "packed_"] if packed is not None else [""]:
            pair = score[prefix + "pcc"], score[prefix + "nrmse"]
            if not data.within_tolerance(*pair):
                misses.append((layer, start, prefix or "checkpoint", *pair))
        lanes.append(
            dict(
                start=start,
                source=source,
                output_sha256=digest(out),
                logical_topk_sha256=digest(logical),
                topk_sha256=digest(picks),
                router_weights_sha256=digest(words[:, 10:]),
                picks=picks.numel(),
                matched=int((v["router"].gather(1, logical) > 0).sum()),
                **score,
            )
        )
    print("MoE checkpoint " + json.dumps(dict(row, lanes=lanes), allow_nan=False), flush=True)
    limits = data.checkpoint_limits(layer, inputs[0][0], row["replay_ms"], op_us) if width == 1 else []
    return limits, misses


def _checkpoint_replays(mesh, root, layers, groups, width, *, serving=False):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.moe_block import checkpoint as data
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import build_moe

    require_high_power("MoE checkpoint")
    require_realtime_profiler("MoE checkpoint")
    failures, misses = [], []
    total = 0
    for layer in layers:
        ref = NemoChonkReference(root, layers=[layer])
        try:
            cache = data.routed_cache(mesh, ref.ckpt)
            moe = build_moe(mesh, layer, ref.w[layer], cache_path=cache)
            moe._weights(moe._block(data.CHUNK * width, width))
            inputs = []
            for start, v, source in data.moe_inputs(root, layer, groups):
                packed = None
                if not serving:
                    projected = v.get("routed_projected_v1")
                    if projected is None:
                        projected = data.stored_routed(ref, layer, v["shortcut"], v["router"], cache=cache)
                    packed = v["shared_out"] + projected
                inputs.append((start, v, source, packed))
                if len(inputs) == width:
                    gates, accuracy = _checkpoint_forward(mesh, moe, layer, inputs, serving=serving)
                    failures.extend(gates)
                    misses.extend(accuracy)
                    total += width
                    inputs.clear()
            assert not inputs
        finally:
            ref.ckpt.close()
            del ref
    assert total == len(layers) * sum(len(starts) for _, starts, _ in groups)
    return failures, misses


@flash_checkpoint("moe", 5, 41)
@torch.inference_mode()
def test_moe_block_checkpoint_perf(mesh_device, device_params, layer):
    from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import moe_fixture_starts, moe_replay_groups

    root = Path(os.environ["M5_CHECKPOINT"])
    inputs = Path(os.environ["M5_BLOCK_INPUTS"])
    starts = moe_fixture_starts(int(os.getenv("M5_MOE_START", "0")), int(os.getenv("M5_MOE_CHUNKS", "1")))
    extra = os.getenv("M5_MOE_EXTRA_REPLAYS")
    groups = (
        moe_replay_groups(inputs, starts, os.environ["M5_GOLDEN"], json.loads(extra))
        if extra
        else [(inputs, starts, None)]
    )
    try:
        failures, misses = _checkpoint_replays(mesh_device, root, [layer], groups, 1)
    finally:
        _release_blocks(mesh_device)
    assert_no_perf_failures(failures)
    assert not misses, misses


@pytest.mark.uncollect_if(
    pred=lambda **_: os.getenv("PREFILL_MODEL") != "mistral_5_flash"
    or os.getenv("TT_RUN_RANK") not in {"0", "1"}
    or not all(
        os.getenv(k)
        for k in ("M5_CHECKPOINT", "M5_BLOCK_INPUTS", "M5_GOLDEN", "M5_MOE_EXTRA_REPLAYS", "PREFILL_TTNN_CACHE")
    )
)
@pytest.mark.timeout(7200)
@torch.inference_mode()
def test_serving_moe(monkeypatch):
    from models.demos.common.prefill.runners import prefill_runner as runner
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
    from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import serving_moe_inputs
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig

    assert runner.ADAPTER.name == "mistral_5_flash"
    assert runner.NUM_USERS == FlashConfig.MAX_USERS and runner.FORWARD_CHUNKS in (1, 4)
    assert runner._FABRIC_PAYLOAD_SIZE == FlashConfig.FABRIC_PAYLOAD_SIZE
    assert runner.D2D_RELAY
    assert os.getenv("MOE_PERF_BARRIER", "1") == "1"
    root = Path(os.environ["M5_CHECKPOINT"])
    cfg = load_config(root)
    stages, groups = serving_moe_inputs(cfg, root, os.environ)
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 2
    rank = int(ttnn.distributed_context_get_rank())
    layers = stages[rank]
    print(f"Flash MoE rank={rank} testing {len(layers)}/18 layers {layers}", flush=True)
    monkeypatch.setattr(runner, "_TRACE_REGION_SIZE", 256 << 20)
    with runner._runner_mesh(rank, 2) as mesh:
        check_worker_l1(mesh)
        try:
            failures, misses = _checkpoint_replays(mesh, root, layers, groups, runner.FORWARD_CHUNKS, serving=True)
            ttnn.distributed_context_barrier()
        finally:
            _release_blocks(mesh)
    assert_no_perf_failures(failures)
    assert not misses, misses
