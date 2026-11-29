# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa (sparse MLA prefill) — NIGHTLY full coverage (Blackhole only).

Comprehensive sweeps over shapes, sparsity, head count, query sub-blocking, and fp8 q/kv, plus a perf-only
case on the production shape. The fast post-commit smoke is in
tests/ttnn/unit_tests/operations/sdpa/test_sparse_sdpa.py (shared helpers in sparse_sdpa_test_utils.py).
"""

import statistics

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_blackhole, skip_with_llk_assert, skip_with_watcher
from tests.ttnn.profiling.realtime_profiler_utils import profile_realtime_program
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import (
    ATTENTION_SINK_SHAPES,
    make_attention_sink_inputs,
    make_inputs,
    golden,
    to_dev,
    run_op,
    pcc,
)

K_DIM = 576  # head dim (q/kv width)
V_DIM = 512  # V width / output width (op arg)
SCALE = K_DIM**-0.5
BF16_KV = ttnn.transformer.SparseKVFormat.BF16
FP8_KV = ttnn.transformer.SparseKVFormat.FP8_E4M3
SCALED_FP8_KV = ttnn.transformer.SparseKVFormat.SCALED_FP8

# Open the device ONCE per module (not per test) — all tests share one device config, so this avoids the
# ~1.7s open/close on every parametrized case. The program cache persists across tests, which is fine: the
# recompile/indexed tests clear_program_cache() at their start, and the hash keeps distinct configs separate.
pytestmark = pytest.mark.use_module_device


# ---- SINGLE-CHUNK PCC (k_chunk == TOPK) vs sparse_mla golden, across shapes + sparsity ----
@run_for_blackhole()
@pytest.mark.parametrize("S,T,TOPK", [(64, 256, 32), (64, 512, 64), (32, 1024, 128)])
@pytest.mark.parametrize(
    "nv_fn,nv_id",
    [(lambda s: 10**9, "all_valid"), (lambda s: 1 + (s % 7), "few_valid"), (lambda s: 1 + (s * 3) % 20, "boundary")],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_sparse_sdpa_pcc_single_chunk(device, S, T, TOPK, nv_fn, nv_id):
    H = 32
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, nv_fn)
    out, scale = run_op(q, kv, indices, device, k_chunk_size=TOPK, v_dim=V_DIM)  # single chunk
    p = pcc(out, golden(q, kv, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (S={S},T={T},TOPK={TOPK},{nv_id})"


# ---- multi-chunk PCC vs sparse_mla golden (needs flash accumulation), across shapes + sparsity ----
@run_for_blackhole()
@pytest.mark.parametrize("S,T,TOPK,kc", [(64, 256, 64, 32), (64, 512, 128, 64), (32, 1024, 256, 128)])
@pytest.mark.parametrize(
    "nv_fn,nv_id",
    [
        (lambda s: 10**9, "all_valid"),
        (lambda s: 1 + (s % 7), "few_valid"),
        (lambda s: 1 + (s * 3) % 50, "mid_tile_boundary"),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_sparse_sdpa_pcc(device, S, T, TOPK, kc, nv_fn, nv_id):
    H = 32
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, nv_fn)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM)
    p = pcc(out, golden(q, kv, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (S={S},T={T},TOPK={TOPK},kc={kc},{nv_id})"


# ---- Multi-token-per-core: S (256) > num_cores (110) => each core processes 2-3 tokens.
#      Guards the per-token CB lifecycle (Q_IN/max/sum/out must be clean between tokens). ----
@run_for_blackhole()
@pytest.mark.parametrize("TOPK,kc", [(64, 64), (64, 32), (128, 32)], ids=["1chunk", "2chunk", "4chunk"])
def test_sparse_sdpa_multitoken(device, TOPK, kc):
    H, S, T = 32, 256, 512
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: 1 + (s * 5) % TOPK)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM)
    p = pcc(out, golden(q, kv, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (S={S},T={T},TOPK={TOPK},kc={kc})"


# ---- Arbitrary head count: H = Sqt*32 query tile-rows processed in DST-sized groups. The upper bound is
#      per-core L1 (flash state + Q scale with H), so it depends on k_chunk (see the aggressive-block test).
#      Exercises all_valid + a mid-tile boundary mask, multi-token/core (S>cores guards the cb_q_in pop). ----
@run_for_blackhole()
@pytest.mark.parametrize("H", [32, 64, 96, 128], ids=["h32", "h64", "h96", "h128"])
@pytest.mark.parametrize(
    "nv_fn,nv_id",
    [(lambda s: 10**9, "all_valid"), (lambda s: 1 + (s * 3) % 50, "mid_tile_boundary")],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_sparse_sdpa_heads(device, H, nv_fn, nv_id):
    S, T, TOPK, kc = 256, 512, 128, 64  # 2 chunks (Skt=2); S>cores => multi-token/core (guards cb_q_in pop)
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, nv_fn)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM)
    p = pcc(out, golden(q, kv, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (H={H},{nv_id})"


# ---- Aggressive blocking: k_chunk=32 (smallest) minimizes the per-chunk K/score L1, freeing room for more
#      query tile-rows. H=192 fits at k_chunk=32 but OOMs at k_chunk=256 (measured max H: 96@256, 192@32). ----
@run_for_blackhole()
@pytest.mark.parametrize(
    "nv_fn,nv_id",
    [(lambda s: 10**9, "all_valid"), (lambda s: 1 + (s * 3) % 50, "mid_tile_boundary")],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_sparse_sdpa_heads_aggressive_block(device, nv_fn, nv_id):
    H, S, T, TOPK, kc = 192, 64, 512, 128, 32  # k_chunk=32 (Skt=1) => 4 chunks; large H fits via tiny per-chunk L1
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, nv_fn)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM)
    p = pcc(out, golden(q, kv, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (H={H},kc={kc},{nv_id})"


# ---- fp8 K/V cache: kv stored as FP8_E4M3 (halves the dominant K-gather bytes). Compute tilizes fp8 ->
#      bfp8_b with a 32-bit dest (auto-enabled for fp8). Golden uses the fp8-quantized kv. ----
@run_for_blackhole()
@pytest.mark.parametrize("S,T,TOPK,kc", [(64, 512, 128, 64), (32, 1024, 256, 128)])
@pytest.mark.parametrize(
    "nv_fn,nv_id",
    [(lambda s: 10**9, "all_valid"), (lambda s: 1 + (s * 3) % 50, "mid_tile_boundary")],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_sparse_sdpa_fp8_kv(device, S, T, TOPK, kc, nv_fn, nv_id):
    H = 32
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, nv_fn)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM, kv_dtype=ttnn.fp8_e4m3)
    kv_fp8 = kv.to(torch.float8_e4m3fn).to(torch.float32)  # what the device holds after fp8 quantization
    p = pcc(out, golden(q, kv_fp8, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (fp8 kv, S={S},T={T},TOPK={TOPK},kc={kc},{nv_id})"


# ---- fp8 Q: q stored as FP8_E4M3 and tilized to bfp8_b cb_q_in. Q is the QK matmul's srcB; the kernel
#      restores srcB's bf16 format after the QK. Sweeps fp8 q alone and fp8 q + fp8 kv (both srcs bfp8). ----
@run_for_blackhole()
@pytest.mark.parametrize("S,T,TOPK,kc", [(64, 512, 128, 64), (32, 1024, 256, 128)])
@pytest.mark.parametrize("kv_dtype,kv_id", [(ttnn.bfloat16, "kv_bf16"), (ttnn.fp8_e4m3, "kv_fp8")])
def test_sparse_sdpa_fp8_q(device, S, T, TOPK, kc, kv_dtype, kv_id):
    H = 32
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: 1 + (s * 3) % 50)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM, kv_dtype=kv_dtype, q_dtype=ttnn.fp8_e4m3)
    q_fp8 = q.to(torch.float8_e4m3fn).to(torch.float32)  # what the device holds after fp8 quantization
    kv_g = kv.to(torch.float8_e4m3fn).to(torch.float32) if kv_dtype == ttnn.fp8_e4m3 else kv
    p = pcc(out, golden(q_fp8, kv_g, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (fp8 q, {kv_id}, S={S},T={T},TOPK={TOPK},kc={kc})"


# ---- Query sub-blocking: when Sqt = H/32 exceeds dst_size, the compute kernel processes the query
#      tile-rows in DST-sized groups (qsb = largest divisor of Sqt <= dst_size). fp32_dest_acc_en halves
#      dst_size (8 -> 4), forcing multi-group at modest H: H=192 (Sqt=6, qsb=3, 2 groups) and H=160
#      (Sqt=5, qsb=1, 5 groups — the qsb=1 stress path). Without fp32-acc these would be one group. ----
@run_for_blackhole()
@pytest.mark.parametrize("H,groups", [(192, 2), (160, 5)], ids=["h192_2grp", "h160_5grp"])
def test_sparse_sdpa_query_subblock(device, H, groups):
    S, T, TOPK, kc = 64, 512, 128, 32  # k_chunk=32 keeps per-chunk L1 small so the large H fits
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: 1 + (s * 3) % 50)
    out, scale = run_op(q, kv, indices, device, kc, V_DIM, compute_kernel_config=cfg)
    p = pcc(out, golden(q, kv, indices, scale, V_DIM))
    assert p >= 0.99, f"PCC {p:.5f} (H={H}, {groups} query groups, fp32_dest_acc)"


# ---- Determinism: identical inputs must yield BIT-EXACT-identical output across repeated runs. Efficient by
#      design — cheap inputs, NO golden, and the comparison runs ON DEVICE: ttnn.ne -> ttnn.max reduces each
#      iteration's diff to a 1-element marker (accumulated with ttnn.maximum), so only that scalar is pulled to
#      host, not the full output every iteration. Dense multi-chunk exercises the flash accumulation +
#      reciprocal (softmax normalize) path, the determinism-sensitive part; bf16 + fp8. ----
@run_for_blackhole()
@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [(ttnn.bfloat16, ttnn.bfloat16), (ttnn.fp8_e4m3, ttnn.fp8_e4m3)],
    ids=["bf16", "fp8"],
)
def test_sparse_sdpa_determinism(device, q_dtype, kv_dtype):
    H, S, T, TOPK, kc, iters = 32, 128, 512, 256, 64, 10  # dense, 4 chunks/token; S>cores => some 2 tokens/core
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: TOPK)
    q_host = q.to(torch.bfloat16) if q_dtype == ttnn.bfloat16 else q.to(torch.float32)
    kv_host = kv.to(torch.bfloat16) if kv_dtype == ttnn.bfloat16 else kv.to(torch.float32)
    tt_q = to_dev(q_host, device, q_dtype)  # upload ONCE; rerun the cached program on the same input bits
    tt_kv = to_dev(kv_host, device, kv_dtype)
    tt_idx = to_dev(indices.to(torch.int32), device, ttnn.uint32)

    def comparable(o):  # ttnn.ne/max need TILE bf16 (fp8 has no eltwise); both casts are deterministic 1:1 maps
        if o.dtype == ttnn.fp8_e4m3:
            o = ttnn.typecast(o, ttnn.bfloat16)
        return ttnn.to_layout(o, ttnn.TILE_LAYOUT)

    ref, marker = None, None
    kv_format = BF16_KV if kv_dtype == ttnn.bfloat16 else FP8_KV
    for _ in range(iters):
        cur = comparable(
            ttnn.transformer.sparse_sdpa(tt_q, tt_kv, tt_idx, V_DIM, kv_format=kv_format, scale=SCALE, k_chunk_size=kc)
        )
        if ref is None:
            ref = cur
        else:
            m = ttnn.max(ttnn.ne(ref, cur, dtype=ttnn.bfloat16))  # 0 iff bit-exact
            marker = m if marker is None else ttnn.maximum(marker, m)
    mismatch = float(ttnn.to_torch(ttnn.from_device(marker)).max())  # one scalar pulled to host, once
    assert mismatch == 0.0, "sparse_sdpa output is not deterministic across repeated runs"


# ---- Perf check (no golden; full-size golden gather is ~GBs). Device timing via the real-time device program
#      profiler: the op is profiled with profile_realtime_program and its device kernel duration is asserted
#      within +/- SPARSE_PERF_MARGIN of the value measured on a Blackhole p150b. A symmetric band catches
#      regressions AND unexpected speedups. Math utilization is not meaningful for this block-sparse op (the
#      gather/DMA dominates), so we gate on wall-clock device duration. Needs no tracy build. ----
# Observed run-to-run spread is <1%; 5% leaves headroom for board/thermal variance while catching a regression.
SPARSE_PERF_MARGIN = 0.05

# nv (valid keys/token) patterns. Chunk-skip benefit is sparsity-dependent, so sweep it.
_NV = {
    "dense": lambda s, T, K: K,  # all TOPK valid (no skip) -> worst case, proves no regression
    "half": lambda s, T, K: K // 2,
    "causal": lambda s, T, K: min(s + 1, K),  # realistic prefill: position p has p+1 candidates
    "sparse": lambda s, T, K: 256,
    "mixed": lambda s, T, K: 1 + (s * 7) % K,  # earlier arbitrary distribution (for before/after compare)
}


def _scaled_fp8_cache(device, kv):
    """Pack a [1, 1, T, K_DIM] KV into the scaled-FP8 cache (power-of-two scales). Returns the packed cache and the
    intermediate FP8 latent and scales (callers keep them allocated so the DRAM layout of later tensors is stable)."""
    tt_latent, tt_scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
        to_dev(kv[..., :V_DIM].to(torch.bfloat16), device, ttnn.bfloat16), round_scale_to_power_of_two=True
    )
    tt_packed = ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(
        tt_latent, tt_scales, to_dev(kv[..., V_DIM:].to(torch.bfloat16), device, ttnn.bfloat16)
    )
    return tt_packed, tt_latent, tt_scales


def _run_sparse_sdpa_perf(device, H, S, T, TOPK, kc, nv, cache_format):
    nv_fn = _NV[nv]
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: nv_fn(s, T, TOPK))
    if cache_format == "bf16":
        out, _ = run_op(q, kv, indices, device, kc, V_DIM)
    else:
        assert cache_format == "scaled_fp8"
        tt_q = to_dev(q.to(torch.bfloat16), device, ttnn.bfloat16)
        tt_packed, *_ = _scaled_fp8_cache(device, kv)
        tt_idx = to_dev(indices.to(torch.int32), device, ttnn.uint32)
        tt_out = ttnn.transformer.sparse_sdpa(
            tt_q, tt_packed, tt_idx, V_DIM, kv_format=SCALED_FP8_KV, scale=SCALE, k_chunk_size=kc
        )
        out = ttnn.to_torch(tt_out)
    assert tuple(out.shape) == (1, H, S, V_DIM)


@run_for_blackhole()
@pytest.mark.parametrize(
    "S,T,TOPK,kc,nv,expected_ms",
    [
        (640, 56320, 2048, 256, "dense", 3.33),  # production shape (Q[32,640,576], KV[56320,576], idx[640,2048])
        (640, 56320, 2048, 256, "half", 1.78),
        (640, 56320, 2048, 256, "causal", 0.732),
        (640, 56320, 2048, 256, "sparse", 0.576),
        (640, 56320, 2048, 256, "mixed", 1.838),
        (110, 56320, 2048, 256, "dense", 0.576),  # 1 token/core, 8 chunks, real T -> representative DRAM locality
        (8, 56320, 2048, 256, "dense", 0.101),  # 16 cores (split-K) -> low DRAM contention; BW headroom vs floor
    ],
    ids=["prod-dense", "prod-half", "prod-causal", "prod-sparse", "prod-mixed", "zone1tok", "lowcore"],
)
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_sparse_sdpa_perf(device, S, T, TOPK, kc, nv, expected_ms):
    H = 32
    nv_fn = _NV[nv]
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: nv_fn(s, T, TOPK))

    if not ttnn.device.IsProgramRealtimeProfilerActive():
        # This runs only on the IOMMU-pinned sku (the broad non-IOMMU sdpa glob excludes it by marker), so an
        # inactive profiler means it regressed on a sku that should have it -- fail (not skip), matching the
        # sprint / ring-joint perf checks.
        pytest.fail("Real-time profiler must be active for sparse_sdpa perf checks (needs IOMMU)")

    # Profile the op with the real-time device profiler (one dispatch -> one device program record), same as
    # the single-chip SDPA sprint perf check. No golden; correctness is covered by the PCC tests.
    result, perf_record = profile_realtime_program(device, lambda: run_op(q, kv, indices, device, kc, V_DIM))
    out, _ = result
    duration_ms = perf_record["duration_ns"] / 1e6
    lower = expected_ms * (1 - SPARSE_PERF_MARGIN)
    upper = expected_ms * (1 + SPARSE_PERF_MARGIN)
    logger.info(
        f"sparse_sdpa perf S={S} T={T} TOPK={TOPK} kc={kc} nv={nv}: duration={duration_ms:.3f} ms "
        f"(expected {expected_ms:.3f} ms, band [{lower:.3f}, {upper:.3f}])"
    )
    assert tuple(out.shape) == (1, H, S, V_DIM)
    assert lower <= duration_ms <= upper, (
        f"sparse_sdpa {nv} device kernel duration {duration_ms:.3f} ms outside band [{lower:.3f}, {upper:.3f}] ms "
        f"(expected {expected_ms:.3f} ms, margin +/- {SPARSE_PERF_MARGIN * 100:.0f}%)"
    )


@run_for_blackhole()
@pytest.mark.parametrize("H", [32, 64], ids=["deepseek-h32", "glm-h64"])
def test_sparse_sdpa_perf_scaled_fp8_production(device, H):
    """Production DeepSeek and GLM geometries using the scaled mixed-format cache."""
    _run_sparse_sdpa_perf(device, H, 640, 56320, 2048, 256, "dense", "scaled_fp8")


# ---- Report-only perf table: logs device time (median of 5 realtime-profiler samples) and the achieved
#      DRAM bandwidth against peak, for production per-chip shapes (T=56320, TOPK 2048, k_chunk 128, all keys
#      valid), with q and output in L1 as the sparse MLA passes them. cols=8 is the sparse MLA's attention grid
#      beside the sparse KV push (whole tokens at S=160); None is the full grid. Add a pytest.param to profile a
#      new shape. ----
BH_DRAM_PEAK_GBPS = 512.0  # Blackhole p150: 8 GDDR6 channels


def waves(n):
    """S = n full waves (one query row per core each), so wave points follow the grid."""
    return lambda cores: n * cores


@run_for_blackhole()
@pytest.mark.parametrize(
    "H,S,kv_format,cols",
    [
        # GLM-5.3: 5k chunk over 32 chips -> 160 rows/chip, 64 heads after the head->seq reshard.
        # 160 = one full wave + a 40-core tail on 120 cores; the next two isolate the tail and the wave.
        pytest.param(64, 160, SCALED_FP8_KV, None, id="glm53"),
        pytest.param(64, 160, SCALED_FP8_KV, 8, id="glm53-8cols"),
        pytest.param(64, 40, SCALED_FP8_KV, None, id="glm53-s40"),
        pytest.param(64, waves(1), SCALED_FP8_KV, None, id="glm53-s1wave"),
        # Kimi K3.1: same chunk and mesh as GLM-5.3, 96 heads
        pytest.param(96, 160, SCALED_FP8_KV, None, id="k31"),
        pytest.param(96, 160, SCALED_FP8_KV, 8, id="k31-8cols"),
        pytest.param(96, waves(1), SCALED_FP8_KV, None, id="k31-s1wave"),
        # ~5.3 rows/core: DRAM-bound; then 5 full waves, no tail
        pytest.param(64, 640, SCALED_FP8_KV, None, id="s640-h64"),
        pytest.param(64, waves(5), SCALED_FP8_KV, None, id="s600-h64"),
        # BF16 KV: no in-op dequant, wider 1152 B rows
        pytest.param(64, 160, BF16_KV, None, id="bf16-s160"),
    ],
)
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_sparse_sdpa_perf_table(device, request, H, S, kv_format, cols):
    T, TOPK, kc, nv = 56320, 2048, 128, "dense"
    case = request.node.callspec.id
    fmt = "bf16" if kv_format == BF16_KV else "scaled_fp8"
    grid = device.compute_with_storage_grid_size()
    cols = grid.x if cols is None else cols
    sub_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, grid.y - 1))])
    cores = cols * grid.y
    if callable(S):
        S = S(cores)

    nv_fn = _NV[nv]
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: nv_fn(s, T, TOPK))
    tt_q = to_dev(q.to(torch.bfloat16), device, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
    if kv_format == BF16_KV:
        tt_kv = to_dev(kv.to(torch.bfloat16), device, ttnn.bfloat16)
        kv_elem_bytes = 2
    else:
        tt_kv, *keep_alive = _scaled_fp8_cache(device, kv)
        kv_elem_bytes = 1
    tt_idx = to_dev(indices.to(torch.int32), device, ttnn.uint32)
    n_valid = sum(max(1, min(TOPK, nv_fn(s, T, TOPK))) for s in range(S))

    def run():
        return ttnn.transformer.sparse_sdpa(
            tt_q,
            tt_kv,
            tt_idx,
            V_DIM,
            kv_format=kv_format,
            scale=SCALE,
            k_chunk_size=kc,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            sub_core_grids=sub_grid,
            # The table's scaled cache has power-of-two scales, as the sparse MLA's.
            kv_scales_power_of_two=kv_format == SCALED_FP8_KV,
        )

    def run_and_free():
        # The L1 output is freed before the next run, so every run sees the same free L1 (and so the same plan).
        out = run()
        shape = tuple(out.shape)
        ttnn.deallocate(out)
        return shape

    out_shape = run_and_free()  # compile + warm up
    ttnn.synchronize_device(device)

    # Each query row gathers its own valid rows (shared across heads), each a whole page padded to the 64 B DRAM
    # alignment.
    row_bytes = -(-tt_kv.shape[-1] * kv_elem_bytes // 64) * 64
    kv_bytes = n_valid * row_bytes
    other_bytes = S * TOPK * 4  # indices (q and out are in L1)
    total_bytes = kv_bytes + other_bytes
    msg = (
        f"[{case}] sparse_sdpa {fmt} H={H} S={S} T={T} TOPK={TOPK} kc={kc} nv={nv} cores={cores} "
        f"({cols}x{grid.y}) rows/core={S / cores:.2f} (max {-(-S // cores)}): row={row_bytes} B, "
        f"total {total_bytes / 2**20:.1f} MiB, DRAM-roofline {total_bytes / BH_DRAM_PEAK_GBPS / 1e3:.1f} us"
    )
    if ttnn.device.IsProgramRealtimeProfilerActive():
        durations = [profile_realtime_program(device, run_and_free)[1]["duration_ns"] for _ in range(5)]
        dur_ns = statistics.median(durations)
        gbps = total_bytes / dur_ns
        msg += (
            f" | device {dur_ns / 1e3:.1f} us (min {min(durations) / 1e3:.1f}), {gbps:.0f} GB/s = "
            f"{100 * gbps / BH_DRAM_PEAK_GBPS:.0f}% of peak"
        )
    else:
        for _ in range(3):  # no realtime profiler: a few runs for a Tracy device profile instead
            run_and_free()
        ttnn.synchronize_device(device)
    logger.info(msg)
    assert out_shape == (1, H, S, V_DIM)


@run_for_blackhole()
@skip_with_watcher("Watcher perturbs host dispatch timing.")
def test_sparse_sdpa_indexed_cache_hit_host_dispatch_is_cheap(device):
    """The indexed cache hit must patch runtime args in place, not re-run create_descriptor. A rebuild-on-hit
    stays one cache entry (invisible to entry-count asserts) yet its host cost scales with the full compute grid
    and is paid on every indexed-decode dispatch. Host enqueue time is the only signal, so assert min-of-N stays
    an order of magnitude below the >1ms a full-descriptor rebuild costs on the production grid."""
    import time

    H, S, T, TOPK, kc, B = 32, 64, 256, 64, 32, 8
    device.clear_program_cache()
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, H, S, K_DIM, generator=gen, dtype=torch.float32)
    kv_full = torch.randn(B, 1, T, K_DIM, generator=gen, dtype=torch.float32)
    indices = torch.stack([torch.randperm(T, generator=gen)[:TOPK] for _ in range(S)]).reshape(1, 1, S, TOPK)
    tt_q = to_dev(q.to(torch.bfloat16), device, ttnn.bfloat16)
    tt_kv = to_dev(kv_full.to(torch.bfloat16), device, ttnn.bfloat16)
    tt_idx = to_dev(indices.to(torch.int32), device, ttnn.uint32)

    def hit(cb):
        return ttnn.transformer.sparse_sdpa(
            tt_q,
            tt_kv,
            tt_idx,
            V_DIM,
            kv_format=BF16_KV,
            k_chunk_size=kc,
            cache_batch_idx=cb,
        )

    hit(0)  # warm: cache miss / compile
    entries = device.num_program_cache_entries()
    samples = []
    for i in range(200):
        t0 = time.perf_counter_ns()
        hit(i % B)  # vary the slot so the override actually re-applies kv_batch_page_offset
        samples.append(time.perf_counter_ns() - t0)
    ttnn.synchronize_device(device)
    assert device.num_program_cache_entries() == entries, "timed calls must be pure cache hits"
    min_us = min(samples) / 1000.0
    logger.info(f"sparse_sdpa indexed cache-hit host dispatch: min={min_us:.1f}us over {len(samples)} hits")
    assert min_us < 1000.0, (
        f"indexed cache-hit host dispatch {min_us:.0f}us: override_runtime_arguments is rebuilding the full "
        f"descriptor on every hit instead of patching the runtime-arg slots in place"
    )


def _attention_sink_op(device, H, S, TOPK, dim, kc):
    q, kv, indices, sink, scale = make_attention_sink_inputs(H, S, TOPK, dim)
    tt_q = to_dev(q, device, ttnn.bfloat16)
    tt_kv = to_dev(kv, device, ttnn.bfloat16)
    tt_idx = to_dev(indices.to(torch.int32), device, ttnn.uint32)
    tt_sink = to_dev(sink, device, ttnn.bfloat16)

    def run():
        return ttnn.transformer.sparse_sdpa(
            tt_q,
            tt_kv,
            tt_idx,
            dim,
            kv_format=BF16_KV,
            scale=scale,
            k_chunk_size=kc,
            attention_sink=tt_sink,
        )

    return run


@run_for_blackhole()
@pytest.mark.parametrize("H,S,TOPK,dim,kc", ATTENTION_SINK_SHAPES)
def test_sparse_sdpa_attention_sink_determinism(device, H, S, TOPK, dim, kc):
    run = _attention_sink_op(device, H, S, TOPK, dim, kc)
    reference = ttnn.to_torch(run())
    assert torch.isfinite(reference).all()
    entries = device.num_program_cache_entries()
    # Compare BF16 storage bits, including signed zero, across ten cache-hit executions.
    for iteration in range(10):
        actual = ttnn.to_torch(run())
        assert torch.equal(
            reference.view(torch.int16), actual.view(torch.int16)
        ), f"Attention sink output changed on repeat {iteration + 1}"
    assert device.num_program_cache_entries() == entries, "Repeated sink calls must reuse the cached program"


# Blackhole BF16 baselines measured 2026-09-12: median of five warmed device executions. Re-measured 2026-11-25 after
# the one-block Q/output staging (median of three runs' values on one Galaxy chip).
# Keys are (H, S, TOPK, dim, kc), matching ATTENTION_SINK_SHAPES.
_ATTENTION_SINK_EXPECTED_MS = {
    (128, 4, 128, 64, 32): 0.029771,
    (64, 640, 640, 512, 128): 1.204539,
    (128, 640, 1152, 512, 128): 2.354705,
}


@run_for_blackhole()
@pytest.mark.parametrize("H,S,TOPK,dim,kc", ATTENTION_SINK_SHAPES)
@pytest.mark.requires_host_iommu
@skip_with_llk_assert("No need to verify LLK asserts for performance tests.")
@skip_with_watcher("Watcher perturbs kernel timing; perf checks are not meaningful with it enabled.")
def test_sparse_sdpa_attention_sink_perf(device, H, S, TOPK, dim, kc):
    if not ttnn.device.IsProgramRealtimeProfilerActive():
        pytest.fail("Real-time profiler must be active for attention sink perf checks (needs IOMMU)")
    run = _attention_sink_op(device, H, S, TOPK, dim, kc)
    run()  # Compile and warm the program cache before measuring device execution.
    ttnn.synchronize_device(device)
    entries = device.num_program_cache_entries()
    samples = []
    for _ in range(5):
        out, record = profile_realtime_program(device, run)
        assert tuple(out.shape) == (1, H, S, dim)
        samples.append(record["duration_ns"] / 1e6)
    assert device.num_program_cache_entries() == entries
    duration_ms = statistics.median(samples)
    logger.info(f"Attention sink H={H} S={S} TOPK={TOPK} dim={dim} kc={kc}: {duration_ms:.6f} ms; {samples=}")
    expected_ms = _ATTENTION_SINK_EXPECTED_MS[H, S, TOPK, dim, kc]
    lower = expected_ms * (1 - SPARSE_PERF_MARGIN)
    upper = expected_ms * (1 + SPARSE_PERF_MARGIN)
    assert lower <= duration_ms <= upper, (
        f"Attention sink device duration {duration_ms:.6f} ms outside band [{lower:.6f}, {upper:.6f}] ms "
        f"(expected {expected_ms:.6f} ms, margin +/- {SPARSE_PERF_MARGIN * 100:.0f}%)"
    )
