# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Single-chip (SP=1) unit test suite for unified Sol-Attn (`ttnn.transformer.sol_sdpa`) on Blackhole.

Verifies numerical parity against the fp64 PyTorch reference of NVIDIA Sol-Attn Algorithm 1
(`sol_attn_algorithm1_ref`) across:
- bf16 / HiFi2 (D in {64, 96, 128}, seq_len in {256, 1024, 2048}, tau in {-1e4, 1.0, 50.0})
- bf16 Q + bfloat8_b K/V / LoFi
- keep-all (tau=-1e4) vs dense `ttnn.transformer.scaled_dot_product_attention` (including ragged logical_n)
- exact (Eq. 5) vs diag (Eq. 15) threshold estimators
- ragged tails (mid-tile, mid-block, multi-padding-block)
- contiguous sinks, gapped sink_ranges, dense_prefix_queries, and device exact_block_mask
- zero exact blocks (approx-only path, verifying zero hang/deadlock)
- runtime dynamic length (`logical_n_tensor`) and trace capture/replay (`ttnn.begin_trace_capture`)
- call-to-call bit determinism and `density_stats` reporting
- optional direct checks on `ttnn.transformer.sol_pool` and `ttnn.transformer.sol_threshold` when exposed.
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from tests.nightly.blackhole.sdpa.sol_attn_reference import (
    _pad32,
    make_coherent_qkv,
    make_structured_qkv,
    pcc_and_rel_rmse,
    sol_attn_algorithm1_ref,
)

BLOCK_SIZE = 64
HIFI2_MIN_PCC = 0.9999
HIFI2_MAX_REL_RMSE = 0.01
LOFI_MIN_PCC = 0.998
LOFI_MAX_REL_RMSE = 0.05
KEEP_ALL_DENSE_MIN_PCC = 0.999
TRACE_REGION_SIZE = 64 * 1024 * 1024


def _make_program_config(device, seq_len: int, *, lofi: bool = False):
    grid = device.compute_with_storage_grid_size()
    k_chunk = min(256, max(BLOCK_SIZE, (seq_len // BLOCK_SIZE) * BLOCK_SIZE))
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        q_chunk_size=BLOCK_SIZE,
        k_chunk_size=k_chunk,
        exp_approx_mode=lofi,
        matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
    )


def _make_compute_config(device, *, lofi: bool = False):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2,
        math_approx_mode=lofi,
        fp32_dest_acc_en=not lofi,
        packer_l1_acc=False,
    )


def _upload_tile(x: torch.Tensor, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _make_length_tensor(logical_n: int, device=None) -> ttnn.Tensor:
    """Create ``[1, 1, 1, 1]`` uint32 ROW_MAJOR logical_n_tensor (host when ``device=None``)."""
    t = torch.tensor([int(logical_n)], dtype=torch.int64).reshape(1, 1, 1, 1)
    kwargs = {"memory_config": ttnn.DRAM_MEMORY_CONFIG} if device is not None else {}
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, **kwargs)


def _make_exact_block_mask_tensor(mask_1d: torch.Tensor, nb_pad: int, device) -> ttnn.Tensor:
    """Upload ``[1, 1, 1, nb_pad]`` uint32 ROW_MAJOR exact_block_mask tensor to DRAM."""
    padded = torch.zeros((nb_pad,), dtype=torch.int64)
    padded[: mask_1d.numel()] = mask_1d.to(torch.int64)
    return ttnn.from_torch(
        padded.reshape(1, 1, 1, nb_pad),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _make_density_stats_tensor(device) -> ttnn.Tensor:
    """Allocate per-core ``[1, 1, num_cores, 2]`` uint32 ROW_MAJOR DRAM tensor holding ``(kept_cells, total_cells)``."""
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    return ttnn.from_torch(
        torch.zeros((1, 1, num_cores, 2), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _call_sol_sdpa(
    device,
    tt_q: ttnn.Tensor,
    tt_k: ttnn.Tensor,
    tt_v: ttnn.Tensor,
    *,
    seq_len: int,
    head_dim: int,
    tau: float = 1.0,
    thresh_type: str = "diag",
    scale: float | None = None,
    logical_n: int | None = None,
    logical_n_tensor: ttnn.Tensor | None = None,
    band: int = 1,
    sink_tokens: int = 0,
    sink_ranges=None,
    dense_prefix_queries: bool = False,
    exact_block_mask: ttnn.Tensor | None = None,
    lofi: bool = False,
    density_stats: ttnn.Tensor | None = None,
) -> ttnn.Tensor:
    return ttnn.transformer.sol_sdpa(
        tt_q,
        tt_k,
        tt_v,
        tau=tau,
        thresh_type=thresh_type,
        scale=(head_dim**-0.5) if scale is None else scale,
        logical_n=seq_len if logical_n is None else logical_n,
        logical_n_tensor=logical_n_tensor,
        band=band,
        sink_tokens=sink_tokens,
        sink_ranges=sink_ranges,
        dense_prefix_queries=dense_prefix_queries,
        exact_block_mask=exact_block_mask,
        block_size=BLOCK_SIZE,
        program_config=_make_program_config(device, seq_len, lofi=lofi),
        compute_kernel_config=_make_compute_config(device, lofi=lofi),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        density_stats=density_stats,
    )


def _assert_accuracy(
    tag: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    min_pcc: float,
    max_rel_rmse: float,
) -> tuple[float, float]:
    assert torch.isfinite(actual).all(), f"[{tag}] non-finite values in device output"
    pcc, rel_rmse = pcc_and_rel_rmse(actual, expected)
    logger.info(f"[{tag}] PCC={pcc:.6f} (min {min_pcc}), RMSE/std={rel_rmse:.6f} (max {max_rel_rmse})")
    assert pcc >= min_pcc, f"[{tag}] PCC {pcc:.6f} < {min_pcc}"
    assert rel_rmse <= max_rel_rmse, f"[{tag}] RMSE/std {rel_rmse:.6f} > {max_rel_rmse}"
    return pcc, rel_rmse


@run_for_blackhole()
@pytest.mark.parametrize("D", [64, 96, 128])
@pytest.mark.parametrize("seq_len", [256, 1024, 2048])
@pytest.mark.parametrize("tau", [-1e4, 1.0, 50.0], ids=["keep_all", "tau1", "approx_band"])
def test_sol_sdpa_bf16_hifi2(device, D, seq_len, tau):
    """bf16 / HiFi2 single-chip Sol-Attn vs fp64 Algorithm 1 reference across D, seq_len, and tau."""
    H = 4
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=100 + D + seq_len))
    ref = sol_attn_algorithm1_ref(q, k, v, tau=tau, thresh_type="diag", ring_size=1, block_size=BLOCK_SIZE, band=1)

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_out = _call_sol_sdpa(device, tt_q, tt_k, tt_v, seq_len=seq_len, head_dim=D, tau=tau, thresh_type="diag", band=1)
    out = ttnn.to_torch(tt_out).float()[:, :, :seq_len, :]

    _assert_accuracy(
        f"sol_sdpa bf16/HiFi2 D={D} S={seq_len} tau={tau} rho={ref['density']:.3f}",
        out,
        ref["output"][:, :, :seq_len, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


@run_for_blackhole()
@pytest.mark.parametrize("tau", [-1e4, 1.0], ids=["keep_all", "tau1"])
def test_sol_sdpa_dynamic_queue(device, tau):
    """bf16 shape with >= 8 Q blocks per core, so the single-chip dynamic work queue is used: accuracy on a subset
    of heads vs the fp64 reference, and bitwise-identical output across runs (each Q block is computed by exactly
    one core whatever order the teams claim items in)."""
    H, seq_len, D = 16, 4096, 128
    heads = [0, 9, 15]
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=404))
    ref = sol_attn_algorithm1_ref(
        q, k, v, tau=tau, thresh_type="diag", ring_size=1, block_size=BLOCK_SIZE, band=1, heads=heads
    )

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    outs = []
    for _ in range(3):
        tt_out = _call_sol_sdpa(device, tt_q, tt_k, tt_v, seq_len=seq_len, head_dim=D, tau=tau, band=1)
        outs.append(ttnn.to_torch(tt_out).float()[:, :, :seq_len, :])
        ttnn.deallocate(tt_out)
    for i in (1, 2):
        assert torch.equal(outs[0], outs[i]), f"run {i} differs from run 0"

    _assert_accuracy(
        f"sol_sdpa dyn-queue bf16/HiFi2 H={H} S={seq_len} tau={tau} rho={ref['density']:.3f}",
        outs[0][:, heads],
        ref["output"][:, heads, :seq_len, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


@run_for_blackhole()
@pytest.mark.parametrize("tau", [-1e4, 1.0, 50.0], ids=["keep_all", "tau1", "approx_band"])
def test_sol_sdpa_bf8_lofi(device, tau):
    """Low-precision bf16 Q + bfloat8_b K/V with LoFi matmuls vs fp64 Algorithm 1 reference."""
    H, seq_len, D = 4, 1024, 128
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=201))
    ref = sol_attn_algorithm1_ref(q, k, v, tau=tau, thresh_type="diag", ring_size=1, block_size=BLOCK_SIZE, band=1)

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat8_b)
    tt_v = _upload_tile(v, device, ttnn.bfloat8_b)
    tt_out = _call_sol_sdpa(
        device,
        tt_q,
        tt_k,
        tt_v,
        seq_len=seq_len,
        head_dim=D,
        tau=tau,
        thresh_type="diag",
        band=1,
        lofi=True,
    )
    out = ttnn.to_torch(tt_out).float()[:, :, :seq_len, :]

    _assert_accuracy(
        f"sol_sdpa bf8/LoFi D={D} S={seq_len} tau={tau} rho={ref['density']:.3f}",
        out,
        ref["output"][:, :, :seq_len, :],
        min_pcc=LOFI_MIN_PCC,
        max_rel_rmse=LOFI_MAX_REL_RMSE,
    )


@run_for_blackhole()
def test_sol_sdpa_keep_all_vs_dense(device):
    """Keep-all (tau=-1e4) with ragged logical_n=1000 matches dense ttnn.transformer.scaled_dot_product_attention."""
    H, seq_len, logical_n, D = 4, 1024, 1000, 128
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=301))

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_sol = _call_sol_sdpa(
        device,
        tt_q,
        tt_k,
        tt_v,
        seq_len=seq_len,
        head_dim=D,
        tau=-1e4,
        logical_n=logical_n,
        band=1,
    )
    sol_out = ttnn.to_torch(tt_sol).float()[:, :, :logical_n, :]

    # Dense SDPA on the real [0, logical_n) slice (padded internally by TTNN).
    tt_q_real = ttnn.from_torch(
        q[:, :, :logical_n, :].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0
    )
    tt_k_real = ttnn.from_torch(
        k[:, :, :logical_n, :].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0
    )
    tt_v_real = ttnn.from_torch(
        v[:, :, :logical_n, :].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, pad_value=0.0
    )
    grid = device.compute_with_storage_grid_size()
    dense_prog = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        q_chunk_size=128,
        k_chunk_size=256,
        exp_approx_mode=False,
    )
    tt_dense = ttnn.transformer.scaled_dot_product_attention(
        tt_q_real,
        tt_k_real,
        tt_v_real,
        is_causal=False,
        scale=D**-0.5,
        program_config=dense_prog,
        compute_kernel_config=_make_compute_config(device, lofi=False),
    )
    dense_out = ttnn.to_torch(tt_dense).float()[:, :, :logical_n, :]

    pcc_dense, rel_rmse_dense = pcc_and_rel_rmse(sol_out, dense_out)
    logger.info(f"[keep_all vs dense] logical_n={logical_n}: PCC={pcc_dense:.6f}, RMSE/std={rel_rmse_dense:.6f}")
    assert torch.isfinite(sol_out).all()
    assert pcc_dense >= KEEP_ALL_DENSE_MIN_PCC, f"keep_all vs dense PCC {pcc_dense:.6f} < {KEEP_ALL_DENSE_MIN_PCC}"

    # Also confirm parity with fp64 Algorithm 1 reference.
    ref = sol_attn_algorithm1_ref(q, k, v, tau=-1e4, logical_n=logical_n, ring_size=1, block_size=BLOCK_SIZE)
    _assert_accuracy(
        "keep_all vs Algorithm 1 ref",
        sol_out,
        ref["output"][:, :, :logical_n, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


@run_for_blackhole()
@pytest.mark.parametrize("D", [64, 128])
def test_sol_sdpa_exact_threshold(device, D):
    """Full D x D covariance threshold estimator (`thresh_type='exact'`, Eq. 5) vs Algorithm 1 reference."""
    H, seq_len = 4, 1024
    q, k, v = (x.bfloat16().float() for x in make_structured_qkv(H, seq_len, D, seed=401 + D))
    ref = sol_attn_algorithm1_ref(q, k, v, tau=1.0, thresh_type="exact", ring_size=1, block_size=BLOCK_SIZE, band=1)

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_out = _call_sol_sdpa(
        device, tt_q, tt_k, tt_v, seq_len=seq_len, head_dim=D, tau=1.0, thresh_type="exact", band=1
    )
    out = ttnn.to_torch(tt_out).float()[:, :, :seq_len, :]

    _assert_accuracy(
        f"sol_sdpa exact threshold D={D} rho={ref['density']:.3f}",
        out,
        ref["output"][:, :, :seq_len, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


@run_for_blackhole()
@pytest.mark.parametrize(
    "logical_n",
    [1000, 992, 700],
    ids=["mid_tile_1000", "mid_block_992", "multi_pad_block_700"],
)
def test_sol_sdpa_ragged_tails(device, logical_n):
    """Ragged logical_n tails: mid-tile (1000), mid-block (992), and multiple padding blocks (700)."""
    H, seq_len, D = 4, 1024, 128
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=501 + logical_n))
    ref = sol_attn_algorithm1_ref(
        q, k, v, tau=1.0, thresh_type="diag", logical_n=logical_n, ring_size=1, block_size=BLOCK_SIZE, band=1
    )

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_out = _call_sol_sdpa(
        device,
        tt_q,
        tt_k,
        tt_v,
        seq_len=seq_len,
        head_dim=D,
        tau=1.0,
        logical_n=logical_n,
        band=1,
    )
    out = ttnn.to_torch(tt_out).float()[:, :, :logical_n, :]

    _assert_accuracy(
        f"sol_sdpa ragged logical_n={logical_n} rho={ref['density']:.3f}",
        out,
        ref["output"][:, :, :logical_n, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


@run_for_blackhole()
@pytest.mark.parametrize("dense_prefix_queries", [False, True], ids=["sparse_prefix_q", "dense_prefix_q"])
@pytest.mark.parametrize(
    "mode",
    ["contiguous_sink", "gapped_sink_ranges", "exact_block_mask"],
)
def test_sol_sdpa_sinks_and_exact_mask(device, mode, dense_prefix_queries):
    """Contiguous sink_tokens, gapped sink_ranges, dense_prefix_queries, and device exact_block_mask."""
    H, seq_len, D = 4, 1024, 128
    nb = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    nb_pad = _pad32(nb)
    q, k, v = (x.bfloat16().float() for x in make_structured_qkv(H, seq_len, D, seed=601))

    sink_tokens = 192 if mode == "contiguous_sink" else 0
    sink_ranges = [(0, 128), (512, 640)] if mode == "gapped_sink_ranges" else None
    ebm_host = None
    ebm_dev = None
    if mode == "exact_block_mask":
        ebm_host = torch.zeros((nb,), dtype=torch.bool)
        ebm_host[[0, 5, 11]] = True
        ebm_dev = _make_exact_block_mask_tensor(ebm_host, nb_pad, device)

    ref = sol_attn_algorithm1_ref(
        q,
        k,
        v,
        tau=1.0,
        thresh_type="diag",
        ring_size=1,
        block_size=BLOCK_SIZE,
        band=1,
        sink_tokens=sink_tokens,
        sink_ranges=sink_ranges,
        dense_prefix_queries=dense_prefix_queries,
        exact_block_mask=ebm_host,
    )

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_out = _call_sol_sdpa(
        device,
        tt_q,
        tt_k,
        tt_v,
        seq_len=seq_len,
        head_dim=D,
        tau=1.0,
        band=1,
        sink_tokens=sink_tokens,
        sink_ranges=sink_ranges,
        dense_prefix_queries=dense_prefix_queries,
        exact_block_mask=ebm_dev,
    )
    out = ttnn.to_torch(tt_out).float()[:, :, :seq_len, :]

    _assert_accuracy(
        f"sol_sdpa {mode} dense_prefix_q={dense_prefix_queries} rho={ref['density']:.3f}",
        out,
        ref["output"][:, :, :seq_len, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


def _make_rising_logit_qkv(H: int, seq_len: int, D: int, *, rise: float, seed: int):
    """Coherent Q/K/V plus a shared direction whose key weight steps up at seq_len / 2, so the scaled scores of later
    key blocks exceed the running max of earlier ones by about ``rise`` (natural-log units) per query row; the first
    64 keys get a fixed sink-like offset. Real MiniMax-H3 attention (QK-norm, sinks) has this kind of growing, peaky
    logits; the plain coherent inputs never raise the running max by more than a few units."""
    q, k, v = make_coherent_qkv(H, seq_len, D, seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    u = torch.randn(1, H, 1, D, generator=gen)
    u = u / u.norm(dim=-1, keepdim=True)
    scale = D**-0.5
    c = 4.0
    # Step (not ramp): the exact batch that crosses seq_len / 2 sees its max jump by ``rise`` over the running max.
    step = (torch.arange(seq_len) >= seq_len // 2).float().reshape(1, 1, seq_len, 1)
    g = (rise / (scale * c)) * step
    g[:, :, :64, :] = 6.0 / (scale * c)  # sink-like early keys with a moderate score
    q = q + c * u
    k = k + g * u
    return q, k, v


@run_for_blackhole()
@pytest.mark.parametrize("rise", [8.0, 96.0], ids=["rise8", "rise96"])
@pytest.mark.parametrize("tau", [-1e4, 1.0], ids=["keep_all", "tau1"])
def test_sol_sdpa_rising_logits(device, rise, tau):
    """Lossless accuracy when later exact key blocks raise the row max by far more than the lazy-rescale threshold
    (16 ln2): every exact path must rescale, none may keep the old max. A path that keeps the old max overflows
    exp(S - m_old) once the jump passes ~88 (fp32 exponent range): PCC ~0.5 at rise=96. Logits that large also cost
    the rescaling path HiFi2 / bf16-P precision (PCC 0.9984, RMSE/std 0.057 at rise=96 with the fused path compiled
    out), so rise=96 uses a looser bar that still separates the two."""
    min_pcc, max_rmse = (HIFI2_MIN_PCC, HIFI2_MAX_REL_RMSE) if rise <= 8.0 else (0.995, 0.1)
    H, seq_len, D = 4, 2048, 128
    q, k, v = (x.bfloat16().float() for x in _make_rising_logit_qkv(H, seq_len, D, rise=rise, seed=907))
    ref = sol_attn_algorithm1_ref(q, k, v, tau=tau, thresh_type="diag", ring_size=1, block_size=BLOCK_SIZE, band=1)

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_out = _call_sol_sdpa(device, tt_q, tt_k, tt_v, seq_len=seq_len, head_dim=D, tau=tau, thresh_type="diag", band=1)
    out = ttnn.to_torch(tt_out).float()[:, :, :seq_len, :]

    _assert_accuracy(
        f"sol_sdpa rising logits rise={rise} tau={tau} rho={ref['density']:.3f}",
        out,
        ref["output"][:, :, :seq_len, :],
        min_pcc=min_pcc,
        max_rel_rmse=max_rmse,
    )


@run_for_blackhole()
def test_sol_sdpa_zero_exact_blocks(device):
    """Zero exact blocks anywhere (tau=50.0, band=-1, sink_tokens=0): approx-only path, no hang or NaN."""
    H, seq_len, D = 4, 1024, 128
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=701))
    ref = sol_attn_algorithm1_ref(
        q,
        k,
        v,
        tau=50.0,
        thresh_type="diag",
        ring_size=1,
        block_size=BLOCK_SIZE,
        band=-1,
        sink_tokens=0,
    )
    assert ref["density"] == 0.0, f"Expected 0 exact blocks, got density={ref['density']}"

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_out = _call_sol_sdpa(
        device,
        tt_q,
        tt_k,
        tt_v,
        seq_len=seq_len,
        head_dim=D,
        tau=50.0,
        band=-1,
        sink_tokens=0,
    )
    out = ttnn.to_torch(tt_out).float()[:, :, :seq_len, :]

    _assert_accuracy(
        "sol_sdpa zero_exact_blocks",
        out,
        ref["output"][:, :, :seq_len, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )


@run_for_blackhole()
@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION_SIZE}], indirect=True)
def test_sol_sdpa_dynamic_length_and_trace(device):
    """Dynamic logical_n_tensor updated on device between trace replays (1024 -> 700 -> 850)."""
    H, seq_len, D = 4, 1024, 128
    lengths = [1024, 700, 850]
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=801))

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    t_len = _make_length_tensor(lengths[0], device=device)

    def run_op():
        return _call_sol_sdpa(
            device,
            tt_q,
            tt_k,
            tt_v,
            seq_len=seq_len,
            head_dim=D,
            tau=1.0,
            logical_n=seq_len,
            logical_n_tensor=t_len,
            band=1,
        )

    # Compile & cache before trace capture.
    warm = run_op()
    ttnn.deallocate(warm)
    ttnn.synchronize_device(device)

    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    tt_out = run_op()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.synchronize_device(device)

    try:
        for n in lengths:
            ttnn.copy_host_to_device_tensor(_make_length_tensor(n, device=None), t_len)
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            got = ttnn.to_torch(tt_out).float()[:, :, :n, :]
            ref = sol_attn_algorithm1_ref(
                q, k, v, tau=1.0, thresh_type="diag", logical_n=n, ring_size=1, block_size=BLOCK_SIZE, band=1
            )
            _assert_accuracy(
                f"sol_sdpa trace replay logical_n={n} rho={ref['density']:.3f}",
                got,
                ref["output"][:, :, :n, :],
                min_pcc=HIFI2_MIN_PCC,
                max_rel_rmse=HIFI2_MAX_REL_RMSE,
            )
    finally:
        ttnn.release_trace(device, trace_id)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(t_len)


@run_for_blackhole()
def test_sol_sdpa_determinism_and_density(device):
    """Bitwise determinism across repeated calls and density_stats agreement with Algorithm 1 reference."""
    H, seq_len, D = 4, 1024, 128
    nb = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    nb_pad = _pad32(nb)
    q, k, v = (x.bfloat16().float() for x in make_structured_qkv(H, seq_len, D, seed=901))
    ref = sol_attn_algorithm1_ref(q, k, v, tau=1.0, thresh_type="diag", ring_size=1, block_size=BLOCK_SIZE, band=1)

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    t_stats = _make_density_stats_tensor(device)

    tt_out_1 = _call_sol_sdpa(
        device, tt_q, tt_k, tt_v, seq_len=seq_len, head_dim=D, tau=1.0, band=1, density_stats=t_stats
    )
    out_1 = ttnn.to_torch(tt_out_1).float()[:, :, :seq_len, :]
    stats_1 = ttnn.to_torch(t_stats).to(torch.int64)

    tt_out_2 = _call_sol_sdpa(
        device, tt_q, tt_k, tt_v, seq_len=seq_len, head_dim=D, tau=1.0, band=1, density_stats=t_stats
    )
    out_2 = ttnn.to_torch(tt_out_2).float()[:, :, :seq_len, :]

    assert torch.equal(out_1, out_2), f"Non-deterministic output: max |diff|={(out_1 - out_2).abs().max().item():.3e}"
    _assert_accuracy(
        f"sol_sdpa determinism rho={ref['density']:.3f}",
        out_1,
        ref["output"][:, :, :seq_len, :],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )

    measured_exact = stats_1[0, 0, :, 0].sum().item()
    measured_total = stats_1[0, 0, :, 1].sum().item()
    assert measured_total == H * nb * nb, f"Expected total_cells={H * nb * nb}, got {measured_total}"
    measured_density = measured_exact / float(measured_total)
    logger.info(f"[sol_sdpa density] device={measured_density:.4f}, ref={ref['density']:.4f}")
    assert abs(measured_density - ref["density"]) <= 0.02, (
        f"density_stats mismatch: device={measured_density:.4f} vs ref={ref['density']:.4f}"
    )


@run_for_blackhole()
@pytest.mark.parametrize("D", [64, 96, 128])
def test_sol_pool_direct(device, D):
    """Direct check of `ttnn.transformer.sol_pool` (if exposed) against fp64 block pooling."""
    if not hasattr(ttnn.transformer, "sol_pool"):
        pytest.skip("ttnn.transformer.sol_pool is not exposed as a standalone Python op")

    H, seq_len, logical_n = 4, 1024, 1000
    nb = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    q, k, v = (x.bfloat16().float() for x in make_coherent_qkv(H, seq_len, D, seed=1001 + D))
    ref = sol_attn_algorithm1_ref(q, k, v, logical_n=logical_n, ring_size=1, block_size=BLOCK_SIZE)

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_q_bar, tt_kc, tt_vc = ttnn.transformer.sol_pool(
        tt_q, tt_k, tt_v, logical_n=logical_n, block_size=BLOCK_SIZE
    )

    for name, tt_t, ref_t in [("q_bar", tt_q_bar, ref["q_bar"]), ("kc", tt_kc, ref["kc"]), ("vc", tt_vc, ref["vc"])]:
        got = ttnn.to_torch(tt_t).float()[:, :, :nb, :]
        _assert_accuracy(
            f"sol_pool {name} D={D}",
            got,
            ref_t[:, :, :nb, :],
            min_pcc=HIFI2_MIN_PCC,
            max_rel_rmse=HIFI2_MAX_REL_RMSE,
        )


@run_for_blackhole()
@pytest.mark.parametrize("thresh_type", ["diag", "exact"])
def test_sol_threshold_direct(device, thresh_type):
    """Direct check of `ttnn.transformer.sol_threshold` (if exposed) against fp64 thresholds."""
    if not hasattr(ttnn.transformer, "sol_threshold") or not hasattr(ttnn.transformer, "sol_pool"):
        pytest.skip("ttnn.transformer.sol_threshold / sol_pool not exposed as standalone Python ops")

    H, seq_len, logical_n, D = 4, 1024, 1000, 128
    nb = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    scale = D**-0.5
    q, k, v = (x.bfloat16().float() for x in make_structured_qkv(H, seq_len, D, seed=1101))
    ref = sol_attn_algorithm1_ref(
        q, k, v, tau=1.0, thresh_type=thresh_type, scale=scale, logical_n=logical_n, ring_size=1, block_size=BLOCK_SIZE
    )

    tt_q = _upload_tile(q, device, ttnn.bfloat16)
    tt_k = _upload_tile(k, device, ttnn.bfloat16)
    tt_v = _upload_tile(v, device, ttnn.bfloat16)
    tt_q_bar, tt_kc, _ = ttnn.transformer.sol_pool(tt_q, tt_k, tt_v, logical_n=logical_n, block_size=BLOCK_SIZE)
    tt_tau = ttnn.transformer.sol_threshold(
        tt_q_bar, tt_kc, tau=1.0, scale=scale, thresh_type=thresh_type, logical_n=logical_n, block_size=BLOCK_SIZE
    )
    got_tau = ttnn.to_torch(tt_tau).float().reshape(1, H, -1)[:, :, :nb]
    _assert_accuracy(
        f"sol_threshold {thresh_type}",
        got_tau,
        ref["thresholds"][:, :, :nb],
        min_pcc=HIFI2_MIN_PCC,
        max_rel_rmse=HIFI2_MAX_REL_RMSE,
    )
