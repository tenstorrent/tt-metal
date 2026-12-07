# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import math
import time
import pytest
import torch
import ttnn
from models.common.utility_functions import is_blackhole


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    got64 = got.to(torch.float64)
    ref64 = ref.to(torch.float64)
    denom = torch.linalg.norm(ref64).item()
    num = torch.linalg.norm(got64 - ref64).item()
    return num / max(denom, 1e-30)


def _max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.to(torch.float64) - ref.to(torch.float64)).abs().max().item()


def _ref_fp64_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    y = torch.matmul(a.to(torch.float64), b.to(torch.float64))
    if bias is not None:
        y = y + bias.to(torch.float64)
    if activation == "gelu":
        y = torch.nn.functional.gelu(y, approximate="none")
    if residual is not None:
        y = y + residual.to(torch.float64)
    return y


def _to_tt_fp32(t: torch.Tensor, device) -> ttnn.Tensor:
    return ttnn.from_torch(t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "shape,num_slices_b",
    [
        ((64, 64), 6),
        ((256, 512), 6),
        ((512, 256), 5),
        ((73, 100), 6),  # non-tile-aligned K and N
        ((2, 3, 128, 96), 6),  # batched 4D
        ((4608, 64), 6),  # Kt = 144 > 128 (exercises 2-pass streaming slice path)
    ],
)
def test_ozaki_slice_weight_reconstruction(device, shape, num_slices_b):
    torch.manual_seed(42)
    b = torch.randn(*shape, dtype=torch.float32) * 3.0
    # Inject a zero column and a very small column to test power-of-2 scale edge cases.
    b[..., 0] = 0.0
    b[..., 1] = b[..., 1] * 1e-12

    b_tt = _to_tt_fp32(b, device)
    bs_tt = ttnn.experimental.ozaki_slice_weight(b_tt, num_slices_b=num_slices_b)
    assert bs_tt.dtype == ttnn.bfloat16

    K = shape[-2]
    N = shape[-1]
    Kt = math.ceil(K / 32)
    expected_shape = list(shape[:-2]) + [num_slices_b * Kt * 32, N]
    assert list(bs_tt.shape) == expected_shape

    bs = ttnn.to_torch(bs_tt).to(torch.float64)
    bs = bs.reshape(*shape[:-2], num_slices_b, Kt * 32, N)
    reconstructed = bs.sum(dim=-3)[..., :K, :]

    err = _rel_l2(reconstructed, b)
    # 6 x 5-bit slices = 30 bits (> FP32 24-bit significand); 5 x 5-bit = 25 bits.
    tol = 2e-7 if num_slices_b >= 6 else 5e-7
    assert err < tol, f"slice reconstruction rel L2 {err:.3e} >= {tol}"
    assert torch.all(reconstructed[..., 0] == 0.0)


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "M,K,N,presliced",
    [
        (32, 32, 32, True),
        (64, 128, 96, True),
        (64, 128, 96, False),  # dynamic FP32 B auto-sliced on device
        (73, 100, 130, True),  # non-tile-aligned M, K, N
        (73, 100, 130, False),
        (256, 256, 512, True),  # L1 resident + KSPLIT candidate
        (256, 512, 256, True),
        (128, 192, 128, True),  # non-multiple-of-4 Kt (Kt=6) on L1-resident path
        (512, 512, 512, True),
        (128, 2048, 256, True),  # large K -> streaming path with multi-K accumulation
        (1024, 1024, 1024, True),  # large square -> streaming path
        (2048, 2048, 2048, True),  # streaming path with Kb % 4 != 0 + hardware FP32 L1-acc
    ],
)
def test_ozaki_matmul_accuracy(device, M, K, N, presliced):
    torch.manual_seed(123)
    a = torch.randn(M, K, dtype=torch.float32)
    b = torch.randn(K, N, dtype=torch.float32)
    ref = _ref_fp64_matmul(a, b)

    a_tt = _to_tt_fp32(a, device)
    b_tt = _to_tt_fp32(b, device)
    w_tt = ttnn.experimental.ozaki_slice_weight(b_tt) if presliced else b_tt

    out_tt = ttnn.experimental.ozaki_matmul(a_tt, w_tt)
    out = ttnn.to_torch(out_tt)

    assert list(out.shape) == [M, N]
    err = _rel_l2(out, ref)
    cpu_fp32_err = _rel_l2(torch.matmul(a, b), ref)
    # Default 4x6 (thr=28, 16 pairs) achieves ~5e-8 rel L2 vs FP64 (comparable to or better than CPU FP32).
    assert err < 2.5e-7, f"M={M},K={K},N={N},presliced={presliced}: rel_l2={err:.3e} (cpu_fp32={cpu_fp32_err:.3e})"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "M,K,N,bias_kind,activation,has_resid",
    [
        (256, 256, 512, "1d", None, False),
        (256, 256, 512, "1row", "gelu", False),  # exercises LINOVL pack-thread GELU
        (256, 256, 512, "32row", "gelu", False),
        (256, 256, 512, "1row", None, True),
        (256, 256, 512, "1row", "gelu", True),
        (256, 256, 512, None, "gelu", False),  # LINOVL without bias
        (64, 128, 96, "1row", "gelu", False),  # small nt -> non-LINOVL GELU
        (128, 2048, 256, "1row", "gelu", True),  # streaming path with bias + gelu + resid
        (128, 2048, 256, "1d", "gelu", False),  # streaming path with 1D bias + gelu
    ],
)
def test_ozaki_matmul_fused_epilogues(device, M, K, N, bias_kind, activation, has_resid):
    torch.manual_seed(7)
    a = torch.randn(M, K, dtype=torch.float32) * 0.25
    b = torch.randn(K, N, dtype=torch.float32) * 0.25
    bias = None
    bias_ref = None
    if bias_kind == "1d":
        bias = torch.randn(N, dtype=torch.float32)
        bias_ref = bias
    elif bias_kind == "1row":
        bias = torch.randn(1, N, dtype=torch.float32)
        bias_ref = bias
    elif bias_kind == "32row":
        b1 = torch.randn(1, N, dtype=torch.float32)
        bias = b1.expand(32, N).contiguous()
        bias_ref = b1

    resid = torch.randn(M, N, dtype=torch.float32) if has_resid else None
    ref = _ref_fp64_matmul(a, b, bias=bias_ref, residual=resid, activation=activation)

    a_tt = _to_tt_fp32(a, device)
    w_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(b, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None
    resid_tt = _to_tt_fp32(resid, device) if resid is not None else None

    out_tt = ttnn.experimental.ozaki_matmul(
        a_tt,
        w_tt,
        bias_tensor=bias_tt,
        residual_tensor=resid_tt,
        activation=activation,
    )
    out = ttnn.to_torch(out_tt)
    err = _rel_l2(out, ref)
    assert err < 3e-7, f"epilogue ({bias_kind}, {activation}, resid={has_resid}): rel_l2={err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "a_shape,b_shape,bias_shape",
    [
        ((4, 64, 128), (128, 96), (1, 96)),  # batch_b == 1 -> L1 resident path
        ((2, 3, 64, 128), (1, 1, 128, 96), (1, 1, 1, 96)),  # 4D broadcast B=1
        ((4, 64, 128), (4, 128, 96), None),  # batched B -> streaming path
        ((2, 3, 64, 128), (2, 1, 128, 96), (1, 3, 1, 96)),  # N-D broadcast A, B, and bias!
        ((1, 3, 70, 100), (2, 1, 100, 80), None),  # asymmetric broadcast + non-32 dims
    ],
)
def test_ozaki_matmul_batched_broadcast(device, a_shape, b_shape, bias_shape):
    torch.manual_seed(99)
    a = torch.randn(*a_shape, dtype=torch.float32) * 0.5
    b = torch.randn(*b_shape, dtype=torch.float32) * 0.5
    bias = torch.randn(*bias_shape, dtype=torch.float32) if bias_shape is not None else None
    ref = _ref_fp64_matmul(a, b, bias=bias)

    a_tt = _to_tt_fp32(a, device)
    w_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(b, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None

    out_tt = ttnn.experimental.ozaki_matmul(a_tt, w_tt, bias_tensor=bias_tt)
    out = ttnn.to_torch(out_tt)
    assert list(out.shape) == list(ref.shape)
    err = _rel_l2(out, ref)
    assert err < 3e-7, f"batched {a_shape} @ {b_shape}: rel_l2={err:.3e}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize(
    "num_slices_a,num_slices_b,max_bit_sum,tol",
    [
        (4, 6, 28, 2.5e-7),  # default 16 pairs
        (4, 5, 23, 5.0e-7),  # fast 12 pairs
        (4, 6, 35, 2.0e-7),  # higher threshold
    ],
)
def test_ozaki_matmul_slice_configs(device, num_slices_a, num_slices_b, max_bit_sum, tol):
    torch.manual_seed(11)
    a = torch.randn(128, 256, dtype=torch.float32)
    b = torch.randn(256, 256, dtype=torch.float32)
    ref = _ref_fp64_matmul(a, b)

    a_tt = _to_tt_fp32(a, device)
    w_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(b, device), num_slices_b=num_slices_b)
    out_tt = ttnn.experimental.ozaki_matmul(
        a_tt, w_tt, num_slices_a=num_slices_a, num_slices_b=num_slices_b, max_bit_sum=max_bit_sum
    )
    err = _rel_l2(ttnn.to_torch(out_tt), ref)
    assert err < tol, f"({num_slices_a}x{num_slices_b}, thr={max_bit_sum}): rel_l2={err:.3e} >= {tol}"


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize("M,K,N", [(256, 256, 512), (1024, 1024, 1024)])
def test_ozaki_matmul_program_cache_hit(device, M, K, N):
    torch.manual_seed(55)
    a1 = torch.randn(M, K, dtype=torch.float32) * 0.25
    b1 = torch.randn(K, N, dtype=torch.float32) * 0.25
    a2 = torch.randn(M, K, dtype=torch.float32) * 0.25
    b2 = torch.randn(K, N, dtype=torch.float32) * 0.25

    w1 = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(b1, device))
    w2 = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(b2, device))

    y1 = ttnn.experimental.ozaki_matmul(_to_tt_fp32(a1, device), w1)
    y2 = ttnn.experimental.ozaki_matmul(_to_tt_fp32(a2, device), w2)

    assert _rel_l2(ttnn.to_torch(y1), _ref_fp64_matmul(a1, b1)) < 2.5e-7
    assert _rel_l2(ttnn.to_torch(y2), _ref_fp64_matmul(a2, b2)) < 2.5e-7


@pytest.mark.skipif(not is_blackhole(), reason="ozaki_matmul is implemented for Blackhole")
@pytest.mark.parametrize("device_params", [{"trace_region_size": 1024 * 1024}], indirect=True)
@pytest.mark.parametrize(
    "M,K,N,use_epilogue",
    [
        (256, 256, 512, True),
        (1024, 1024, 1024, False),
        (128, 2048, 256, True),
    ],
)
def test_ozaki_matmul_trace(device, M, K, N, use_epilogue):
    torch.manual_seed(77)
    a = torch.randn(M, K, dtype=torch.float32) * 0.25
    b = torch.randn(K, N, dtype=torch.float32) * 0.25
    bias = torch.randn(1, N, dtype=torch.float32) * 0.1 if use_epilogue else None
    act = "gelu" if use_epilogue else None
    ref = _ref_fp64_matmul(a, b, bias=bias, activation=act)

    a_tt = _to_tt_fp32(a, device)
    w_tt = ttnn.experimental.ozaki_slice_weight(_to_tt_fp32(b, device))
    bias_tt = _to_tt_fp32(bias, device) if bias is not None else None

    # Warm up program cache before trace capture.
    _ = ttnn.experimental.ozaki_matmul(a_tt, w_tt, bias_tensor=bias_tt, activation=act)
    ttnn.synchronize_device(device)

    tid = ttnn.begin_trace_capture(device, cq_id=0)
    out_tt = ttnn.experimental.ozaki_matmul(a_tt, w_tt, bias_tensor=bias_tt, activation=act)
    ttnn.end_trace_capture(device, tid, cq_id=0)

    for _ in range(3):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ttnn.release_trace(device, tid)

    err = _rel_l2(ttnn.to_torch(out_tt), ref)
    assert err < 3e-7, f"trace ({M},{K},{N},epi={use_epilogue}): rel_l2={err:.3e}"
