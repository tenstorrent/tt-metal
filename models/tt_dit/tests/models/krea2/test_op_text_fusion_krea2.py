# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Krea-2 text fusion ops on a BH Galaxy (4, 8) mesh against an fp32 CPU reference
# (krea-2 mmdit.py: Attention, TextFusionTransformer):
#   * layerwise attention: 512 independent sequences of 12 encoder taps, per-head QK RMSNorm,
#     sigmoid gate; three ways to run it (padded SDPA, windowed SDPA, matmul + softmax).
#   * projector: Linear(12 -> 1) over the taps; four ways to run it.
#   * refiner attention with key padding (300 valid of 512); trimmed, masked or windowed.
# Placement: heads on mesh axis 0 (TP=4, 5 heads per chip), text tokens on axis 1 (8). Every
# op here is local per chip, so no collectives run.
# One test opens the mesh once and runs every case; each prints a METRIC line.

import time

import pytest
import torch
import torch.nn.functional as F

import ttnn

from ....utils.tensor import from_torch, to_torch
from ....utils.test import ring_params

TOKENS, TAPS, HEADS, HEAD_DIM = 512, 12, 20, 128
DIM = HEADS * HEAD_DIM
VALID = 300
EPS = 1e-5
TP_AXIS, TOKEN_AXIS = 0, 1

BAR_BF16 = (0.9999, 0.01)
BAR_FP32 = (0.99999, 0.005)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=EPS)


def _ref_layerwise(q, k, v, gate, wq, wk):
    """q, k, v: [512, 20, 12, 128]; gate: [512, 12, 2560]. Returns [512, 12, 2560]."""
    o = F.scaled_dot_product_attention(_rms_norm(q, wq), _rms_norm(k, wk), v)
    return o.permute(0, 2, 1, 3).reshape(TOKENS, TAPS, DIM) * torch.sigmoid(gate)


def _ref_projector(z, w):
    """z: [512, 12, 2560] as "(b l) n d"; w: [12]. Returns [1, 512, 2560]."""
    z = z.reshape(1, TOKENS, TAPS, DIM).permute(0, 1, 3, 2)
    return F.linear(z, w.reshape(1, TAPS)).squeeze(-1)


def _ref_refiner(q, k, v):
    # Key-only mask: the reference's query x key mask leaves padded query rows fully masked,
    # which the math backend turns into NaN. Only the valid rows are compared.
    keep = torch.zeros(1, 1, 1, TOKENS, dtype=torch.bool)
    keep[..., :VALID] = True
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep)[:, :, :VALID]


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    ref, out = ref.double().flatten(), out.double().flatten()
    pcc = torch.corrcoef(torch.stack([ref, out]))[0, 1].item()
    rmse_std = ((out - ref).pow(2).mean().sqrt() / ref.std()).item()
    return pcc, rmse_std


def _timed(fn, device, iters: int = 5):
    """Warm run (compiles), then the mean wall time of `iters` runs with the queue drained."""
    out = fn()
    ttnn.synchronize_device(device)
    start = time.perf_counter()
    for _ in range(iters):
        out = fn()
    ttnn.synchronize_device(device)
    return out, (time.perf_counter() - start) / iters * 1e3


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params, id="bh_galaxy_4x8")],
    indirect=True,
)
def test_text_fusion_ops(mesh_device: ttnn.MeshDevice) -> None:
    torch.manual_seed(0)
    dev = mesh_device
    grid = dev.compute_with_storage_grid_size()

    def kernel_config(fidelity):
        return ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )

    hifi2, hifi4 = kernel_config(ttnn.MathFidelity.HiFi2), kernel_config(ttnn.MathFidelity.HiFi4)

    def sdpa_config(q_chunk, k_chunk):
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            q_chunk_size=q_chunk,
            k_chunk_size=k_chunk,
            exp_approx_mode=False,
        )

    def put(x, mesh_axes, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return from_torch(x, device=dev, mesh_axes=mesh_axes, dtype=dtype, layout=layout)

    def cu_seqlens(bounds):
        return put(torch.tensor(bounds, dtype=torch.int32), [None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    results = []

    def run(case, bar, fn, ref, read):
        try:
            out, ms = _timed(fn, dev)
            pcc, rmse_std = _metrics(ref, read(out))
            ok = pcc >= bar[0] and rmse_std <= bar[1]
            error = ""
        except Exception as e:  # noqa: BLE001 -- one failing option must not hide the others
            pcc, rmse_std, ms, ok, error = float("nan"), float("nan"), float("nan"), False, repr(e)[:300]
        print(
            f"METRIC case={case} pcc={pcc:.7f} rmse_std={rmse_std:.5f} pcc_min={bar[0]} rmse_std_max={bar[1]} "
            f"wall_ms={ms:.3f} pass={ok}" + (f" error={error}" if error else "")
        )
        results.append((case, ok))

    def bf16(x):
        return x.bfloat16().float()

    # ---- layerwise attention ------------------------------------------------------------
    # Pre-norm q/k at an arbitrary scale (the norm removes it); norm weights are scale + 1.
    q = 3.0 * torch.randn(TOKENS, HEADS, TAPS, HEAD_DIM)
    k = 3.0 * torch.randn(TOKENS, HEADS, TAPS, HEAD_DIM)
    v = torch.randn(TOKENS, HEADS, TAPS, HEAD_DIM)
    gate = torch.randn(TOKENS, TAPS, DIM)
    wq = 1.0 + 0.25 * torch.randn(HEAD_DIM)
    wk = 1.0 + 0.25 * torch.randn(HEAD_DIM)
    ref_lw = {
        "bf16": _ref_layerwise(*(bf16(t) for t in (q, k, v, gate, wq, wk))),
        "fp32": _ref_layerwise(q, k, v, gate, wq, wk),
    }

    head_axes = [TOKEN_AXIS, TP_AXIS, None, None]  # [512, 20, 12, 128]
    hidden_axes = [TOKEN_AXIS, None, TP_AXIS]  # [512, 12, 2560]

    def layerwise_inputs(dtype):
        return (
            put(q, head_axes, dtype),
            put(k, head_axes, dtype),
            put(v, head_axes, dtype),
            put(gate, hidden_axes, dtype),
            put(wq.reshape(1, HEAD_DIM), [None, None], dtype),
            put(wk.reshape(1, HEAD_DIM), [None, None], dtype),
        )

    def qk_norm(q_tt, k_tt, wq_tt, wk_tt):
        return (
            ttnn.experimental.dit_rms_norm_unary_fused(q_tt, epsilon=EPS, weight=wq_tt, compute_kernel_config=hifi4),
            ttnn.experimental.dit_rms_norm_unary_fused(k_tt, epsilon=EPS, weight=wk_tt, compute_kernel_config=hifi4),
        )

    def read_hidden(t):
        return to_torch(t, mesh_axes=hidden_axes)

    # A. Padded SDPA: sequence 12 stays logical; the op masks the tile padding of the keys itself.
    q_tt, k_tt, v_tt, g_tt, wq_tt, wk_tt = layerwise_inputs(ttnn.bfloat16)
    for name, cfg in (("hifi2", hifi2), ("hifi4", hifi4)):

        def layerwise_sdpa_padded(cfg=cfg):
            qn, kn = qk_norm(q_tt, k_tt, wq_tt, wk_tt)
            o = ttnn.transformer.scaled_dot_product_attention(
                qn, kn, v_tt, is_causal=False, program_config=sdpa_config(32, 32), compute_kernel_config=cfg
            )
            return ttnn.multiply(ttnn.transformer.concatenate_heads(o), ttnn.sigmoid(g_tt))

        run(f"layerwise_sdpa_padded_bf16_{name}", BAR_BF16, layerwise_sdpa_padded, ref_lw["bf16"], read_hidden)

    # B. Matmul + softmax on the same padded layout; the only option that takes fp32 inputs.
    for dtype_name, dtype, cfg, bar in (
        ("bf16_hifi2", ttnn.bfloat16, hifi2, BAR_BF16),
        ("fp32_hifi4", ttnn.float32, hifi4, BAR_FP32),
    ):
        q_m, k_m, v_m, g_m, wq_m, wk_m = layerwise_inputs(dtype)

        def layerwise_matmul(q_m=q_m, k_m=k_m, v_m=v_m, g_m=g_m, wq_m=wq_m, wk_m=wk_m, cfg=cfg):
            qn, kn = qk_norm(q_m, k_m, wq_m, wk_m)
            s = ttnn.matmul(qn, kn, transpose_b=True, compute_kernel_config=cfg)
            p = ttnn.softmax(ttnn.multiply(s, HEAD_DIM**-0.5), dim=-1, numeric_stable=True, compute_kernel_config=cfg)
            o = ttnn.matmul(p, v_m, compute_kernel_config=cfg)
            return ttnn.multiply(ttnn.transformer.concatenate_heads(o), ttnn.sigmoid(g_m))

        run(f"layerwise_matmul_{dtype_name}", bar, layerwise_matmul, ref_lw[dtype_name[:4]], read_hidden)

    # C. Windowed SDPA on the dense token-major layout: rows token * 12 + tap, one window per
    # token. Each chip holds whole tokens, so the local windows are the same on every chip.
    flat_axes = [None, TP_AXIS, TOKEN_AXIS, None]  # [1, 20, 6144, 128]
    dense_axes = [None, TOKEN_AXIS, TP_AXIS]  # [1, 6144, 2560]

    def to_flat(t):
        return t.permute(1, 0, 2, 3).reshape(1, HEADS, TOKENS * TAPS, HEAD_DIM)

    qf_tt, kf_tt, vf_tt = (put(to_flat(t), flat_axes) for t in (q, k, v))
    gf_tt = put(gate.reshape(1, TOKENS * TAPS, DIM), dense_axes)
    local_rows = TOKENS * TAPS // tuple(dev.shape)[TOKEN_AXIS]
    cu_taps = cu_seqlens(list(range(0, local_rows + 1, TAPS)))
    for name, cfg in (("hifi2", hifi2), ("hifi4", hifi4)):

        def layerwise_sdpa_windowed(cfg=cfg):
            qn, kn = qk_norm(qf_tt, kf_tt, wq_tt, wk_tt)
            o = ttnn.transformer.scaled_dot_product_attention(
                qn,
                kn,
                vf_tt,
                is_causal=False,
                cu_window_seqlens=cu_taps,
                program_config=sdpa_config(64, 64),
                compute_kernel_config=cfg,
            )
            return ttnn.multiply(ttnn.transformer.concatenate_heads(o), ttnn.sigmoid(gf_tt))

        run(
            f"layerwise_sdpa_windowed_bf16_{name}",
            BAR_BF16,
            layerwise_sdpa_windowed,
            ref_lw["bf16"],
            lambda t: to_torch(t, mesh_axes=dense_axes).reshape(TOKENS, TAPS, DIM),
        )

    # ---- projector ----------------------------------------------------------------------
    bound = TAPS**-0.5  # nn.Linear's default init range
    z = torch.randn(TOKENS, TAPS, DIM)
    w = torch.empty(TAPS).uniform_(-bound, bound)
    ref_pj = {"bf16": _ref_projector(bf16(z), bf16(w)), "fp32": _ref_projector(z, w)}
    out_axes = [None, TOKEN_AXIS, TP_AXIS]  # [1, 512, 2560]

    def as_rows(y):
        """[tokens, 1, dim] or [tokens, dim, 1] per chip -> [1, tokens, dim]."""
        return ttnn.reshape(y, (1, y.shape[0], max(y.shape[1], y.shape[2])))

    for dtype_name, dtype, cfg, bar in (
        ("bf16_hifi2", ttnn.bfloat16, hifi2, BAR_BF16),
        ("fp32_hifi4", ttnn.float32, hifi4, BAR_FP32),
    ):
        w_host = bf16(w) if dtype == ttnn.bfloat16 else w
        z_tt = put(z, hidden_axes, dtype)
        zd_tt = put(z.reshape(1, TOKENS * TAPS, DIM), dense_axes, dtype)
        w_col = put(w.reshape(TAPS, 1), [None, None], dtype)
        w_bcast = put(w.reshape(1, TAPS, 1), [None, None, None], dtype)

        def permute_linear(z_tt=z_tt, w_col=w_col, cfg=cfg):
            return as_rows(ttnn.linear(ttnn.permute(z_tt, (0, 2, 1)), w_col, compute_kernel_config=cfg))

        def scaled_adds(z_tt=z_tt, w_host=w_host):
            b, _, d = z_tt.shape
            acc = None
            for n in range(TAPS):
                term = ttnn.multiply(ttnn.slice(z_tt, [0, n, 0], [b, n + 1, d]), float(w_host[n]))
                acc = term if acc is None else ttnn.add(acc, term)
            return as_rows(acc)

        def mul_sum(z_tt=z_tt, w_bcast=w_bcast, cfg=cfg):
            prod = ttnn.multiply(z_tt, w_bcast)
            return as_rows(ttnn.sum(prod, dim=1, keepdim=True, compute_kernel_config=cfg))

        def dense_mul_sum(zd_tt=zd_tt, w_bcast=w_bcast, cfg=cfg):
            _, rows, d = zd_tt.shape
            prod = ttnn.multiply(ttnn.reshape(zd_tt, (rows // TAPS, TAPS, d)), w_bcast)
            return as_rows(ttnn.sum(prod, dim=1, keepdim=True, compute_kernel_config=cfg))

        for fn in (permute_linear, scaled_adds, mul_sum, dense_mul_sum):
            run(
                f"projector_{fn.__name__}_{dtype_name}",
                bar,
                fn,
                ref_pj[dtype_name[:4]],
                lambda t: to_torch(t, mesh_axes=out_axes),
            )

    # ---- refiner attention with key padding ---------------------------------------------
    # Post-QK-norm magnitudes: unit RMS per head times the norm weight.
    qr = bf16(_rms_norm(torch.randn(1, HEADS, TOKENS, HEAD_DIM), wq))
    kr = bf16(_rms_norm(torch.randn(1, HEADS, TOKENS, HEAD_DIM), wk))
    vr = bf16(torch.randn(1, HEADS, TOKENS, HEAD_DIM))
    ref_rf = _ref_refiner(qr, kr, vr)
    ref_axes = [None, TP_AXIS, None, None]  # [1, 20, seq, 128]; tokens replicated on axis 1

    def read_valid(t):
        return to_torch(t, mesh_axes=ref_axes)[:, :, :VALID]

    qr_tt, kr_tt, vr_tt = (put(t, ref_axes) for t in (qr, kr, vr))
    qt_tt, kt_tt, vt_tt = (put(t[:, :, :VALID], ref_axes) for t in (qr, kr, vr))
    bias = torch.zeros(1, 1, TOKENS, TOKENS)
    bias[..., VALID:] = float("-inf")
    bias_tt = put(bias, [None, None, None, None])
    cu_valid = cu_seqlens([0, VALID, TOKENS])

    def refiner_trim():
        return ttnn.transformer.scaled_dot_product_attention(
            qt_tt, kt_tt, vt_tt, is_causal=False, program_config=sdpa_config(64, 64), compute_kernel_config=hifi2
        )

    def refiner_mask():
        return ttnn.transformer.scaled_dot_product_attention(
            qr_tt,
            kr_tt,
            vr_tt,
            attn_mask=bias_tt,
            is_causal=False,
            program_config=sdpa_config(128, 128),
            compute_kernel_config=hifi2,
        )

    def refiner_windowed():
        return ttnn.transformer.scaled_dot_product_attention(
            qr_tt,
            kr_tt,
            vr_tt,
            is_causal=False,
            cu_window_seqlens=cu_valid,
            program_config=sdpa_config(128, 128),
            compute_kernel_config=hifi2,
        )

    for fn in (refiner_trim, refiner_mask, refiner_windowed):
        run(f"{fn.__name__}_bf16_hifi2", BAR_BF16, fn, ref_rf, read_valid)

    failed = [case for case, ok in results if not ok]
    assert not failed, f"failed cases: {failed}"
