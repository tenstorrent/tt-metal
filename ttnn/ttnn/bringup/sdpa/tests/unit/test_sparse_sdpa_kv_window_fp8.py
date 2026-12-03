# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.sparse_sdpa(kv_format=FP8_E4M3, kv_window=...) (fork option KV_WINDOW_FP8, pone kern D2): P's history
as raw FP8_E4M3 rows (rel7's pool format, 512 B a row) after P's bf16 window. The index row is [window k_chunk | top-k],
each part with its own sentinel tail; chunk 0 reads kv_window (bf16), the top-k chunks read kv (fp8) into their own row
CB and are tilized into the same bf16 K tiles (fp8 -> bf16 exact). Covered here, one device, DeepSeek-V4.1's geometry
(K_DIM = v_dim 512, top-k 512 after a 128 window, scale 1, an attention sink), exact fp8 values
(kv_window_fp8_reference.fp8_rows):
- full and partial windows, top-k parts of 0 / 1 / 31 / 32 / 200 / 512: the output equals KV_WINDOW (BF16 kv + the
  same bf16 window) on the bf16 copy of the same fp8 values, bit for bit (H 32 / 64, full grid and the 110-core cap);
- PCC >= 0.999 vs float64 on the exact values (fp8 history decoded, bf16 window);
- deterministic (A, B, A x5); the refusals (record window, fp8 q, TOPK == k_chunk, fp32 DEST off, high_precision);
- ttnn's host fp32 -> fp8 conversion is exact on the reference's values (read back equal)."""

import importlib.util
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.bringup.testing import determinism

_spec = importlib.util.spec_from_file_location(
    "kv_window_fp8_reference", Path(__file__).parents[1] / "kv_window_fp8_reference.py"
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

K_DIM, WIN, TOPK, KC = 512, 128, 640, 128
TOP_COUNTS = [0, 1, 31, 32, 200, 512]
WIN_COUNTS = [1, 17, 32, 100, 127]


def _ckc():  # fp8 kv needs fp32 DEST (the unpack-to-dest tilize)
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def _inputs(H, S, Tw, T, n_win, n_top, seed=0):
    """q (bf16), window rows (bf16), history rows (exact fp8 values, float32), the [window | top-k] list, sink."""
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(1, H, S, K_DIM, generator=g) * K_DIM**-0.5).to(torch.bfloat16)
    win = torch.randn(Tw, K_DIM, generator=g).to(torch.bfloat16)
    hist = R.fp8_rows(T, K_DIM, g)
    idx = R.index_rows(S, WIN, TOPK - WIN, Tw, T, n_win, n_top, g)
    R.check_index_rows(idx, WIN, Tw, T)
    sink = (torch.randn(H, generator=g) * 0.5).to(torch.bfloat16)
    return q, win, hist, idx, sink


def _dev(t, device, dtype):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _op(device, q, win, hist, idx, sink, fmt, max_grid=None):
    """A callable running sparse_sdpa with kv_window on (q, win, hist as fp8 (FP8_E4M3) or its bf16 copy (BF16))."""
    fp8 = fmt == ttnn.bringup.SparseKVFormat.FP8_E4M3
    tq, ti = _dev(q, device, ttnn.bfloat16), _dev(idx.to(torch.int32), device, ttnn.uint32)
    ts = _dev(sink.view(1, 1, 1, -1), device, ttnn.bfloat16)
    tw = _dev(win.view(1, 1, -1, K_DIM), device, ttnn.bfloat16)
    h = hist.view(1, 1, -1, K_DIM)
    th = _dev(h.float(), device, ttnn.fp8_e4m3) if fp8 else _dev(h.to(torch.bfloat16), device, ttnn.bfloat16)
    kw = {} if max_grid is None else {"max_grid": ttnn.CoreCoord(*max_grid)}

    def run(tq=tq, th=th, ti=ti, ts=ts, tw=tw):
        return ttnn.bringup.sparse_sdpa(
            tq,
            th,
            ti,
            K_DIM,
            kv_format=fmt,
            scale=1.0,
            k_chunk_size=KC,
            compute_kernel_config=_ckc(),
            attention_sink=ts,
            kv_window=tw,
            **kw,
        )

    return run, th


def _diff_rows(got, exp):
    d = (got.float() != exp.float()).any(-1)[0]  # [H, S]
    return d, d.any(0).nonzero().flatten().tolist()


def test_host_fp8_conversion_is_exact(device):
    g = torch.Generator().manual_seed(11)
    v = R.fp8_rows(64, K_DIM, g)
    t = ttnn.from_torch(v.view(1, 1, 64, K_DIM), dtype=ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(t).float().view(64, K_DIM), v)
    td = ttnn.to_device(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(td).float().view(64, K_DIM), v)


@pytest.mark.parametrize("grid", [None, (11, 10)], ids=["full_grid", "cap110"])
@pytest.mark.parametrize("H", [32, 64])
def test_full_window_equals_kv_window_bf16(device, H, grid):
    S = 2 * len(TOP_COUNTS)
    q, win, hist, idx, sink = _inputs(H, S, 288, 4096, lambda s: WIN, lambda s: TOP_COUNTS[s % len(TOP_COUNTS)])
    run, _ = _op(device, q, win, hist, idx, sink, ttnn.bringup.SparseKVFormat.FP8_E4M3, grid)
    got = ttnn.to_torch(run())
    exp = ttnn.to_torch(_op(device, q, win, hist, idx, sink, ttnn.bringup.SparseKVFormat.BF16, grid)[0]())
    diff, toks = _diff_rows(got, exp)
    assert not diff.any(), (
        f"{int(diff.sum())} head-rows differ; tokens {toks} "
        f"(top-k counts {[TOP_COUNTS[t % len(TOP_COUNTS)] for t in toks]}); rel {R.rel(got, exp):.4f}"
    )
    gold = R.golden(q, win, hist, idx, sink, WIN)
    p = R.pcc(got, gold)
    print(f"KV_WINDOW_FP8 H {H} {grid}: bit-equal to KV_WINDOW; vs float64 pcc {p:.6f} rel {R.rel(got, gold):.4f}")
    assert p >= 0.999, p


def test_partial_window(device):
    H, S = 64, 2 * len(WIN_COUNTS) * 3
    nw = lambda s: WIN_COUNTS[s % len(WIN_COUNTS)]
    nt = lambda s: [0, 37, 512][(s // len(WIN_COUNTS)) % 3]
    q, win, hist, idx, sink = _inputs(H, S, 288, 4096, nw, nt, seed=1)
    run, _ = _op(device, q, win, hist, idx, sink, ttnn.bringup.SparseKVFormat.FP8_E4M3)
    out = run()
    got = ttnn.to_torch(out)
    exp = ttnn.to_torch(_op(device, q, win, hist, idx, sink, ttnn.bringup.SparseKVFormat.BF16)[0]())
    diff, toks = _diff_rows(got, exp)
    assert not diff.any(), f"{int(diff.sum())} head-rows differ; tokens {toks}; rel {R.rel(got, exp):.4f}"
    gold = R.golden(q, win, hist, idx, sink, WIN)
    p = R.pcc(got, gold)
    print(f"KV_WINDOW_FP8 partial windows: bit-equal to KV_WINDOW; vs float64 pcc {p:.6f} rel {R.rel(got, gold):.4f}")
    assert p >= 0.999, p
    q2, win2, hist2, idx2, sink2 = _inputs(H, S, 288, 4096, nw, nt, seed=2)
    run_b, _ = _op(device, q2, win2, hist2, idx2, sink2, ttnn.bringup.SparseKVFormat.FP8_E4M3)
    determinism.assert_deterministic(run, run_b, first=out, label="kv_window_fp8")


def test_indexed_cache(device):
    """cache_batch_idx offsets the fp8 history only (the window has no batch): slot 1 of a [2,1,T,K] cache equals the
    single-slot op on that slot's rows."""
    H, S, T = 32, 6, 1024
    q, win, hist, idx, sink = _inputs(H, S, 256, T, lambda s: WIN, lambda s: [0, 5, 512][s % 3], seed=3)
    other = R.fp8_rows(T, K_DIM, torch.Generator().manual_seed(4))
    F = ttnn.bringup.SparseKVFormat.FP8_E4M3
    exp = ttnn.to_torch(_op(device, q, win, hist, idx, sink, F)[0]())
    cache = _dev(torch.cat([other, hist]).view(2, 1, T, K_DIM), device, ttnn.fp8_e4m3)
    got = ttnn.to_torch(
        ttnn.bringup.sparse_sdpa(
            _dev(q, device, ttnn.bfloat16),
            cache,
            _dev(idx.to(torch.int32), device, ttnn.uint32),
            K_DIM,
            kv_format=F,
            scale=1.0,
            k_chunk_size=KC,
            compute_kernel_config=_ckc(),
            cache_batch_idx=1,
            attention_sink=_dev(sink.view(1, 1, 1, -1), device, ttnn.bfloat16),
            kv_window=_dev(win.view(1, 1, -1, K_DIM), device, ttnn.bfloat16),
        )
    )
    diff, toks = _diff_rows(got, exp)
    assert not diff.any(), f"{int(diff.sum())} head-rows differ; tokens {toks}"


def test_refusals(device, expect_error):
    q, win, hist, idx, sink = _inputs(32, 2, 256, 1024, lambda s: WIN, lambda s: 8)
    F = ttnn.bringup.SparseKVFormat.FP8_E4M3
    tq, ti = _dev(q, device, ttnn.bfloat16), _dev(idx.to(torch.int32), device, ttnn.uint32)
    th = _dev(hist.view(1, 1, -1, K_DIM), device, ttnn.fp8_e4m3)
    tw = _dev(win.view(1, 1, -1, K_DIM), device, ttnn.bfloat16)
    kw = dict(kv_format=F, scale=1.0, k_chunk_size=KC)
    w8 = _dev(torch.zeros(1, 1, 256, 576, dtype=torch.uint8), device, ttnn.uint8)
    with expect_error(RuntimeError, "a bf16 kv_window"):
        ttnn.bringup.sparse_sdpa(tq, th, ti, K_DIM, compute_kernel_config=_ckc(), kv_window=w8, **kw)
    with expect_error(RuntimeError, "requires a bf16 q"):
        ttnn.bringup.sparse_sdpa(
            _dev(q.float(), device, ttnn.fp8_e4m3), th, ti, K_DIM, compute_kernel_config=_ckc(), kv_window=tw, **kw
        )
    ti_win = _dev(idx[..., :KC].contiguous().to(torch.int32), device, ttnn.uint32)
    with expect_error(RuntimeError, "needs TOPK > k_chunk_size"):
        ttnn.bringup.sparse_sdpa(tq, th, ti_win, K_DIM, compute_kernel_config=_ckc(), kv_window=tw, **kw)
    off = ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=False, packer_l1_acc=False
    )
    with expect_error(RuntimeError, "fp32_dest_acc_en"):
        ttnn.bringup.sparse_sdpa(tq, th, ti, K_DIM, compute_kernel_config=off, kv_window=tw, **kw)
    with expect_error(RuntimeError, "high_precision"):
        ttnn.bringup.sparse_sdpa(
            tq, th, ti, K_DIM, compute_kernel_config=_ckc(), kv_window=tw, high_precision=True, **kw
        )
