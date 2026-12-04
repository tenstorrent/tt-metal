"""Batched GPTQ onto the device's BFP grid for DSv4.1 routed experts (jerrywang, local).

The device packs each projection as logical W (K, N) (inputs x outputs) and shares one BFP exponent per 16
consecutive outputs at one input index. GPTQ walks the input rows k in order: row k (all N outputs) is rounded with
the per-tile formats of its tile row, and its error is pushed onto the rows not yet rounded through the inverse
Hessian of the inputs. Everything is batched over experts: W (E, K, N), H (E, K, K) or (K, K).

Formats per tile: BitSculpt codes (0 zero, 1 bfp2, 2 bfp4), an int8 array (E, K/32, N/32).
"""
from __future__ import annotations

import torch

from jw_quant import bfp_qdq_fast as bfp_qdq  # on-grid by construction; the store's pack asserts it


def _round_rows(rows: torch.Tensor, fmt_rows: torch.Tensor) -> torch.Tensor:
    """rows (E, N) one input row per expert; fmt_rows (E, N/32) BitSculpt codes for that row's tiles."""
    q4 = bfp_qdq(rows, 3)
    q2 = bfp_qdq(rows, 1)
    f = fmt_rows.repeat_interleave(32, dim=-1)
    return torch.where(f == 2, q4, torch.where(f == 1, q2, torch.zeros_like(rows)))


def rtn(W: torch.Tensor, fmt: torch.Tensor) -> torch.Tensor:
    """Plain round-to-nearest with the per-tile formats (what the device does by itself)."""
    E, K, N = W.shape
    f = fmt.repeat_interleave(32, dim=1)  # (E, K, N/32)
    out = torch.empty_like(W)
    for k0 in range(0, K, 512):
        out[:, k0 : k0 + 512] = _round_rows(W[:, k0 : k0 + 512].reshape(-1, N), f[:, k0 : k0 + 512].reshape(-1, N // 32)).reshape(E, -1, N)
    return out


def gptq(W: torch.Tensor, H: torch.Tensor, fmt: torch.Tensor, *, block: int = 128, damp: float = 0.01) -> torch.Tensor:
    """W (E, K, N) float32 logical weights; H (E, K, K) or (K, K) input second moments; fmt (E, K/32, N/32).
    Returns the rounded weights (E, K, N), every value on its tile's grid."""
    E, K, N = W.shape
    W = W.clone()
    shared = H.ndim == 2  # one Hessian for every expert: factor it once and broadcast
    H0 = H.to(torch.float64)
    H0 = 0.5 * (H0 + H0.transpose(-1, -2))  # bf16-accumulated Hessians are only nearly symmetric / PSD
    d0 = torch.diagonal(H0, dim1=-2, dim2=-1)
    dead = d0 <= 0
    mean = d0.clamp_min(0).mean(dim=-1, keepdim=True)
    for dmp in [d for d in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0) if d >= damp]:
        Hb = H0.clone()
        diag = torch.diagonal(Hb, dim1=-2, dim2=-1)
        diag += dmp * mean + dead.to(Hb.dtype) * mean.clamp_min(1e-12)  # damp, and a pivot for dead inputs
        L, info = torch.linalg.cholesky_ex(Hb)
        if bool((info == 0).all()):
            Hinv = torch.cholesky_inverse(L)
            U, info2 = torch.linalg.cholesky_ex(Hinv, upper=True)
            if bool((info2 == 0).all()):
                break
    else:
        raise RuntimeError("GPTQ: Hessian not positive-definite even at damp 10")
    gptq.last_damp = dmp
    U = U.to(torch.float32)  # (K, K) or (E, K, K), upper
    del Hb, Hinv, L, H0
    if shared:
        U = U.unsqueeze(0)  # broadcasts over experts below
    Q = torch.empty_like(W)
    fk = fmt.repeat_interleave(32, dim=1)  # (E, K, N/32): row k's tile formats
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, i1:i2].clone()
        Err = torch.empty_like(W1)
        Ub = U[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            q = _round_rows(w, fk[:, i1 + i])
            d = Ub[:, i, i].unsqueeze(-1)
            err = (w - q) / d
            W1[:, i + 1 :] -= Ub[:, i, i + 1 :].unsqueeze(-1) * err.unsqueeze(1)
            Q[:, i1 + i] = q
            Err[:, i] = err
        if i2 < K:
            W[:, i2:] -= torch.matmul(U[:, i1:i2, i2:].transpose(1, 2), Err)
    return Q


def output_error(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Per-expert relative output error tr((W-Q)^T H (W-Q)) / tr(W^T H W)."""
    D = W - Q
    if H.ndim == 2:
        H = H.unsqueeze(0).expand(W.shape[0], -1, -1)
    num = torch.einsum("ekn,ekj,ejn->e", D, H, D)
    den = torch.einsum("ekn,ekj,ejn->e", W, H, W)
    return num / den.clamp_min(1e-30)
