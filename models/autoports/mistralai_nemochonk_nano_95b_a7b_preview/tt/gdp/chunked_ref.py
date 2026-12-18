"""CPU model of the chunked GDP prefill recurrence (README "Chunked recurrence kernel"), in the device's order of
work: per chunk of C tokens the L = 3C sub-steps are kept in j-major blocks (rows r = j*C + t, the tiles the conv op
produces) with the sub-step order (t', j') < (t, j) expressed by block masks; the WY inverse by doubling; the
chunk transfer pair (A_c, B_c); the serial scan; the outputs. `tf32=True` rounds every matmul operand to tf32
(the matrix engine's operand precision) and keeps the scanned state as hi + lo parts.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked_ref
"""
from __future__ import annotations

import torch


def tf32(x):
    u = x.float().contiguous().view(torch.int32)
    u = (u + 0x1000) & -0x2000  # nearest, 10 explicit mantissa bits
    return u.view(torch.float32).to(x.dtype)


def l2n(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def sequential(q, k, v, glog, beta, S0=None):
    """Reference. q [T,128], k [T,3,128], v [T,3,64], glog [T] (log decay <= 0), beta [T,3]. S^T [128,64]."""
    T = q.shape[0]
    X = torch.zeros(128, 64, dtype=q.dtype) if S0 is None else S0.clone()
    qn, kn = l2n(q) * 128 ** -0.5, l2n(k)
    o = torch.zeros(T, 64, dtype=q.dtype)
    for t in range(T):
        X = X * torch.exp(glog[t])
        for j in range(3):
            kj = kn[t, j]
            X = X + beta[t, j] * torch.outer(kj, v[t, j] - X.T @ kj)
        o[t] = X.T @ qn[t]
    return o, X


def masks(C, dtype):
    tri_s = torch.tril(torch.ones(C, C, dtype=dtype), -1)  # t' < t
    tri_l = torch.tril(torch.ones(C, C, dtype=dtype))  # t' <= t
    M = torch.zeros(3 * C, 3 * C, dtype=dtype)
    for j in range(3):
        for jp in range(3):
            M[j * C:(j + 1) * C, jp * C:(jp + 1) * C] = tri_l if jp < j else tri_s
    return M, tri_l


def chunked(q, k, v, glog, beta, C=32, S0=None, tf=False, doublings=None):
    T = q.shape[0]
    dt = q.dtype
    mm = (lambda a, b: tf32(a) @ tf32(b)) if tf else (lambda a, b: a @ b)
    qn, kn = l2n(q) * 128 ** -0.5, l2n(k)
    M, tri_l = masks(C, dt)
    L = 3 * C
    nd = doublings if doublings is not None else (L - 1).bit_length()
    X = torch.zeros(128, 64, dtype=dt) if S0 is None else S0.clone()
    Xlo = torch.zeros_like(X)
    o = torch.zeros(T, 64, dtype=dt)
    for c0 in range(0, T, C):
        K = torch.cat([kn[c0:c0 + C, j] for j in range(3)])  # [L, 128] j-major blocks
        V = torch.cat([v[c0:c0 + C, j] for j in range(3)])  # [L, 64]
        b = torch.cat([beta[c0:c0 + C, j] for j in range(3)])  # [L]
        G = torch.cumsum(tf32(glog[c0:c0 + C]) if tf else glog[c0:c0 + C], 0)  # [C]
        if tf:  # the device broadcasts G through the matrix engine (tf32 operand)
            G = tf32(G)
        Dt = tri_l * torch.exp(tri_l * (G[:, None] - G[None, :]))  # exp(G_t - G_t') for t' <= t
        D = Dt.repeat(3, 3)
        Gam = torch.exp(G).repeat(3)  # [L]
        N = b[:, None] * (mm(K, K.T) * D * M)
        # T = (I + N)^-1 = prod_k (I + (-N)^(2^k)) (N nilpotent in the sub-step order)
        P = -N
        Tinv = torch.eye(L, dtype=dt) + P
        for _ in range(nd - 1):
            P = mm(P, P)
            Tinv = Tinv + mm(Tinv, P)
        W = mm(Tinv, (b * Gam)[:, None] * K)
        U0 = mm(Tinv, b[:, None] * V)
        GL = torch.exp(G[-1])
        Kt = (GL / Gam)[:, None] * K
        A = GL * torch.eye(128, dtype=dt) - mm(Kt.T, W)
        B = mm(Kt.T, U0)
        # outputs with the chunk's start state
        Xs = X + Xlo
        U = U0 - (mm(W, X) + mm(W, Xlo) if tf else W @ Xs)
        Q = qn[c0:c0 + C]
        QK = mm(Q, K.T) * D[:C] * torch.cat([tri_l] * 3, 1)  # t' <= t, all j'
        o[c0:c0 + C] = torch.exp(G)[:, None] * (mm(Q, X) + mm(Q, Xlo) if tf else Q @ Xs) + mm(QK, U)
        # scan
        if tf:
            Xn = mm(A, X) + mm(A, Xlo) + B
            X = tf32(Xn)
            Xlo = Xn - X
        else:
            X = A @ X + B
    return o, X + Xlo


def chunk_parts(q, k, v, glog, beta, C=32):
    """Exact intermediates of the first chunk (zero state): dict of W [L,128], U0 [L,64], A [128,128], B [128,64],
    Kn [L,128], G [C]."""
    qn, kn = l2n(q) * 128 ** -0.5, l2n(k)
    dt = q.dtype
    M, tri_l = masks(C, dt)
    L = 3 * C
    K = torch.cat([kn[:C, j] for j in range(3)])
    V = torch.cat([v[:C, j] for j in range(3)])
    b = torch.cat([beta[:C, j] for j in range(3)])
    G = torch.cumsum(glog[:C], 0)
    Dt = tri_l * torch.exp(tri_l * (G[:, None] - G[None, :]))
    D = Dt.repeat(3, 3)
    Gam = torch.exp(G).repeat(3)
    N = b[:, None] * ((K @ K.T) * D * M)
    Tinv = torch.linalg.inv(torch.eye(L, dtype=dt) + N)
    W = Tinv @ ((b * Gam)[:, None] * K)
    U0 = Tinv @ (b[:, None] * V)
    GL = torch.exp(G[-1])
    Kt = (GL / Gam)[:, None] * K
    return dict(W=W, U0=U0, A=GL * torch.eye(128, dtype=dt) - Kt.T @ W, B=Kt.T @ U0, Kn=K, G=G, Qn=qn[:C])


def main():
    torch.manual_seed(0)
    T = 256
    dt = torch.float64
    q, k = torch.randn(T, 128, dtype=dt), torch.randn(T, 3, 128, dtype=dt)
    v = torch.randn(T, 3, 64, dtype=dt)
    glog = -torch.rand(T, dtype=dt) * 0.3
    beta = torch.rand(T, 3, dtype=dt)
    o_r, X_r = sequential(q, k, v, glog, beta)
    for tf in (False, True):
        o_c, X_c = chunked(q, k, v, glog, beta, tf=tf)
        eo = ((o_c - o_r).norm() / o_r.norm()).item()
        ex = ((X_c - X_r).norm() / X_r.norm()).item()
        print(f"chunked (tf32={tf}): o relerr {eo:.2e}, state relerr {ex:.2e}")


if __name__ == "__main__":
    main()
