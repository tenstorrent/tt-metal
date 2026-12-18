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


def tri_inverse(N, mm):
    """(I + N)^-1 for a strictly lower triangular 32 x 32 N by recursive halving (stable: every step uses true
    inverses of the diagonal sub-blocks, unlike the doubling product of powers of N, whose terms grow like binomial
    coefficients when the keys are aligned): Inv_2k = Inv_k - Inv_k (N * M_k) Inv_k, M_k the (lower) off-diagonal
    k-blocks of each 2k-block."""
    n = N.shape[0]
    r = torch.arange(n)
    inv = torch.eye(n, dtype=N.dtype)
    k = 1
    while k < n:
        Mk = ((r[:, None] // (2 * k)) == (r[None, :] // (2 * k))) & ((r[:, None] // k) > (r[None, :] // k))
        inv = inv - mm(mm(inv, N * Mk.to(N.dtype)), inv)
        k *= 2
    return inv


def masks_k(n=32):
    r = torch.arange(n)
    out = []
    k = 1
    while k < n:
        out.append((((r[:, None] // (2 * k)) == (r[None, :] // (2 * k))) & ((r[:, None] // k) > (r[None, :] // k))).float())
        k *= 2
    return out


def chunked_t(q, k, v, glog, beta, C=32, S0=None, tf=False):
    """The device order of work (t-major rows r = 3t + j, so the sub-step order is the row order and the WY matrix is
    block lower triangular in 32-row tiles): diagonal tiles inverted by recursive halving (tri_inverse), off-diagonal
    tiles by block forward substitution; the log decay clamped at -60 as on the device."""
    T = q.shape[0]
    dt = q.dtype
    rnd = tf32 if tf else (lambda x: x)
    mm = (lambda a, b: rnd(a) @ rnd(b))
    glog = glog.clamp(min=-60.0)
    qn, kn = l2n(q) * 128 ** -0.5, l2n(k)
    L = 3 * C
    X = torch.zeros(128, 64, dtype=dt) if S0 is None else S0.clone()
    Xlo = torch.zeros_like(X)
    o = torch.zeros(T, 64, dtype=dt)
    for c0 in range(0, T, C):
        K = kn[c0:c0 + C].reshape(L, 128)  # t-major
        V = v[c0:c0 + C].reshape(L, 64)
        b = beta[c0:c0 + C].reshape(L)
        G = torch.cumsum(glog[c0:c0 + C], 0)
        Gr = G.repeat_interleave(3)
        D = torch.exp((Gr[:, None] - Gr[None, :]).clamp(max=0)) * torch.tril(torch.ones(L, L, dtype=dt), -1)
        N = b[:, None] * (mm(K, K.T) * D)
        Ti = torch.zeros(L, L, dtype=dt)
        blk = lambda X_, i, j: X_[32 * i:32 * i + 32, 32 * j:32 * j + 32]  # noqa: E731
        for i in range(3):
            Ti[32 * i:32 * i + 32, 32 * i:32 * i + 32] = tri_inverse(blk(N, i, i), mm)
        T00, T11, T22 = blk(Ti, 0, 0).clone(), blk(Ti, 1, 1).clone(), blk(Ti, 2, 2).clone()
        T10 = -mm(T11, mm(blk(N, 1, 0), T00))
        T21 = -mm(T22, mm(blk(N, 2, 1), T11))
        T20 = -mm(T22, mm(blk(N, 2, 0), T00) + mm(blk(N, 2, 1), T10))
        Ti[32:64, 0:32], Ti[64:96, 32:64], Ti[64:96, 0:32] = T10, T21, T20
        Gam = torch.exp(Gr)
        W = mm(Ti, (b * Gam)[:, None] * K)
        U0 = mm(Ti, b[:, None] * V)
        GL = torch.exp(G[-1])
        Kt = torch.exp(G[-1] - Gr)[:, None] * K
        A = GL * torch.eye(128, dtype=dt) - mm(Kt.T, W)
        B = mm(Kt.T, U0)
        U = U0 - (mm(W, X) + mm(W, Xlo) if tf else W @ (X + Xlo))
        Q = qn[c0:c0 + C]
        t = torch.arange(C)
        Mq = (torch.arange(L)[None, :] <= 3 * t[:, None] + 2).to(dt)
        E = torch.exp((G[:, None] - Gr[None, :]).clamp(max=0)) * Mq
        QK = mm(Q, K.T) * E
        o[c0:c0 + C] = torch.exp(G)[:, None] * (mm(Q, X) + mm(Q, Xlo) if tf else Q @ (X + Xlo)) + mm(QK, U)
        if tf:
            Xn = mm(A, X) + mm(A, Xlo) + B
            X = tf32(Xn)
            Xlo = Xn - X
        else:
            X = A @ X + B
    return o, X + Xlo


def chunk_parts(q, k, v, glog, beta, C=32):
    """Exact intermediates of the first chunk (zero state) in the device's t-major row order (chunked_t): dict of
    W [L,128], U0 [L,64], A [128,128], B [128,64], Kn [L,128], G [C]."""
    qn, kn = l2n(q) * 128 ** -0.5, l2n(k)
    dt = q.dtype
    L = 3 * C
    glog = glog.clamp(min=-60.0)
    K = kn[:C].reshape(L, 128)
    V = v[:C].reshape(L, 64)
    b = beta[:C].reshape(L)
    G = torch.cumsum(glog[:C], 0)
    Gr = G.repeat_interleave(3)
    D = torch.exp((Gr[:, None] - Gr[None, :]).clamp(max=0)) * torch.tril(torch.ones(L, L, dtype=dt), -1)
    N = b[:, None] * ((K @ K.T) * D)
    Tinv = torch.linalg.inv(torch.eye(L, dtype=dt) + N)
    W = Tinv @ ((b * torch.exp(Gr))[:, None] * K)
    U0 = Tinv @ (b[:, None] * V)
    Kt = torch.exp(G[-1] - Gr)[:, None] * K
    return dict(W=W, U0=U0, A=torch.exp(G[-1]) * torch.eye(128, dtype=dt) - Kt.T @ W, B=Kt.T @ U0, Kn=K, G=G,
                Qn=qn[:C])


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
