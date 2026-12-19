"""CPU emulation of the legacy chunked SDPA online softmax numerics on real Gemma4 full-layer q/k/v (window1536 layer 5,
fp32 goldens): running output O and the max/correction stats in bf16 (stock: im_df = stats_df = Float16_b) against fp32
state (TTNN_NANBEIGE_PRECISION: SDPA_FP32_ONLINE_STATE), K chunk 128, scores and row sum in fp32. Longer contexts are
emulated by repeating the 1536 keys (numerics only). Reports rel. L2 error and gain <o, o_ref>/|o_ref|^2 of the output."""
import sys

import torch

torch.set_num_threads(4)
G = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short/window1536/layer_05.pt"
d = torch.load(G, weights_only=False)["intermediates"]
q = d["q_after_norm_rope"].permute(1, 0, 2).double()  # [16, S, 512]
k = d["k_after_norm_rope"][:, 0].double()  # [S, 512]
v = d["v_after_norm"][:, 0].double()


def bf(x, mode):
    if mode == "rne":
        return x.float().to(torch.bfloat16).double()
    if mode == "trunc":
        i = x.float().contiguous().view(torch.int32) & ~0xFFFF
        return i.view(torch.float32).double()
    return x


def tf32(x):
    i = x.float().contiguous().view(torch.int32) & ~0x1FFF
    return i.view(torch.float32).double()


def run(qs, K, V, qpos, state, rnd, kc=128):
    """qs [H, n, D] at absolute positions qpos [n]; causal over K [N, D]."""
    H, n, D = qs.shape
    qb, Kb, Vb = bf(qs, "rne"), bf(K, "rne"), bf(V, "rne")
    m = torch.full((H, n, 1), -1e30, dtype=torch.float64)
    l = torch.zeros(H, n, 1, dtype=torch.float64)
    O = torch.zeros(H, n, D, dtype=torch.float64)
    last = int(qpos.max())
    for j0 in range(0, last + 1, kc):
        Kj, Vj = Kb[j0 : j0 + kc], Vb[j0 : j0 + kc]
        S = (qb @ Kj.T).float().double()  # fp32 scores
        kp = torch.arange(j0, j0 + Kj.shape[0])
        S = S.masked_fill(kp[None, None, :] > qpos[None, :, None], float("-inf"))
        mn = torch.maximum(m, S.amax(-1, keepdim=True))
        live = mn > -1e29
        if state == "bf16":
            mn = bf(mn, "rne")
        P = torch.exp(S - mn).nan_to_num(0.0).float().double()
        c = torch.exp(m - mn).float().double()
        if state == "bf16":
            c = bf(c, "rne")
        l = c * l + P.sum(-1, keepdim=True).float().double()
        O = c * O + tf32(P) @ Vj
        if state == "bf16":
            O = bf(O, rnd)
        else:
            O = O.float().double()
        m = torch.where(live, mn, m)
    return bf(O / l, "rne")


def ref(qs, K, V, qpos):
    S = qs @ K.T
    kp = torch.arange(K.shape[0])
    S = S.masked_fill(kp[None, None, :] > qpos[None, :, None], float("-inf"))
    return torch.softmax(S, -1) @ V


def stats(o, r):
    e = (o - r).flatten()
    rr = r.flatten()
    return float(e.norm() / rr.norm()), float((o.flatten() @ rr) / (rr @ rr))


S0 = k.shape[0]
for reps in [int(a) for a in (sys.argv[1:] or ["1", "4", "16"])]:
    K, V = k.repeat(reps, 1), v.repeat(reps, 1)
    N = K.shape[0]
    qpos = torch.arange(N - 64, N)  # the last 64 positions: every K chunk before them is walked
    qs = q[:, S0 - 64 :]
    r = ref(qs, K, V, qpos)
    out = {"keys": N, "chunks": -(-N // 128)}
    for name, st, rnd in (
        ("fp32_state", "fp32", None),
        ("bf16_state_rne", "bf16", "rne"),
        ("bf16_state_trunc", "bf16", "trunc"),
    ):
        e, g = stats(run(qs, K, V, qpos, st, rnd), r)
        out[name] = f"relL2 {e:.2e} gain {g:.5f}"
    print(out, flush=True)
