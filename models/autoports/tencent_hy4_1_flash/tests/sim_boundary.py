"""CPU check of two design ideas against the fp32 goldens (no device).

1. One round per layer boundary. After the attention output `o` is reduced, every owner core computes partial sums over
   its slice; the root turns the summed scalars into: norm scale c, new stream s_i += post_i * c * (o*w), next mix weights
   and the next input norm. No second reduce.  Scalars: <o,o>, <a,a>, <s_i,a>, F_ki.a  with a = o*w (1 + 1 + 4 + 32).
   Carried from the previous boundary: G_ij = <s_i,s_j>, M_k = sum_i F_ki.s_i.
   The norm of the collapsed vector needs its elementwise weight only after the norm, so it is rms(sum pre_i s_i).
2. Attention scores without subtracting the maximum: exp in fp32 overflows above 88.
"""
import sys
import torch
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint, load_cfg

torch.set_num_threads(4)
ck = Checkpoint()
w = lambda n: ck.raw(n).float()
EPS = 1e-5


def rel(a, b):
    e = (a - b).norm(dim=-1) / b.norm(dim=-1)
    return f"mean {e.mean():.1e} max {e.max():.1e}"


def mix(M, tr, base, scale, n):
    """M [T, 8] = F.s, tr = sum of squares of all streams"""
    m = M * torch.rsqrt(tr[:, None] / n + EPS)
    return torch.sigmoid(m[:, :4] * scale[0] + base[:4]) + 1e-6, 2 * torch.sigmoid(m[:, 4:] * scale[1] + base[4:]) + 1e-6


def boundary(g, l):
    p = f"model.layers.{l}."
    s, D = g.resid_in(l), 3072
    if l in (1, 11, 21, 31):
        s = s + g.stage(l, "engram_add")
    f = lambda t: (w(p + t + ".hc_pre.hc_fn"), w(p + t + ".hc_pre.hc_base"), w(p + t + ".hc_pre.hc_scale"))
    Fa, ba, sa = f("hc_attn_layer")
    F, b, sc = f("hc_mlp_layer")
    G = torch.einsum("tid,tjd->tij", s, s)
    M0 = torch.einsum("kid,tid->tk", Fa.view(8, 4, D), s)
    M = torch.einsum("kid,tid->tk", F.view(8, 4, D), s)
    pre, post = mix(M0, G.diagonal(dim1=1, dim2=2).sum(-1), ba, sa, 4 * D)
    x = torch.einsum("ti,tid->td", pre * torch.rsqrt(torch.einsum("ti,tij,tj->t", pre, G, pre) / D + EPS)[:, None], s) * w(p + "input_layernorm.weight")
    print(f"layer {l} attn_in  (norm from the Gram matrix): {rel(x, g.stage(l, 'attn_in'))}")
    o = g.stage(l, "o_proj")
    a = o * w(p + "self_attn.post_proj_norm.weight")
    oo, aa, sa_ = (o * o).sum(-1), (a * a).sum(-1), torch.einsum("tid,td->ti", s, a)
    Fd = torch.einsum("kid,td->tki", F.view(8, 4, D), a)
    # root
    c = torch.rsqrt(oo / D + EPS)
    u = post * c[:, None]  # s_i' = s_i + u_i a
    G2 = G + u[:, :, None] * sa_[:, None, :] + sa_[:, :, None] * u[:, None, :] + u[:, :, None] * u[:, None, :] * aa[:, None, None]
    M2 = M + torch.einsum("tki,ti->tk", Fd, u)
    pre2, post2 = mix(M2, G2.diagonal(dim1=1, dim2=2).sum(-1), b, sc, 4 * D)
    q = torch.einsum("ti,tij,tj->t", pre2, G2, pre2)
    k = pre2 * torch.rsqrt(q / D + EPS)[:, None]
    # owners
    s2 = s + u[..., None] * a[:, None]
    y = torch.einsum("ti,tid->td", k, s2) * w(p + "post_attention_layernorm.weight")
    print(f"layer {l} resid_mid: {rel(s2.flatten(1), g.stage(l, 'resid_mid').flatten(1))}")
    print(f"layer {l} ffn_in   (one round): {rel(y, g.stage(l, 'ffn_in'))}, post weights max abs err {(post2 - g.stage(l, 'ffn_hc_post_w')).abs().max():.1e}")
    amp = torch.einsum("ti,tii,ti->t", pre2, G2, pre2) / q
    print(f"layer {l} cancellation in the collapsed norm (1 = none): max {amp.max():.1f}")


def scores(g, l):
    p = f"model.layers.{l}.self_attn."
    q, lat, kr = g.stage(l, "q"), g.stage(l, "latent"), g.stage(l, "k_rot")
    H, T = q.shape[1], min(len(q), 1024)
    Wk = w(p + "kv_b_proj.weight").view(H, 448, 512)[:, :192]
    sink = w(p + "learnable_sink_param")
    qv = torch.einsum("thk,hkl->thl", q[:T, :, :192], Wk)
    s = (torch.einsum("thl,ul->thu", qv, lat[:T]) + torch.einsum("thr,ur->thu", q[:T, :, 192:], kr[:T])) / 16
    d = torch.arange(T)[:, None] - torch.arange(T)[None]
    s = s.masked_fill(~((d >= 0) & ((d < 512) if l not in (1, 5) and l % 4 != 1 and l else (d >= 0)))[:, None], float("-inf"))
    m = s.amax(-1)
    print(f"layer {l} scores: per-head max in [{m.min():.1f}, {m.max():.1f}], sink in [{sink.min():.2f}, {sink.max():.2f}], "
          f"largest log of the denominator {torch.logaddexp(s.logsumexp(-1), sink[None]).max():.1f} (fp32 limit 88)")


if __name__ == "__main__":
    for t in sys.argv[1:] or ("reason", "code"):
        g = Golden(t)
        print(f"== {t}, {len(g.tokens)} tokens")
        for l in (0, 1, 2, 5, 11):
            boundary(g, l); scores(g, l)
