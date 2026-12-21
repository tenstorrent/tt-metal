# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Steer a full DSA indexer's top-k with the layer's input hidden states alone: no model-code change.

The indexer score is (reference/cpu_deepseek_v32/model.py:279-347, utils.py:91-123; device
ttnn/.../indexer_score/indexer_score_nanobind.cpp:30)::

    score[t, s] = sum_h w_h(t) * ReLU(q_h(t) . k(s))
    q_h(t) = RoPE_t(wq_b_h(RMSNorm(wq_a x_t)))             (RoPE on the first index_rope_dim dims; K3.1: none)
    k(s)   = RoPE_s(LayerNorm_{k_norm}(wk x_s))             (LayerNorm with weight and bias)
    w_h(t) = weights_proj_h(x_t) * H**-0.5 * D**-0.5        (no bias)

No weight has a per-position term: k_norm's bias is one vector added to every key, so it shifts every key of a query
by the same q.bias and cannot favour a position. The only position signal besides content is RoPE, which depends on
t - s and so cannot single out the chips that own fixed positions. What picks a key is therefore the content of the
hidden state written at that position. That content is the test's own input, so it can steer the picks:

* a unit marker ``u``: zero mean, zero on the RoPE dims, so neither k_norm's mean removal nor RoPE touches it;
* ``C`` = [wk ; g_h ; weights_proj], where g_h = wq_a^T (q_norm.weight * wq_b_h^T u) is the linear form whose sign
  is the sign of q_h . u (q_norm only rescales a row);
* a hidden row x = N + pinv(C) @ [a_k (sign * sqrt(D) u + eps z), a_q 1_H, a_w 1_H], where N is random noise with
  its C components removed. Then wk x is +-u (plus eps noise) by position, every head's query leans on +u, and every
  head's gate w_h is positive. Hot positions score sum_h w_h q_h.u > 0, cold ones ReLU(< 0) = 0;
* N keeps about 90% of the row's energy random, so the rest of the layer (MLA, MoE router) still sees a noisy input.

Everything runs on CPU through the repo's reference weights and modules (SparseMLAReference, random_mla_weights), with
the device's precision simulated: bf8 wq_a / wq_b / wk (indexer.py:138-142), bf8 index-key cache and bf8 queries
(indexer.py:1171-1217, Hadamard basis on GLM-5.3, natural basis on K3.1 whose index_hadamard is False).
"""

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference, random_mla_weights
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.utils import apply_rotary_emb, rotate_activation_cpu
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config
from models.demos.deepseek_v3_d_p.scripts.indexer_inject_poc.layout import StageLayout

SENTINEL = -1  # a slot with no causal key (never hit at a 200K depth)
PREFIX = 200 * 1024  # the soak's prefix (tests/test_mla.py:1381-1382, deep-200k+5k)

# The two prefill stages under test. Sparse MLA stripes its KVPE and index-key caches over every chip: chip s*tp+t
# holds rows [k*chunk + (s*tp+t)*chunk/(sp*tp), +chunk/(sp*tp)) of every chunk k (indexer_inject_poc/layout.py).
MESHES = {
    "8x4": StageLayout(sp=8, tp=4, chunk=5120),  # one galaxy, torus-xy-8x4
    "4x4": StageLayout(sp=4, tp=4, chunk=2560),  # a 4x4 [RING,RING] half-galaxy stage (run_4x4_stage_tests.sh)
}


@dataclass(frozen=True)
class ModelSpec:
    label: str
    layer: int
    config: Callable[[int], object]
    seed: int  # the soak tests' synthetic weight seed
    seed_source: str


MODELS = {
    "glm53-L6": ModelSpec(
        "GLM-5.3-L6",
        6,
        lambda n: glm_5_3_hf_config(max_seq=n),
        42 + 10 * 6,
        "tests/glm_synthetic_weights.py:53-56,97 (seed 42 + 10 * layer)",
    ),
    "k31-L3": ModelSpec(
        "Kimi-K3.1-L3",
        3,
        kimi_k3_1_hf_config,
        3,
        "tests/kimi_k3/synthetic.py:190-191 (seed = layer_idx)",
    ),
}


def bfp8(x: torch.Tensor, hadamard: bool = False) -> torch.Tensor:
    """bfloat8_b storage of ``x`` (16-wide groups along the last dim share an exponent), back in x's basis.

    The math of reference/cpu_deepseek_v32/model.py:190-206 (_bfp_index_keys, BFP8 branch), with the Hadamard
    rotation optional: GLM-5.3 stores index keys rotated, K3.1 does not (kimi_k3_1_config.py:53-55)."""
    y = rotate_activation_cpu(x.float()) if hadamard else x.float()
    groups = y.bfloat16().float().unflatten(-1, (-1, 16))
    fraction, exponent = torch.frexp(groups.abs())
    shared = exponent.masked_fill(groups == 0, -126).amax(dim=-1, keepdim=True)
    magnitude = torch.floor(torch.ldexp((fraction * 128).floor(), exponent - shared) + 0.5)
    y = torch.ldexp(magnitude * groups.sign(), shared - 7).flatten(-2)
    return rotate_activation_cpu(y) if hadamard else y


@dataclass
class IndexerLayer:
    """One full-indexer layer's indexer, on the soak's synthetic weights, computed as the device computes it."""

    model: str
    total_len: int
    device_precision: bool = True
    ref: SparseMLAReference = field(init=False)

    def __post_init__(self):
        spec = MODELS[self.model]
        self.spec = spec
        self.cfg = spec.config(self.total_len)
        self.ref = SparseMLAReference(self.cfg, random_mla_weights(self.cfg, seed=spec.seed), seq_len=self.total_len)
        mla, idx = self.ref._mla, self.ref._mla.indexer
        self.idx, self.mla = idx, mla
        self.H, self.D, self.rope = idx.n_heads, idx.head_dim, idx.rope_head_dim
        self.topk = idx.index_topk
        self.hadamard = getattr(self.cfg, "index_hadamard", True)
        self.freqs = self.ref._freqs
        q = (lambda w: bfp8(w)) if self.device_precision else (lambda w: w.float())
        self.w_qa = q(mla.wq_a.weight.detach())
        self.w_qb = q(idx.wq_b.weight.detach())
        self.w_k = q(idx.wk.weight.detach())
        self.w_proj = idx.weights_proj.weight.detach().float()
        self.qn_w, self.qn_eps = mla.q_norm.weight.detach().float(), mla.q_norm.eps
        self.kn_w, self.kn_b, self.kn_eps = idx.k_norm.weight.detach(), idx.k_norm.bias.detach(), idx.k_norm.eps
        self.gate_scale = self.H**-0.5 * self.D**-0.5

    # -- the layer ------------------------------------------------------------------------------------------------
    def _rope(self, t: torch.Tensor, pos0: int) -> torch.Tensor:
        """t [L, n, D]: RoPE on the first ``rope`` dims at positions pos0.. (model.py:300-310)."""
        if self.rope == 0:
            return t
        pe, nope = torch.split(t, [self.rope, self.D - self.rope], dim=-1)
        f = self.freqs[pos0 : pos0 + t.shape[0]]
        pe = apply_rotary_emb(pe.unsqueeze(0), f, interleaved=self.idx.rope_interleave).squeeze(0)
        return torch.cat([pe, nope], dim=-1)

    def _store(self, t: torch.Tensor) -> torch.Tensor:
        return bfp8(t, self.hadamard) if self.device_precision else t.bfloat16().float()

    @torch.no_grad()
    def keys(self, x: torch.Tensor, pos0: int) -> torch.Tensor:
        """Index-cache rows for hidden rows x [L, hidden] at positions pos0..: wk, k_norm, RoPE, bf8 (write_k)."""
        k = (x.bfloat16().float() @ self.w_k.T).bfloat16().float()
        k = F.layer_norm(k, (self.D,), self.kn_w, self.kn_b, self.kn_eps)
        return self._store(self._rope(k.unsqueeze(1), pos0).squeeze(1))

    @torch.no_grad()
    def queries(self, x: torch.Tensor, pos0: int) -> tuple[torch.Tensor, torch.Tensor]:
        """q [L, H, D] (bf8) and gates w [L, H] for hidden rows x at positions pos0.."""
        xb = x.bfloat16().float()
        a = (xb @ self.w_qa.T).bfloat16().float()
        qr = (a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + self.qn_eps) * self.qn_w).bfloat16().float()
        q = (qr @ self.w_qb.T).bfloat16().float().view(-1, self.H, self.D)
        w = (xb @ self.w_proj.T) * self.gate_scale
        return self._store(self._rope(q, pos0)), w

    @torch.no_grad()
    def topk_rows(self, q, w, keys, row_pos: torch.Tensor, k: int | None = None, block: int = 32) -> torch.Tensor:
        """Causal top-k key positions for query rows at ``row_pos`` against keys[0:end] (indexer_score + top-k)."""
        k = k or self.topk
        out = torch.empty(q.shape[0], k, dtype=torch.long)
        cols = torch.arange(keys.shape[0])
        for b0 in range(0, q.shape[0], block):
            b1 = min(q.shape[0], b0 + block)
            s = (q[b0:b1].reshape(-1, self.D) @ keys.T).relu_().view(b1 - b0, self.H, -1)
            score = torch.bmm(w[b0:b1].unsqueeze(1), s).squeeze(1)
            score.masked_fill_(cols.unsqueeze(0) > row_pos[b0:b1].unsqueeze(1), float("-inf"))
            val, ind = score.topk(k, dim=-1)
            out[b0:b1] = torch.where(torch.isinf(val), torch.full_like(ind, SENTINEL), ind)
        return out


@dataclass
class Steer:
    """The hidden-row construction of the module docstring, for one layer."""

    layer: IndexerLayer
    seed: int = 7
    key_amp: float = 1.0  # pre-norm key marker, per element, in units of a random row's wk x std
    key_noise: float = 0.3  # relative spread of the keys around +-u (picks among hot keys follow it)
    q_amp: float = 3.0  # each head's q.u, in units of its natural std
    w_amp: float = 3.0  # each head's gate, in units of its natural std

    def __post_init__(self):
        L = self.layer
        g = torch.Generator().manual_seed(self.seed)
        nope = L.D - L.rope
        signs = torch.ones(nope)
        signs[torch.randperm(nope, generator=g)[: nope // 2]] = -1
        u = torch.zeros(L.D, dtype=torch.float64)
        u[L.rope :] = signs.double() / nope**0.5  # unit, zero mean, zero on the RoPE dims
        self.u = u
        # Host-side (bf16) weights: what a test can read. The layer may run bf8-rounded copies (device precision).
        w_qa = L.mla.wq_a.weight.detach().double()
        w_qb = L.idx.wq_b.weight.detach().double().view(L.H, L.D, -1)
        w_k = L.idx.wk.weight.detach().double()
        w_proj = L.idx.weights_proj.weight.detach().double()
        g_rows = torch.einsum("hdr,d->hr", w_qb, u) * L.qn_w.double()  # [H, q_lora]: u^T wq_b_h * gamma
        g_rows = g_rows @ w_qa  # [H, hidden]
        C = torch.cat([w_k, g_rows, w_proj])  # [D + 2H, hidden]
        self.C = C
        self.pinv = torch.linalg.pinv(C)  # [hidden, D + 2H]
        self.basis, _ = torch.linalg.qr(C.T)  # row space of C, [hidden, D + 2H]
        hidden = C.shape[1]
        # Natural std of each constrained form on a unit-variance random row: the row norms of C.
        self.k_std = float(w_k.norm(dim=1).mean())
        self.q_std = g_rows.norm(dim=1)
        self.w_std = w_proj.norm(dim=1)
        self.hidden = hidden

    def rows(self, signs: torch.Tensor, seed: int) -> torch.Tensor:
        """Hidden rows (unit RMS, as after the block's attention RMSNorm) whose keys carry ``signs`` (+1 hot, -1 cold)."""
        L, n = self.layer, signs.shape[0]
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(n, self.hidden, generator=g, dtype=torch.float64)
        noise -= (noise @ self.basis) @ self.basis.T  # remove every component the indexer reads
        z = torch.randn(n, L.D, generator=g, dtype=torch.float64)
        key = self.key_amp * self.k_std * (signs.double().unsqueeze(1) * L.D**0.5 * self.u + self.key_noise * z)
        target = torch.cat(
            [key, (self.q_amp * self.q_std).expand(n, -1), (self.w_amp * self.w_std).expand(n, -1)], dim=1
        )
        x = noise + target @ self.pinv.T
        return (x / x.pow(2).mean(-1, keepdim=True).sqrt()).float()

    def energy_split(self, seed: int = 0) -> dict:
        """Share of a steered row's energy in the random part (what MLA and the MoE router mostly see)."""
        x = self.rows(torch.ones(256), seed).double()
        steered = (x @ self.basis) @ self.basis.T
        return {"steered_energy": float(steered.pow(2).sum() / x.pow(2).sum())}


def natural_rows(n: int, hidden: int, seed: int, kind: str = "normal", profile_seed: int = 99) -> torch.Tensor:
    """Unsteered soak input rows (the attention norm's output).

    normal: seeded unit-RMS normal rows. rmsnorm: the router experiment's outlier input
    (scripts/routing_bias_experiment/routing_bias.py:129-145 on mbezulj/moe-router-bias-exp): lognormal channel
    scales (sigma 0.5), 8 channels x20, RMSNorm (eps 1e-5) times a norm weight drawn like
    tests/glm_synthetic_weights.py:22-23. The channel profile is fixed per run (profile_seed); rows vary by seed."""
    x = torch.randn(n, hidden, generator=torch.Generator().manual_seed(seed))
    if kind == "rmsnorm":
        g = torch.Generator().manual_seed(profile_seed)
        scale = torch.exp(0.5 * torch.randn(hidden, generator=g))
        scale[torch.randperm(hidden, generator=g)[:8]] *= 20.0
        norm_w = torch.randn(hidden, generator=g) * 0.1 + 1.0
        x = x * scale
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * norm_w
    assert kind == "normal", kind
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


def hot_signs(layout: StageLayout, pos: torch.Tensor, hot: list[int]) -> torch.Tensor:
    own = (pos % layout.chunk) // layout.stripe_rows
    return torch.where(torch.isin(own, torch.tensor(hot)), 1.0, -1.0)


@torch.no_grad()
def run_case(
    layer: IndexerLayer,
    layout: StageLayout,
    pattern: str,
    *,
    prefix: int = PREFIX,
    steer: Steer | None = None,
    query_stride: int = 1,
    block_rows: int = 8192,
    seed: int = 2026,
    topk: int | None = None,
    kbias: float = 4.0,
) -> dict:
    """Keys for [0, prefix + chunk) from hidden rows, then the chunk's queries and their top-k.

    pattern: ``nat-normal`` / ``nat-rmsnorm`` (random rows, today's soak), ``avg-steered`` (every key hot: the
    picks follow key noise), ``hot-<chip>`` (one chip's keys hot), or ``wonly-kbias-<chip>``: the weights-only
    attempt, random rows and a k_norm bias of ``kbias`` * sqrt(D) * u (no hidden-state steering)."""
    end = prefix + layout.chunk
    assert prefix % layout.chunk == 0 and end <= layer.total_len
    hidden = layer.mla.wq_a.weight.shape[1]
    hot = [int(pattern.rsplit("-", 1)[1])] if pattern.startswith(("hot-", "wonly-")) else None

    def make(pos0, n, s):
        pos = torch.arange(pos0, pos0 + n)
        if pattern.startswith("nat-"):
            return natural_rows(n, hidden, s, kind=pattern[4:])
        if pattern.startswith("wonly-"):
            return natural_rows(n, hidden, s)
        signs = torch.ones(n) if pattern == "avg-steered" else hot_signs(layout, pos, hot)
        return steer.rows(signs, s)

    saved_bias = layer.kn_b
    if pattern.startswith("wonly-kbias"):
        layer.kn_b = (kbias * layer.D**0.5 * steer.u).float()
    try:
        return _run(layer, layout, make, prefix, end, hidden, query_stride, block_rows, seed, topk, hot)
    finally:
        layer.kn_b = saved_bias


def _run(layer, layout, make, prefix, end, hidden, query_stride, block_rows, seed, topk, hot):
    keys = torch.empty(end, layer.D)
    xq = torch.empty(layout.chunk, hidden)
    for b0 in range(0, end, block_rows):
        n = min(block_rows, end - b0)
        x = make(b0, n, seed + b0)
        keys[b0 : b0 + n] = layer.keys(x, b0)
        lo, hi = max(b0, prefix), min(b0 + n, end)
        if lo < hi:  # the chunk's own rows: they write their keys and then query
            xq[lo - prefix : hi - prefix] = x[lo - b0 : hi - b0]
    q, w = layer.queries(xq, prefix)
    rows = torch.arange(0, layout.chunk, query_stride)
    q, w = q[rows], w[rows]
    pos = prefix + rows
    top = layer.topk_rows(q, w, keys, pos, k=topk)
    return summarize(top, layout, pos, hot, w)


def expected_chip_share(layout: StageLayout, pos: torch.Tensor) -> torch.Tensor:
    """Per-chip pick share if every row picked uniformly among its causal keys (positions <= its own)."""
    chunk0 = int(pos[0]) - int(pos[0]) % layout.chunk
    j = (pos - chunk0 + 1).unsqueeze(1)  # causal keys of the row inside its own chunk
    starts = torch.arange(layout.num_chips) * layout.stripe_rows
    in_chunk = (j - starts).clamp(0, layout.stripe_rows)
    per_row = (chunk0 // layout.num_chips + in_chunk).double() / (pos + 1).double().unsqueeze(1)
    return per_row.mean(0)


def summarize(top: torch.Tensor, layout: StageLayout, pos: torch.Tensor, hot: list[int] | None, gates) -> dict:
    valid = top != SENTINEL
    own = (top.clamp(min=0) % layout.chunk) // layout.stripe_rows
    counts = torch.bincount(own[valid], minlength=layout.num_chips)
    total = int(valid.sum())
    share = counts.double() / total
    expected = expected_chip_share(layout, pos)
    stat = float(((counts.double() - total * expected) ** 2 / (total * expected)).sum())
    dist = (pos.unsqueeze(1) - top)[valid].double()  # how far back each pick is
    causal_n = (pos + 1).double()

    def uniform_share(w):  # expected share of picks within w positions back (or of the first w positions)
        return float((torch.clamp(causal_n, max=w) / causal_n).mean())

    bins = torch.bucketize(top[valid].double() / int(pos[0]), torch.linspace(0, 1, 11)[1:-1])
    deciles = torch.bincount(bins, minlength=10).double() / total
    out = {
        "rows": int(top.shape[0]),
        "picks": total,
        "sentinel": int((~valid).sum()),
        "causal": bool(((top <= pos.unsqueeze(1)) | ~valid).all()),
        "chip_share_min_pct": round(100 * float(share.min()), 3),
        "chip_share_max_pct": round(100 * float(share.max()), 3),
        "chip_share_even_pct": round(100 / layout.num_chips, 3),
        "max_over_mean": round(float(share.max() * layout.num_chips), 4),
        "max_over_min": round(float(share.max() / share.min()), 3) if float(share.min()) > 0 else None,
        "max_dev_from_uniform_pct": round(100 * float((share / expected - 1).abs().max()), 3),
        "chi2": round(stat, 1),
        "chi2_dof": layout.num_chips - 1,
        # survival function of chi2(dof): Q(dof / 2, stat / 2). Picks are not independent draws (2048 distinct
        # per row, rows share keys), so read p as a flag and max_dev_from_uniform_pct as the size.
        "chi2_p": float(
            torch.special.gammaincc(
                torch.tensor((layout.num_chips - 1) / 2.0, dtype=torch.float64),
                torch.tensor(stat / 2, dtype=torch.float64),
            )
        ),
        "per_chip_picks": counts.tolist(),
        "gate_min": round(float(gates.min()), 5),
        "gate_neg_pct": round(100 * float((gates < 0).double().mean()), 2),
        # picks inside the chunk being prefilled (the rest come from the prefix), and their uniform expectation
        "in_chunk_pct": round(100 * float((top[valid] >= int(pos[0])).double().mean()), 3),
        "recent512_pct": round(100 * float((dist < 512).double().mean()), 3),
        "recent512_uniform_pct": round(100 * uniform_share(512), 3),
        "recent_chunk_pct": round(100 * float((dist < layout.chunk).double().mean()), 3),
        "recent_chunk_uniform_pct": round(100 * uniform_share(layout.chunk), 3),
        "sink128_pct": round(100 * float((top[valid] < 128).double().mean()), 4),
        "sink128_uniform_pct": round(100 * uniform_share(128), 4),
        "decile_share_pct": [round(100 * float(d), 2) for d in deciles],
    }
    if hot is not None:
        on_hot = torch.isin(own, torch.tensor(hot)) & valid
        out["hot_chips"] = hot
        out["containment_pct"] = round(100 * float(on_hot.sum()) / total, 4)
        out["rows_fully_contained"] = int((on_hot | ~valid).all(dim=1).sum())
    return out
