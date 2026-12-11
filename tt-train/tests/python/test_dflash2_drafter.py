# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFlash 2 drafter's training path (``ttml.models.dflash2``) against torch.

Ops first (autograd concat/slice, RoPE at per-row positions, SDPA with unequal query and key lengths under a
``[1, 1, Sq, Sk]`` mask, the device-built block mask), then a small drafter: its loss and every trainable gradient
against an independent torch model that runs each block on its own (its own context window, rotate-half RoPE, upstream
weight layout), and gradient accumulation into AdamW steps.

Runs on one device, or with ``DFLASH2_TEST_TP=<n>`` on a ``(1, n)`` mesh whose axis ``"tp"`` holds the tensor-parallel
layout.
"""

import math
import os

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import ttnn
import ttml
from ttml.models import dflash2
import ttml.models.dflash2.tap_ingest  # noqa: F401  (dflash2.tap_ingest)

pytestmark = pytest.mark.requires_device

BF16 = ttnn.DataType.BFLOAT16
FP32 = ttnn.DataType.FLOAT32
TILE = ttnn.Layout.TILE
TP = int(os.environ.get("DFLASH2_TEST_TP", "1"))
DP = int(os.environ.get("DFLASH2_TEST_DP", "1"))
MIN_PCC = 0.99
REL_OF_MAX = 3e-2


@pytest.fixture(scope="module", autouse=True)
def _device():
    mgd_dir = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "mgd")
    if DP > 1:
        # DP x TP on a galaxy: (DP, TP) with rings on both axes, tt-train's galaxy descriptor.
        mgd, mesh = f"bh_galaxy_{DP}_{TP}_ring_ring.textproto", ttml.Mesh((DP, TP), ("dp", "tp"))
    elif TP > 1:
        # TP over a (TP, 1) ring.
        mgd, mesh = f"bh_{TP}_1_ring_ring.textproto", ttml.Mesh((TP, 1), ("tp", "dp"))
    else:
        mgd, mesh = None, None
    if mesh is not None:
        path = os.path.join(mgd_dir, mgd)
        if "TT_MESH_GRAPH_DESC_PATH" not in os.environ and os.path.isfile(path):
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = os.path.abspath(path)
        ttml.open_device_mesh(mesh, num_command_queues=dflash2.tap_ingest.command_queues())
    yield
    if mesh is not None:
        ttml.close_device_mesh()


@pytest.fixture(autouse=True)
def _reset_graph():
    yield
    ttml.autograd.AutoContext.get_instance().reset_graph()


def _composer():
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    return ttml.core.distributed.concat_mesh_to_tensor_composer(dev, 0) if TP * DP > 1 else None


def _np(t: ttnn.Tensor) -> np.ndarray:
    """A replicated device tensor as numpy (device 0's copy on a mesh)."""
    comp = _composer()
    a = ttnn.to_torch(t, mesh_composer=comp).float().numpy() if comp else ttnn.to_torch(t).float().numpy()
    return a[: a.shape[0] // (TP * DP)] if comp else a


def _every_device(t: ttnn.Tensor) -> np.ndarray:
    """Every device's copy of ``t``, stacked on dim 0."""
    comp = _composer()
    return ttnn.to_torch(t, mesh_composer=comp).float().numpy() if comp else ttnn.to_torch(t).float().numpy()


def _sharded_np(t: ttnn.Tensor, dim: int) -> np.ndarray:
    """A tensor sharded on ``dim`` over TP, reassembled."""
    if TP == 1:
        return ttnn.to_torch(t).float().numpy()
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    comp = ttml.core.distributed.concat_mesh_to_tensor_composer(dev, dim)
    return ttnn.to_torch(t, mesh_composer=comp).float().numpy()


def _tt(a, requires_grad=True):
    t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(a, dtype=np.float32), TILE, BF16)
    t.set_requires_grad(requires_grad)
    return t


def _bf16(shape, scale=1.0, g=None):
    return ((torch.rand(shape, generator=g) * 2 - 1) * scale).to(torch.bfloat16).to(torch.float32)


def _close(actual, expected, what, min_pcc=MIN_PCC, rel_of_max=REL_OF_MAX):
    expected = expected.detach().numpy() if isinstance(expected, torch.Tensor) else np.asarray(expected)
    actual = np.asarray(actual).reshape(expected.shape)
    tol = rel_of_max * np.abs(expected).max()
    err = np.abs(actual - expected).max()
    pcc = np.corrcoef(actual.ravel(), expected.ravel())[0, 1]
    print(f"[pcc] {what}: pcc {pcc:.6f} (min {min_pcc}), max err {err:.4g} (tol {tol:.4g})")
    assert pcc > min_pcc and err <= tol, f"{what}: pcc {pcc:.5f}, max err {err:.4g} (tol {tol:.4g})"


def _backward(out, grad_np):
    out.set_grad_from_tensor(_tt(grad_np, requires_grad=False))
    out.backward(False)


# --- ops -------------------------------------------------------------------------------------------------------------


def test_concat_slice():
    g = torch.Generator().manual_seed(0)
    a, b = _bf16((1, 1, 64, 96), g=g).requires_grad_(), _bf16((1, 1, 32, 96), g=g).requires_grad_()
    out = torch.cat([a, b], 2)[:, :, 16:80]
    grad = _bf16(out.shape, g=g)
    out.backward(grad)

    a_t, b_t = _tt(a.detach()), _tt(b.detach())
    out_t = ttml.ops.reshape.slice(ttml.ops.reshape.concat([a_t, b_t], 2), 2, 16, 80)
    _close(_np(out_t.get_value()), out, "concat+slice out", 0.9999)
    _backward(out_t, grad)
    _close(_np(a_t.get_grad()), a.grad, "grad a", 0.9999)
    _close(_np(b_t.get_grad()), b.grad, "grad b", 0.9999)


def _rope_interleaved(x, pos, theta):
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = pos[:, None].double() * inv[None, :]
    cos, sin = ang.cos().float(), ang.sin().float()
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


def test_rope_at_positions():
    g = torch.Generator().manual_seed(1)
    pos = torch.tensor(sorted(np.random.default_rng(1).choice(1_000_000, 64, replace=False)), dtype=torch.int64)
    x = _bf16((1, 4, 64, 128), g=g).requires_grad_()
    out = _rope_interleaved(x, pos, 1_000_000.0)
    grad = _bf16(out.shape, g=g)
    out.backward(grad)

    params = ttml.ops.rope.build_rope_params_at_positions([int(p) for p in pos], 128, 1_000_000.0)
    x_t = _tt(x.detach())
    out_t = ttml.ops.rope.rope(x_t, params)
    # The sin/cos tables are bf16, so each output carries about two bf16 roundings of a unit-scale product.
    _close(_np(out_t.get_value()), out, "rope out", 0.9999, rel_of_max=5e-2)
    _backward(out_t, grad)
    _close(_np(x_t.get_grad()), x.grad, "rope grad", 0.9999, rel_of_max=5e-2)


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "composite"])
def test_sdpa_unequal_lengths_masked(fused):
    """GQA attention of 96 query rows over 160 keys under an arbitrary mask (every row sees one key or more), fused
    (``sdpa_fw``/``sdpa_bw`` with a ``(1, 1, Sq, Sk)`` mask) and composite."""
    g = torch.Generator().manual_seed(2)
    H, G, Sq, Sk, D = 4, 1, 96, 160, 128
    q = _bf16((1, H, Sq, D), g=g).requires_grad_()
    k = _bf16((1, G, Sk, D), g=g).requires_grad_()
    v = _bf16((1, G, Sk, D), g=g).requires_grad_()
    mask = (torch.rand((1, 1, Sq, Sk), generator=g) > 0.5).float()
    mask[..., 0] = 1.0
    scores = (q @ k.repeat_interleave(H // G, 1).transpose(-1, -2)) / math.sqrt(D)
    scores = scores.masked_fill(mask == 0, float("-inf"))
    out = torch.softmax(scores, -1) @ v.repeat_interleave(H // G, 1)
    grad = _bf16(out.shape, g=g)
    out.backward(grad)

    q_t, k_t, v_t = _tt(q.detach()), _tt(k.detach()), _tt(v.detach())
    sdpa = (
        ttml.ops.attention.scaled_dot_product_attention
        if fused
        else ttml.ops.attention.scaled_dot_product_attention_composite
    )
    out_t = sdpa(q_t, k_t, v_t, _tt(mask, False))
    _close(_np(out_t.get_value()), out, "sdpa out")
    _backward(out_t, grad)
    _close(_np(q_t.get_grad()), q.grad, "sdpa grad q")
    _close(_np(k_t.get_grad()), k.grad, "sdpa grad k")
    _close(_np(v_t.get_grad()), v.grad, "sdpa grad v")


@pytest.mark.parametrize("context_start", [0, 96])
def test_device_mask_matches_host(context_start):
    cfg = dflash2.DFlash2Config(block_size=8, sliding_window=64)
    anchors = np.array([1, 5, 40, 90, 150, 160, 200, 247])
    want = dflash2.attention_mask(cfg, anchors, 160, context_start)
    got = _np(dflash2.build_mask(cfg, anchors, 160, context_start).get_value())[0, 0]
    assert np.array_equal(got, want), f"{(got != want).sum()} mask entries differ"


@pytest.mark.parametrize(
    "anchors",
    [
        np.array([1, 2, 3, 4, 40, 41, 300, 302]),  # anchors at the very start; blocks straddle nothing
        np.array([24, 31, 32, 33, 63, 64, 65, 2040]),  # anchors on and around 32-position tile edges
        np.sort(np.random.default_rng(9).choice(np.arange(1, 2040), 32, replace=False)),
    ],
    ids=["near_start", "tile_edges", "random"],
)
def test_kv_tile_ranges_cover_every_visible_key(anchors):
    """Each query tile's key ranges hold every key the dense mask lets one of its rows see."""
    cfg = dflash2.DFlash2Config(sliding_window=256)
    context = 2048
    dense = dflash2.attention_mask(cfg, anchors, context)
    ranges = np.array(dflash2.kv_tile_ranges(cfg, anchors, context)).reshape(-1, 4)
    for t, (s0, e0, s1, e1) in enumerate(ranges):
        keep = np.zeros(dense.shape[1] // 32, dtype=bool)
        keep[s0:e0] = True
        keep[s1:e1] = True
        visible = dense[32 * t : 32 * t + 32].reshape(32, -1, 32).any(axis=(0, 2))
        assert not (
            visible & ~keep
        ).any(), f"query tile {t}: visible key tiles {np.flatnonzero(visible & ~keep)} skipped"
        assert keep.sum() < len(keep), "ranges should skip something"


@pytest.mark.parametrize("anchors_case", ["near_start", "tile_edges", "random"])
def test_sdpa_kv_ranges_match_dense_and_torch(anchors_case):
    """The fused SDPA visiting only the ranged key tiles equals the dense masked SDPA and torch, forward and backward."""
    cfg = dflash2.DFlash2Config(sliding_window=96)
    context = 320
    anchors = {
        "near_start": np.array([1, 2, 3, 4, 40, 41, 300, 302]),
        "tile_edges": np.array([24, 31, 32, 33, 63, 64, 65, 300]),
        "random": np.sort(np.random.default_rng(10).choice(np.arange(1, 310), 8, replace=False)),
    }[anchors_case]
    g = torch.Generator().manual_seed(11)
    H, G, D = 4, 1, 128
    rows, keys = len(anchors) * cfg.block_size, context + len(anchors) * cfg.block_size
    q = _bf16((1, H, rows, D), g=g).requires_grad_()
    k = _bf16((1, G, keys, D), g=g).requires_grad_()
    v = _bf16((1, G, keys, D), g=g).requires_grad_()
    mask = torch.as_tensor(dflash2.attention_mask(cfg, anchors, context))[None, None]
    scores = (q @ k.repeat_interleave(H, 1).transpose(-1, -2)) / math.sqrt(D)
    out = torch.softmax(scores.masked_fill(mask == 0, float("-inf")), -1) @ v.repeat_interleave(H, 1)
    grad = _bf16(out.shape, g=g)
    out.backward(grad)

    ranges = dflash2.kv_tile_ranges(cfg, anchors, context)
    results = {}
    for name, kv in (("ranges", ranges), ("dense", [])):
        q_t, k_t, v_t = _tt(q.detach()), _tt(k.detach()), _tt(v.detach())
        out_t = ttml.ops.attention.scaled_dot_product_attention(q_t, k_t, v_t, _tt(mask, False), kv_tile_ranges=kv)
        o = _np(out_t.get_value())
        _backward(out_t, grad)
        results[name] = [o, _np(q_t.get_grad()), _np(k_t.get_grad()), _np(v_t.get_grad())]
        ttml.autograd.AutoContext.get_instance().reset_graph()
    for i, (what, ref) in enumerate((("out", out), ("grad q", q.grad), ("grad k", k.grad), ("grad v", v.grad))):
        _close(results["ranges"][i], ref, f"ranges {what} vs torch")
        _close(results["ranges"][i], results["dense"][i], f"ranges {what} vs dense", 0.9999, rel_of_max=1e-2)


@pytest.mark.parametrize("group_blocks", [4, 8, 16])
def test_attention_groups_keep_every_visible_key(group_blocks):
    """Each group's context slice holds every key the dense mask lets its rows see, and its own rows are the only
    block keys they see: attending per group is the dense attention."""
    cfg = dflash2.DFlash2Config(sliding_window=256, attention_group_blocks=group_blocks)
    rng = np.random.default_rng(6)
    context = 2048
    anchors = np.sort(rng.choice(np.arange(1, context - cfg.block_size), 32, replace=False))
    dense = dflash2.attention_mask(cfg, anchors, context)
    for r0, r1, c0, c1 in dflash2.attention_groups(cfg, anchors, context):
        assert r0 % 32 == r1 % 32 == c0 % 32 == c1 % 32 == 0 and c0 < c1 <= context
        rows = dense[r0:r1]
        assert rows[:, :c0].sum() == 0 and rows[:, c1:context].sum() == 0, "a visible context key is outside the slice"
        block_keys = rows[:, context:]
        assert block_keys[:, :r0].sum() == 0 and block_keys[:, r1:].sum() == 0, "a group sees another group's rows"
        local = dflash2.attention_mask(cfg, anchors[r0 // cfg.block_size : r1 // cfg.block_size], c1 - c0, c0)
        assert np.array_equal(local, np.concatenate([rows[:, c0:c1], block_keys[:, r0:r1]], 1))


# --- the drafter -----------------------------------------------------------------------------------------------------

SMALL = dict(
    hidden_size=512,
    intermediate_size=1024,
    num_layers=2,
    num_heads=8,
    num_kv_heads=8 if TP > 1 else 2,
    head_dim=64,
    vocab_size=2048,
    num_taps=3,
    target_hidden_size=256,
    sliding_window=96,
    mask_token_id=7,
    attention_group_blocks=4,
)


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _rotate_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def _rope_half(x, pos, theta):
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = pos[:, None].double() * inv[None, :]
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos().float(), emb.sin().float()
    if x.ndim == 3:  # [rows, heads, d]: one position per row, shared by its heads
        cos, sin = cos[:, None, :], sin[:, None, :]
    return x * cos + _rotate_half(x) * sin


def _gconv(x, dyn, base, group, kernel, bs):
    """Upstream ``_grouped_dynamic_convolve`` per block: x [rows, C], dyn [rows, K*G], base [K, C]."""
    rows, c = x.shape
    groups = c // group
    xb = x.view(rows // bs, bs, groups, group)
    db = dyn.view(rows // bs, bs, kernel, groups, 1)
    out = torch.zeros_like(xb)
    for o in range(kernel):
        vals = xb if o == 0 else F.pad(xb[:, :-o], (0, 0, 0, 0, o, 0))
        out = out + base[o].view(1, 1, groups, group) * vals + db[:, :, o] * vals
    return out.view(rows, c)


class TorchDrafter(torch.nn.Module):
    """Upstream DFlash 2 weights and math, one block at a time over its own context window."""

    def __init__(self, cfg: dflash2.DFlash2Config, g=None, sd=None, embed=None, lm_head=None):
        """Random weights from ``g``, or the given upstream state dict, embedding and LM head."""
        super().__init__()
        self.cfg = cfg
        if sd is not None:
            self.sd = {k: torch.as_tensor(v).float() for k, v in sd.items()}
            self.embed, self.lm_head = torch.as_tensor(embed).float(), torch.as_tensor(lm_head).float()
            return
        h, d, f = cfg.hidden_size, cfg.head_dim, cfg.intermediate_size
        s = h**-0.5
        P = lambda *shape, scale=s: torch.nn.Parameter(_bf16(shape, scale, g))
        N = lambda n: torch.nn.Parameter(1 + _bf16((n,), 0.1, g))
        groups = h // cfg.conv_group_size
        self.sd = {"fc.weight": P(h, cfg.target_feature_size, scale=cfg.target_feature_size**-0.5)}
        self.sd["hidden_norm.weight"] = N(h)
        self.sd["norm.weight"] = N(h)
        for i in range(cfg.num_layers):
            p = f"layers.{i}."
            self.sd[p + "self_attn.q_proj.weight"] = P(cfg.num_heads * d, h)
            self.sd[p + "self_attn.k_proj.weight"] = P(cfg.num_kv_heads * d, h)
            self.sd[p + "self_attn.v_proj.weight"] = P(cfg.num_kv_heads * d, h)
            self.sd[p + "self_attn.o_proj.weight"] = P(h, cfg.num_heads * d, scale=(cfg.num_heads * d) ** -0.5)
            self.sd[p + "self_attn.q_norm.weight"] = N(d)
            self.sd[p + "self_attn.k_norm.weight"] = N(d)
            self.sd[p + "input_layernorm.weight"] = N(h)
            self.sd[p + "post_attention_layernorm.weight"] = N(h)
            self.sd[p + "mlp.gate_proj.weight"] = P(f, h)
            self.sd[p + "mlp.up_proj.weight"] = P(f, h)
            self.sd[p + "mlp.down_proj.weight"] = P(h, f, scale=f**-0.5)
            for c in ("attention_conv", "mlp_conv"):
                self.sd[p + f"{c}.kernel_projection.weight"] = P(2 * cfg.conv_kernel_size * groups, h)
                self.sd[p + f"{c}.base_kernel"] = P(2, cfg.conv_kernel_size, h, scale=0.5)
        self.params = torch.nn.ParameterDict({k.replace(".", "__"): v for k, v in self.sd.items()})
        self.embed = _bf16((cfg.vocab_size, h), 1.0, g)
        self.lm_head = _bf16((cfg.vocab_size, h), s, g)

    def conv_pair(self, p, x):
        cfg = self.cfg
        w = self.sd[p + ".kernel_projection.weight"]
        half = w.shape[0] // 2
        base = self.sd[p + ".base_kernel"]
        k, gs, bs = cfg.conv_kernel_size, cfg.conv_group_size, cfg.block_size
        return _gconv(x, x @ w[:half].T, base[0], gs, k, bs), x @ w[half:].T

    def conv_finish(self, p, x, dyn):
        cfg = self.cfg
        return _gconv(x, dyn, self.sd[p + ".base_kernel"][1], cfg.conv_group_size, cfg.conv_kernel_size, cfg.block_size)

    def loss(self, taps, tokens, anchors):
        logits, targets = self.logits(taps @ self.sd["fc.weight"].T, tokens, anchors)
        ce = F.cross_entropy(logits, targets, reduction="none")
        w = torch.as_tensor(dflash2.row_weights(self.cfg, len(anchors)))
        return (ce * w).mean()

    def logits(self, projected, tokens, anchors):
        """(logits [rows, vocab], targets [rows]) from the context after ``fc`` (before ``hidden_norm``)."""
        cfg = self.cfg
        eps, bs, d = cfg.rms_norm_eps, cfg.block_size, cfg.head_dim
        rep = cfg.num_heads // cfg.num_kv_heads
        ctx = _rms(projected, self.sd["hidden_norm.weight"], eps)
        ids = torch.full((len(anchors), bs), cfg.mask_token_id, dtype=torch.int64)
        ids[:, 0] = torch.as_tensor(tokens[anchors])
        x = self.embed[ids.reshape(-1)]  # [rows, h]
        pos = torch.as_tensor((anchors[:, None] + np.arange(bs)[None, :]).reshape(-1))
        for i in range(cfg.num_layers):
            p = f"layers.{i}."
            sd = lambda n: self.sd[p + n]
            normed, dyn = self.conv_pair(p + "attention_conv", _rms(x, sd("input_layernorm.weight"), eps))
            outs = []
            for b, a in enumerate(anchors):
                r = slice(b * bs, (b + 1) * bs)
                lo = max(0, a + bs - 1 - cfg.sliding_window + 1)  # the block's last row sees (pos - W, a)
                xb, pb = normed[r], pos[r]
                q = (xb @ sd("self_attn.q_proj.weight").T).view(bs, cfg.num_heads, d)
                q = _rope_half(_rms(q, sd("self_attn.q_norm.weight"), eps), pb, cfg.rope_theta)
                kin = torch.cat([ctx[: int(a)], xb], 0)
                kpos = torch.cat([torch.arange(int(a)), pb])
                k = (kin @ sd("self_attn.k_proj.weight").T).view(-1, cfg.num_kv_heads, d)
                k = _rope_half(_rms(k, sd("self_attn.k_norm.weight"), eps), kpos, cfg.rope_theta)
                v = (kin @ sd("self_attn.v_proj.weight").T).view(-1, cfg.num_kv_heads, d)
                q = q.transpose(0, 1)  # [H, bs, d]
                k = k.transpose(0, 1).repeat_interleave(rep, 0)
                v = v.transpose(0, 1).repeat_interleave(rep, 0)
                s = q @ k.transpose(-1, -2) / math.sqrt(d)
                kp = kpos[None, None, :]
                ok = torch.cat(
                    [(kp[..., : int(a)] > pb[None, :, None] - cfg.sliding_window), torch.ones(1, bs, bs, dtype=bool)],
                    -1,
                )
                s = s.masked_fill(~ok, float("-inf"))
                outs.append((torch.softmax(s, -1) @ v).transpose(0, 1).reshape(bs, -1))
            attn = torch.cat(outs, 0) @ sd("self_attn.o_proj.weight").T
            h = x + self.conv_finish(p + "attention_conv", attn, dyn)
            normed, dyn = self.conv_pair(p + "mlp_conv", _rms(h, sd("post_attention_layernorm.weight"), eps))
            mlp = (F.silu(normed @ sd("mlp.gate_proj.weight").T) * (normed @ sd("mlp.up_proj.weight").T)) @ sd(
                "mlp.down_proj.weight"
            ).T
            x = h + self.conv_finish(p + "mlp_conv", mlp, dyn)
        logits = _rms(x, self.sd["norm.weight"], eps) @ self.lm_head.T
        return logits, torch.as_tensor(tokens[np.minimum(pos.numpy(), len(tokens) - 1)])


def _problem(cfg, g, num_blocks=8, context=256):
    rng = np.random.default_rng(3)
    taps = _bf16((context, cfg.target_feature_size), 1.0, g)
    tokens = rng.integers(0, cfg.vocab_size, context)
    anchors = np.sort(rng.choice(np.arange(1, context - cfg.block_size), num_blocks, replace=False))
    return taps, tokens, anchors


def test_tap_major_permutation_matches_transport():
    """The model's fc permutation is the tap transport's (``dflash_taps.wire.drafter_fc_permutation``)."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sources"))
    from dflash_taps import wire

    for taps, hidden, tp in ((5, 7168, 8), (3, 256, 8), (3, 256, 1)):
        assert np.array_equal(
            dflash2.tap_major_permutation(taps, hidden, tp), wire.drafter_fc_permutation(taps, hidden, tp)
        )


@pytest.mark.skipif(DP > 1, reason="single-replica test")
@pytest.mark.parametrize("on_device", [False, True], ids=["host_taps", "taps_device"])
def test_tap_major_taps_match_concatenated(on_device):
    """Tap-major taps ``[N, T, C, H]`` (as the transport delivers them), concatenated on device with fc permuted at
    load, give the loss and fc gradient of the concatenated ``[N, C, T*H]`` taps: from host arrays, and from taps
    already on device (``taps_device``)."""
    g = torch.Generator().manual_seed(21)
    base = dflash2.DFlash2Config(**SMALL)
    ref = TorchDrafter(base, g)
    sd = {k: v.detach().numpy() for k, v in ref.sd.items()}
    context = 256
    taps, tokens, anchors = _problem(base, g, context=context)
    taps = taps.numpy()[None]  # [1, C, T*H]
    tokens = tokens[None]
    tap_major = np.ascontiguousarray(taps.reshape(1, context, base.num_taps, -1).transpose(0, 2, 1, 3))
    out = {}
    for tm in (False, True):
        cfg = dflash2.DFlash2Config(**SMALL, tap_major_features=tm)
        model = dflash2.DFlash2Drafter(cfg)
        model.load_torch_state_dict(sd, ref.embed.numpy(), ref.lm_head.numpy())
        if tm and on_device:
            dev = ttml.autograd.Tensor.from_numpy(
                tap_major.astype(np.float32), ttnn.Layout.ROW_MAJOR, BF16, dflash2._taps_mapper(1)
            ).get_value()
            batch = dflash2.make_batch(cfg, None, tokens, anchors, taps_device=dev)
        else:
            batch = dflash2.make_batch(cfg, tap_major if tm else taps, tokens, anchors)
        loss = model.loss(batch)
        loss.backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        grad = _sharded_np(model.fc.weight.tensor.get_grad(), 3).reshape(cfg.hidden_size, -1)
        out[tm] = (float(_np(loss.get_value()).ravel()[0]), dflash2.fc_weight_to_checkpoint(cfg, grad))
    (l0, g0), (l1, g1) = out[False], out[True]
    assert abs(l1 - l0) <= 1e-3 * abs(l0), f"tap-major loss {l1} vs concatenated {l0}"
    # Exact on one device. Over TP, each device's partial fc sums a different set of features (tap-major vs concatenated
    # order), so the all-reduced bf16 fc output rounds differently and everything downstream follows: bf16 noise, not a
    # layout error (a misplaced column would decorrelate the gradient).
    _close(g1, torch.from_numpy(g0), "tap-major fc grad vs concatenated", 0.99999 if TP == 1 else 0.9999)


@pytest.mark.skipif(DP > 1, reason="single-replica test")
@pytest.mark.parametrize(
    "composite_sdpa, group_blocks, kv_ranges",
    [(False, 4, True), (False, 4, False), (False, 0, False), (True, 0, False)],
    ids=["fused_ranges", "fused_grouped", "fused_dense", "composite_dense"],
)
def test_drafter_loss_and_grads_match_torch(composite_sdpa, group_blocks, kv_ranges):
    cfg = dflash2.DFlash2Config(
        **{**SMALL, "attention_group_blocks": group_blocks}, composite_sdpa=composite_sdpa, kv_tile_ranges=kv_ranges
    )
    g = torch.Generator().manual_seed(4)
    ref = TorchDrafter(cfg, g)
    taps, tokens, anchors = _problem(cfg, g)
    loss = ref.loss(taps, tokens, anchors)
    loss.backward()

    model = dflash2.DFlash2Drafter(cfg)
    model.load_torch_state_dict(
        {k: v.detach().numpy() for k, v in ref.sd.items()}, ref.embed.numpy(), ref.lm_head.numpy()
    )
    batch = dflash2.make_batch(cfg, taps.numpy(), tokens, anchors)
    loss_t = model.loss(batch)
    got = float(_np(loss_t.get_value()).ravel()[0])
    assert abs(got - loss.item()) <= 2e-2 * abs(loss.item()), f"loss {got} vs torch {loss.item()}"
    loss_t.backward(False)

    order = dflash2._halves_to_pairs(cfg.head_dim)
    checks = {
        "fc.weight": (model.fc.weight, 3),
        "layers.0.mlp.down_proj.weight": (model.layers[0].down_proj.weight, 3),
        "layers.1.mlp.gate_proj.weight": (model.layers[1].gate_up_proj.weight, 2),
        "layers.1.mlp.up_proj.weight": (model.layers[1].gate_up_proj.weight, 2),
        "layers.0.self_attn.o_proj.weight": (model.layers[0].self_attn.o_proj.weight, 3),
        "layers.1.self_attn.v_proj.weight": (model.layers[1].self_attn.v_proj.weight, 2),
        "layers.0.self_attn.q_proj.weight": (model.layers[0].self_attn.q_proj.weight, 2),
        "layers.0.self_attn.k_proj.weight": (model.layers[0].self_attn.k_proj.weight, 2),
        "layers.1.input_layernorm.weight": (model.layers[1].input_layernorm, None),
        "layers.0.attention_conv.base_kernel": (
            model.layers[0].attention_conv.prepare_base,
            3 if model.layers[0].attention_conv.sharded else None,
        ),
    }
    for name, (param, shard_dim) in checks.items():
        want = ref.sd[name].grad
        g_dev = param.tensor.get_grad()
        got = _sharded_np(g_dev, shard_dim) if shard_dim is not None else _np(g_dev)
        if name.endswith("gate_proj.weight") or name.endswith("up_proj.weight"):
            got = dflash2.unpack_gate_up(got)[0 if name.endswith("gate_proj.weight") else 1]
        if name.endswith("q_proj.weight") or name.endswith("k_proj.weight"):
            n = want.shape[0] // cfg.head_dim
            want = want.view(n, cfg.head_dim, -1)[:, order, :].reshape(want.shape)
        if name.endswith("base_kernel"):
            want = want[0]
        _close(got, want, f"grad {name}", 0.999)


@pytest.mark.skipif(DP > 1, reason="single-replica test")
def test_accumulated_adamw_steps_reduce_loss():
    """Two micro-batches per step, four steps: the loss of a fixed problem falls and every trainable parameter moves."""
    cfg = dflash2.DFlash2Config(**SMALL)
    g = torch.Generator().manual_seed(5)
    model = dflash2.DFlash2Drafter(cfg)
    batches = [dflash2.make_batch(cfg, *(lambda p: (p[0].numpy(), p[1], p[2]))(_problem(cfg, g))) for _ in range(2)]
    params = model.trainable_parameters()
    cfg_opt = ttml.optimizers.AdamWConfig.make(lr=2e-3, beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.0)
    opt = ttml.optimizers.AdamW(params, cfg_opt)
    ctx = ttml.autograd.AutoContext.get_instance()
    losses = []
    for _ in range(4):
        opt.zero_grad()
        total = 0.0
        for b in batches:
            loss = model.loss(b, scale=1.0 / len(batches))
            total += float(_np(loss.get_value()).ravel()[0])
            loss.backward(False)
            ctx.reset_graph()
        opt.step()
        losses.append(total)
    assert all(np.isfinite(losses)) and losses[-1] < losses[0], losses


# --- GLM-5.3 DFlash 2 traces -----------------------------------------------------------------------------------------

GLM_TRACE = os.environ.get("DFLASH2_GLM_TRACE")  # <dir>/<request>.pt, with <request>.rounds.jsonl next to it
GLM_DRAFTER = os.environ.get("DFLASH2_GLM_DRAFTER")  # incoai/GLM-5.3-DFlash2 checkout (model.safetensors)
GLM_TARGET = os.environ.get("DFLASH2_GLM_TARGET")  # zai-org/GLM-5.3 checkout (embedding and LM head)


@pytest.mark.skipif(
    not (GLM_TRACE and GLM_DRAFTER and GLM_TARGET) or DP > 1, reason="DFLASH2_GLM_* paths not set, or DP"
)
def test_glm53_trace_matches_torch_and_traced_proposals():
    """The real GLM-5.3 DFlash 2 backbone on a recorded request: the trace holds each position's context after ``fc``
    and the target's tokens, and each speculation round's anchor and the drafted tokens. Device logits must match the
    torch model, and its top-1 must reproduce the drafted tokens wherever the candidate selector (not modelled here)
    kept the top candidate: every drafted token is in the top 16, and the first one is the top-1."""
    import json

    from safetensors import safe_open
    from safetensors.torch import load_file

    trace = torch.load(GLM_TRACE, map_location="cpu", weights_only=False)
    rounds = [json.loads(line) for line in open(GLM_TRACE[: -len(".pt")] + ".rounds.jsonl")]
    prompt, nxt = trace["prompt_token_ids"], trace["next_token"].tolist()
    tokens = np.array([prompt[p] if p < len(prompt) else nxt[p - 1] for p in range(len(nxt) + 1)])
    assert all(tokens[r["position"]] == r["anchor"] for r in rounds), "trace tokens and round anchors disagree"

    cfg = dflash2.DFlash2Config(
        num_taps=len(trace["target_layer_ids"]),
        target_hidden_size=trace["hidden_dim"],
        vocab_size=154880,
        mask_token_id=154856,
        rope_theta=1_000_000.0,
        attention_group_blocks=16,
    )
    sd = {
        k: v.float()
        for k, v in load_file(os.path.join(GLM_DRAFTER, "model.safetensors")).items()
        if not k.startswith("candidate_selector")
    }
    index = json.load(open(os.path.join(GLM_TARGET, "model.safetensors.index.json")))["weight_map"]
    target = {}
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        with safe_open(os.path.join(GLM_TARGET, index[name]), "pt") as f:
            target[name] = f.get_tensor(name).float()

    rs = rounds[:16]
    anchors = np.array([r["position"] for r in rs])
    context = int(math.ceil(anchors.max() / 32) * 32)
    projected = torch.zeros(context, cfg.hidden_size)
    n = min(context, trace["reduced_hidden"].shape[0])
    projected[:n] = trace["reduced_hidden"][:n].float()

    ref = TorchDrafter(cfg, sd=sd, embed=target["model.embed_tokens.weight"], lm_head=target["lm_head.weight"])
    with torch.no_grad():
        want, _ = ref.logits(projected, tokens, anchors)

    model = dflash2.DFlash2Drafter(cfg)
    model.load_torch_state_dict(
        {k: v.numpy() for k, v in sd.items()},
        target["model.embed_tokens.weight"].numpy(),
        target["lm_head.weight"].numpy(),
    )
    batch = dflash2.make_batch(cfg, None, tokens, anchors, projected=projected.numpy())
    got = _sharded_np(model.forward(batch).get_value(), 3).reshape(want.shape)
    _close(got, want, "GLM-5.3 DFlash 2 logits", 0.99, rel_of_max=0.1)

    rows = lambda x: torch.as_tensor(x).view(len(rs), cfg.block_size, -1)
    top_dev = rows(got).topk(16, -1).indices
    top_ref = rows(want).argmax(-1)
    drafted = [(b, k) for b in range(len(rs)) for k in range(cfg.block_size - 1)]
    same_top1 = np.mean([int(top_dev[b, k + 1, 0] == top_ref[b, k + 1]) for b, k in drafted])
    in_top16 = np.mean([int(rs[b]["proposals"][k] in top_dev[b, k + 1].tolist()) for b, k in drafted])
    first = np.mean([int(top_dev[b, 1, 0] == rs[b]["proposals"][0]) for b in range(len(rs))])
    print(f"device top-1 == torch {same_top1:.3f}; drafted token in device top-16 {in_top16:.3f}; first {first:.3f}")
    assert same_top1 >= 0.95 and in_top16 >= 0.98 and first >= 0.9, (same_top1, in_top16, first)


@pytest.mark.skipif(DP == 1, reason="needs DFLASH2_TEST_DP > 1")
def test_data_parallel_gradients_match_one_replica():
    """Eight sequences per optimizer step: DP replicas x accumulated micro-batches, with the gradients averaged over
    ``"dp"`` once (``ttml.sync_gradients``), give the gradients of one replica that accumulates all eight."""
    cfg = dflash2.DFlash2Config(**SMALL)
    g = torch.Generator().manual_seed(7)
    sequences, context = 8, 256
    taps = torch.stack([_bf16((context, cfg.target_feature_size), 1.0, g) for _ in range(sequences)]).numpy()
    rng = np.random.default_rng(8)
    tokens = rng.integers(0, cfg.vocab_size, (sequences, context))
    anchors = np.sort(rng.choice(np.arange(1, context - cfg.block_size), 8, replace=False))

    model = dflash2.DFlash2Drafter(cfg)
    params = model.trainable_parameters()
    opt = ttml.optimizers.AdamW(
        params, ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.0)
    )
    ctx = ttml.autograd.AutoContext.get_instance()

    def accumulate(order, summed=False):
        """``order``: micro-batches as lists of DP sequence indices (one per replica). ``summed``: the loss carries
        1 / DP and the gradients are summed over "dp"; otherwise ttml.sync_gradients averages them."""
        opt.zero_grad()
        losses = []
        scale = 1.0 / (len(order) * (DP if summed else 1))
        for seqs in order:
            batch = dflash2.make_batch(cfg, taps[seqs], tokens[seqs], anchors)
            loss = model.loss(batch, scale=scale)
            losses.append(_every_device(loss.get_value()).ravel() * (DP if summed else 1))
            loss.backward(False)
            ctx.reset_graph()
        if summed:
            dflash2.sum_data_parallel_gradients(params)
        else:
            ttml.sync_gradients(params, ("dp",))
        return {k: _every_device(p.get_grad()) for k, p in params.items()}, np.stack(losses)

    split = [list(range(m * DP, (m + 1) * DP)) for m in range(sequences // DP)]
    dp_grads, dp_losses = accumulate(split)
    one_grads, one_losses = accumulate([[s] * DP for s in range(sequences)])
    summed_grads, _ = accumulate(split, summed=True)
    for name in params:
        _close(summed_grads[name], dp_grads[name], f"summed DP grad {name}", 0.999)

    # The mean loss over the eight sequences is the same either way.
    dp_mean = dp_losses.reshape(len(split), DP, TP).mean(axis=1)[:, 0].sum()
    one_mean = one_losses.reshape(sequences, DP, TP)[:, 0, 0].sum()
    assert abs(dp_mean - one_mean) <= 1e-2 * abs(one_mean), (dp_mean, one_mean)
    for name in params:
        _close(dp_grads[name], one_grads[name], f"DP grad {name}", 0.999)


def test_fp32_gradient_accumulation_matches_host_sum():
    """Gradient accumulation over many device passes (as one optimizer step of 64 passes does): with fp32 accumulation
    (``DFlash2Config.fp32_gradient_accumulation``, the default) the parameters' gradients are fp32, and accumulating
    16 passes on device equals each pass's gradient summed on the host in fp32, within fp32 rounding. The bf16
    accumulation it replaces is reported against the same exact (fp64) sum."""
    passes = 16
    cfg = dflash2.DFlash2Config(**SMALL)
    model = dflash2.DFlash2Drafter(cfg)
    params = model.trainable_parameters()
    ctx = ttml.autograd.AutoContext.get_instance()
    assert ctx.fp32_gradient_accumulation()
    g = torch.Generator().manual_seed(11)
    rng = np.random.default_rng(12)
    context = 256
    batches = []
    for _ in range(passes):
        taps = torch.stack([_bf16((context, cfg.target_feature_size), 1.0, g) for _ in range(DP)]).numpy()
        tokens = rng.integers(0, cfg.vocab_size, (DP, context))
        anchors = np.sort(rng.choice(np.arange(1, context - cfg.block_size), 8, replace=False))
        batches.append(dflash2.make_batch(cfg, taps, tokens, anchors))

    def clear():
        for p in params.values():
            p.set_requires_grad(False)  # drops the accumulated gradient
            p.set_requires_grad(True)

    def run(each: bool):
        """Accumulate every pass on device, or (``each``) read every pass's own gradient and clear it."""
        clear()
        per = []
        for b in batches:
            loss = model.loss(b, scale=1.0 / passes)
            loss.backward(False)
            ctx.reset_graph()
            if each:
                per.append({k: _every_device(p.get_grad()) for k, p in params.items()})
                clear()
        return per if each else {k: _every_device(p.get_grad()) for k, p in params.items()}

    acc = run(each=False)
    assert all(p.get_grad().dtype == ttnn.DataType.FLOAT32 for p in params.values())
    per = run(each=True)
    ctx.set_fp32_gradient_accumulation(False)
    try:
        acc_bf16 = run(each=False)
    finally:
        ctx.set_fp32_gradient_accumulation(True)
    worst32 = worst16 = 0.0
    for k in params:
        host32 = np.zeros_like(per[0][k], dtype=np.float32)
        for d in per:
            host32 += d[k].astype(np.float32)  # the device's order of additions
        exact = np.sum([d[k].astype(np.float64) for d in per], axis=0)
        scale = max(np.abs(exact).max(), 1e-30)
        e32 = np.abs(acc[k] - host32).max() / scale
        e16 = np.abs(acc_bf16[k] - exact).max() / scale
        worst32, worst16 = max(worst32, e32), max(worst16, e16)
        assert e32 <= 1e-6, (k, e32)
    print(
        f"[accum] {passes} passes, {len(params)} parameters: fp32 accumulation vs host fp32 sum, max |diff| / max|grad| "
        f"{worst32:.2e}; bf16 accumulation vs exact {worst16:.2e}"
    )


@pytest.mark.skipif(DP > 1, reason="single-replica test")
def test_two_sequences_per_micro_batch_match_accumulation():
    """Two sequences as one micro-batch (batch dimension 2, shared anchors) give the loss and gradients of the same
    two sequences accumulated as two micro-batches of one."""
    cfg = dflash2.DFlash2Config(**SMALL)
    g = torch.Generator().manual_seed(12)
    context = 256
    taps = torch.stack([_bf16((context, cfg.target_feature_size), 1.0, g) for _ in range(2)]).numpy()
    rng = np.random.default_rng(13)
    tokens = rng.integers(0, cfg.vocab_size, (2, context))
    anchors = np.sort(rng.choice(np.arange(1, context - cfg.block_size), 8, replace=False))
    model = dflash2.DFlash2Drafter(cfg)
    params = model.trainable_parameters()
    ctx = ttml.autograd.AutoContext.get_instance()

    def grads(batches, scale):
        losses = 0.0
        for b in batches:
            loss = model.loss(b, scale=scale)
            losses += float(_np(loss.get_value()).ravel()[0])
            loss.backward(False)
            ctx.reset_graph()
        out = {k: _every_device(p.get_grad()) for k, p in params.items()}
        opt.zero_grad()
        return losses, out

    opt = ttml.optimizers.AdamW(
        params, ttml.optimizers.AdamWConfig.make(lr=1e-3, beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.0)
    )
    opt.zero_grad()
    batched_loss, batched = grads([dflash2.make_batch(cfg, taps, tokens, anchors)], 1.0)
    split_loss, split = grads(
        [dflash2.make_batch(cfg, taps[i : i + 1], tokens[i : i + 1], anchors) for i in range(2)], 0.5
    )
    print(f"[pcc] batch-2 loss {batched_loss:.6f} vs 2 micro-batches {split_loss:.6f}")
    assert abs(batched_loss - split_loss) <= 1e-2 * abs(split_loss)
    for name in params:
        _close(batched[name], split[name], f"batch-2 grad {name}", 0.999)


class _MarkovStream:
    """Training micro-batches for the parity tests: fresh taps every step, tokens from a fixed random Markov chain over
    a 64-token subset (next = perm[cur] with probability 0.9), so the loss has something to learn."""

    def __init__(self, cfg, g, seed=32, context=256):
        self.cfg, self.g, self.context = cfg, g, context
        self.rng = np.random.default_rng(seed)
        self.sub = 64
        self.vocab_ids = self.rng.choice(cfg.vocab_size, self.sub, replace=False)
        self.perm = self.rng.permutation(self.sub)

    def next(self):
        rng, sub = self.rng, self.sub
        cur, seq = rng.integers(0, sub), np.empty(self.context, np.int64)
        for t in range(self.context):
            seq[t] = cur
            cur = self.perm[cur] if rng.random() < 0.9 else rng.integers(0, sub)
        taps = _bf16((self.context, self.cfg.target_feature_size), 1.0, self.g)
        anchors = np.sort(rng.choice(np.arange(1, self.context - self.cfg.block_size), 8, replace=False))
        return taps, self.vocab_ids[seq], anchors


@pytest.mark.skipif(DP > 1, reason="single-replica test")
def test_loss_curve_matches_torch():
    """Training parity: the device drafter and the torch reference, from the same weights, trained with AdamW on the
    same fresh micro-batch every step for ``DFLASH2_PARITY_STEPS`` steps (default 300). Tokens follow a fixed random
    Markov chain so the loss has something to learn. The two loss curves must track each other step by step."""
    steps = int(os.environ.get("DFLASH2_PARITY_STEPS", "300"))
    cfg = dflash2.DFlash2Config(**SMALL)
    g = torch.Generator().manual_seed(31)
    ref = TorchDrafter(cfg, g)
    model = dflash2.DFlash2Drafter(cfg)
    model.load_torch_state_dict(
        {k: v.detach().numpy() for k, v in ref.sd.items()}, ref.embed.numpy(), ref.lm_head.numpy()
    )
    hp = dict(
        lr=float(os.environ.get("DFLASH2_PARITY_LR", "1e-3")), beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.0
    )
    params = model.trainable_parameters()
    opt = ttml.optimizers.AdamW(params, ttml.optimizers.AdamWConfig.make(**hp))
    opt_t = torch.optim.AdamW(
        list(ref.sd.values()), lr=hp["lr"], betas=(hp["beta1"], hp["beta2"]), eps=hp["epsilon"], weight_decay=0.0
    )
    ctx = ttml.autograd.AutoContext.get_instance()
    stream = _MarkovStream(cfg, g)
    dev_curve, ref_curve = [], []
    for step in range(steps):
        taps, tokens, anchors = stream.next()

        opt_t.zero_grad()
        loss_t = ref.loss(taps, tokens, anchors)
        loss_t.backward()
        opt_t.step()

        opt.zero_grad()
        loss = model.loss(dflash2.make_batch(cfg, taps.numpy(), tokens, anchors))
        dev_curve.append(float(_np(loss.get_value()).ravel()[0]))
        loss.backward(False)
        ctx.reset_graph()
        opt.step()
        ref_curve.append(loss_t.item())
        if step % 50 == 0 or step == steps - 1:
            print(f"[parity] step {step}: device {dev_curve[-1]:.4f} torch {ref_curve[-1]:.4f}")
    dev_curve, ref_curve = np.array(dev_curve), np.array(ref_curve)
    rel = np.abs(dev_curve - ref_curve) / np.abs(ref_curve)
    pcc = np.corrcoef(dev_curve, ref_curve)[0, 1]
    tail = max(1, steps // 6)
    print(
        f"[parity] {steps} steps: loss {ref_curve[0]:.3f} -> {ref_curve[-1]:.3f} (torch), {dev_curve[-1]:.3f} (device); "
        f"curve pcc {pcc:.6f}; rel diff max {rel.max():.4f}, mean over the last {tail} steps {rel[-tail:].mean():.4f}"
    )
    assert ref_curve[-tail:].mean() < 0.8 * ref_curve[:tail].mean(), "the torch loss did not fall: nothing was learned"
    assert pcc > 0.999 and rel[-tail:].mean() < 0.02, (pcc, rel[-tail:].mean())
    for name, param, shard in (
        ("fc.weight", model.fc.weight, 3 if TP > 1 else None),
        ("layers.1.self_attn.o_proj.weight", model.layers[1].self_attn.o_proj.weight, 3 if TP > 1 else None),
        ("layers.0.mlp.down_proj.weight", model.layers[0].down_proj.weight, 3 if TP > 1 else None),
        ("norm.weight", model.norm, None),
    ):
        got = _sharded_np(param.tensor.get_value(), shard) if shard is not None else _np(param.tensor.get_value())
        _close(got, ref.sd[name].detach(), f"after {steps} steps: {name}", 0.999)


@pytest.mark.skipif(TP * DP > 1, reason="single-device test")
def test_one_step_update_matches_torch():
    """Where the training curves part: train the torch reference along the parity test's stream; at a few checkpoints
    put its weights and AdamW state (exp_avg, exp_avg_sq, step count) into the device model and optimizer, run one
    step of each on the same micro-batch, and compare every parameter's gradient and update (delta w) per tensor.
    Gradients at PCC >= 0.999 with updates far below it means AdamW amplifies small gradient differences (chaotic
    drift); a low gradient PCC points at the forward/backward of that tensor."""
    checkpoints = [int(s) for s in os.environ.get("DFLASH2_UPDATE_CHECKPOINTS", "0,50,150,299").split(",")]
    cfg = dflash2.DFlash2Config(**SMALL)
    g = torch.Generator().manual_seed(31)
    ref = TorchDrafter(cfg, g)
    names = list(ref.sd)
    hp = dict(lr=1e-3, beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.0)
    opt_t = torch.optim.AdamW(
        [ref.sd[k] for k in names], lr=hp["lr"], betas=(hp["beta1"], hp["beta2"]), eps=hp["epsilon"], weight_decay=0.0
    )
    model = dflash2.DFlash2Drafter(cfg)
    aux = dflash2.DFlash2Drafter(cfg)  # converts torch-layout tensors (weights, grads, AdamW state) to device layout
    params, aux_params = model.trainable_parameters(), aux.trainable_parameters()
    opt = ttml.optimizers.AdamW(params, ttml.optimizers.AdamWConfig.make(**hp))
    ctx = ttml.autograd.AutoContext.get_instance()
    embed, lm_head = ref.embed.numpy(), ref.lm_head.numpy()
    NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # the fp32 master values, not the bf16 compute copy

    def device_layout(torch_sd: dict) -> dict:
        aux.load_torch_state_dict({k: np.asarray(v, np.float32) for k, v in torch_sd.items()}, embed, lm_head)
        return {k: _np(p.get_value(NATIVE)).copy() for k, p in aux_params.items()}

    stream = _MarkovStream(cfg, g)
    worst_grad, worst_update = 1.0, 1.0
    for step in range(max(checkpoints) + 1):
        taps, tokens, anchors = stream.next()
        if step in checkpoints:
            w0 = {k: ref.sd[k].detach().clone().numpy() for k in names}
            state = [opt_t.state.get(ref.sd[k], {}) for k in names]
            m = {k: (st["exp_avg"].numpy() if st else np.zeros_like(w0[k])) for k, st in zip(names, state)}
            v = {k: (st["exp_avg_sq"].numpy() if st else np.zeros_like(w0[k])) for k, st in zip(names, state)}
            # Device: the torch weights and state, then one step.
            model.load_torch_state_dict(w0, embed, lm_head)
            sd = opt.get_state_dict()
            for key, src in (("exp_avg", m), ("exp_avg_sq", v)):
                conv = device_layout(src)
                for k, t in sd[key].items():
                    t.assign(ttml.autograd.Tensor.from_numpy(conv[k].astype(np.float32), TILE, FP32))
            sd["steps"] = step
            opt.set_state_dict(sd)
            before = {k: _np(p.get_value(NATIVE)).copy() for k, p in params.items()}
            opt.zero_grad()
            loss = model.loss(dflash2.make_batch(cfg, taps.numpy(), tokens, anchors))
            loss.backward(False)
            ctx.reset_graph()
            dev_grad = {k: _np(p.get_grad()).copy() for k, p in params.items()}
            opt.step()
            dev_update = {k: _np(p.get_value(NATIVE)) - before[k] for k, p in params.items()}
        opt_t.zero_grad()
        loss_t = ref.loss(taps, tokens, anchors)
        loss_t.backward()
        if step in checkpoints:
            ref_grad = device_layout({k: ref.sd[k].grad.numpy() for k in names})
        opt_t.step()
        if step in checkpoints:
            ref_update = device_layout({k: ref.sd[k].detach().numpy() - w0[k] for k in names})
            rows = []
            for k in params:
                pg = np.corrcoef(dev_grad[k].ravel(), ref_grad[k].ravel())[0, 1]
                pu = np.corrcoef(dev_update[k].ravel(), ref_update[k].ravel())[0, 1]
                rows.append((pu, pg, k))
            rows.sort()
            worst_grad = min(worst_grad, min(r[1] for r in rows))
            worst_update = min(worst_update, rows[0][0])
            print(
                f"[update] step {step}: loss device {float(_np(loss.get_value()).ravel()[0]):.4f} torch "
                f"{loss_t.item():.4f}; min grad pcc {min(r[1] for r in rows):.6f}; min update pcc {rows[0][0]:.6f}"
            )
            for pu, pg, k in rows[:5]:
                print(f"[update]   {k}: update pcc {pu:.6f}, grad pcc {pg:.6f}")
    print(f"[update] over checkpoints {checkpoints}: min grad pcc {worst_grad:.6f}, min update pcc {worst_update:.6f}")
    assert worst_grad > 0.999, worst_grad


@pytest.mark.skipif(DP > 1, reason="single-replica test")
def test_loss_band_matches_torch():
    """Trains like torch at a real training lr, where single trajectories are chaotic: ``DFLASH2_BAND_RUNS`` torch
    runs (default 5) from the same weights on the same stream, differing only by gradient noise at PCC 0.9999 (run 0
    clean), give a band of 25-step-smoothed loss curves. The device run must stay within max(3 sigma, 2% of the mean)
    of the torch mean on >= 85% of windows and in the last one. Calibrated on CPU at lr 3e-4 and 6e-4: every torch run
    passes against the band of the other four.

    The strict form for a stable lr (3e-4, where torch runs agree to 0.1%): ``DFLASH2_BAND_FLOOR=0.005
    DFLASH2_BAND_MIN_INSIDE=0.95 DFLASH2_BAND_MIN_PCC=0.999`` (>= 95% of windows and the last within max(3 sigma, 0.5%),
    and the raw curve's PCC against the torch mean >= 0.999). The device trains with a bf16 forward against an fp32
    reference, so a small steady offset and a few windows near the 0.5% line are expected; a learning gap moves every
    window."""
    lr = float(os.environ.get("DFLASH2_BAND_LR", "6e-4"))
    runs = int(os.environ.get("DFLASH2_BAND_RUNS", "5"))
    steps = int(os.environ.get("DFLASH2_BAND_STEPS", "300"))
    cfg = dflash2.DFlash2Config(**SMALL)
    floor = float(os.environ.get("DFLASH2_BAND_FLOOR", "0.02"))
    min_inside = float(os.environ.get("DFLASH2_BAND_MIN_INSIDE", "0.85"))
    min_pcc = float(os.environ.get("DFLASH2_BAND_MIN_PCC", "0"))
    window, sigma = 25, (1 / 0.9999**2 - 1) ** 0.5

    def start():
        g = torch.Generator().manual_seed(31)
        return TorchDrafter(cfg, g), _MarkovStream(cfg, g)

    torch_curves = []
    for run in range(runs):
        ref, stream = start()
        opt = torch.optim.AdamW(list(ref.sd.values()), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        noise = torch.Generator().manual_seed(1000 + run)
        curve = []
        for _ in range(steps):
            taps, tokens, anchors = stream.next()
            opt.zero_grad()
            loss = ref.loss(taps, tokens, anchors)
            loss.backward()
            if run:
                for p in ref.sd.values():
                    if p.grad is not None:
                        p.grad += sigma * p.grad.std() * torch.randn(p.grad.shape, generator=noise)
            opt.step()
            curve.append(loss.item())
        torch_curves.append(curve)

    ref, stream = start()
    model = dflash2.DFlash2Drafter(cfg)
    model.load_torch_state_dict(
        {k: v.detach().numpy() for k, v in ref.sd.items()}, ref.embed.numpy(), ref.lm_head.numpy()
    )
    opt = ttml.optimizers.AdamW(
        model.trainable_parameters(),
        ttml.optimizers.AdamWConfig.make(lr=lr, beta1=0.9, beta2=0.95, epsilon=1e-8, weight_decay=0.0),
    )
    ctx = ttml.autograd.AutoContext.get_instance()
    device_curve = []
    for _ in range(steps):
        taps, tokens, anchors = stream.next()
        opt.zero_grad()
        loss = model.loss(dflash2.make_batch(cfg, taps.numpy(), tokens, anchors))
        device_curve.append(float(_np(loss.get_value()).ravel()[0]))
        loss.backward(False)
        ctx.reset_graph()
        opt.step()

    smooth = lambda c: np.convolve(np.asarray(c), np.ones(window) / window, mode="valid")
    band = np.stack([smooth(c) for c in torch_curves])
    mean, std = band.mean(0), band.std(0, ddof=1)
    tol = np.maximum(3 * std, floor * mean)
    dev = smooth(device_curve)
    inside = np.abs(dev - mean) <= tol
    curve_pcc = np.corrcoef(np.asarray(device_curve), np.mean(torch_curves, axis=0))[0, 1]
    for i in list(range(0, len(dev), 50)) + [len(dev) - 1]:
        print(f"[band] window ending {i + window - 1}: device {dev[i]:.4f}, torch {mean[i]:.4f} +- {tol[i]:.4f}")
    print(
        f"[band] lr {lr:g}, {runs} torch runs, {steps} steps: loss {mean[0]:.3f} -> {mean[-1]:.3f} (torch mean), "
        f"{dev[-1]:.3f} (device); inside max(3 sigma, {floor:.1%}) on {inside.mean():.1%} of windows, last window "
        f"{'in' if inside[-1] else 'OUT'}; raw curve pcc vs torch mean {curve_pcc:.6f}"
    )
    if os.environ.get("DFLASH2_BAND_DUMP"):  # raw per-step curves, for comparing against other references offline
        np.savez(
            os.environ["DFLASH2_BAND_DUMP"], device=np.asarray(device_curve), torch=np.asarray(torch_curves), lr=lr
        )
    assert mean[-1] < 0.8 * mean[0], "the torch loss did not fall"
    assert inside.mean() >= min_inside and inside[-1], (inside.mean(), dev[-1], mean[-1], tol[-1])
    assert curve_pcc >= min_pcc, curve_pcc
