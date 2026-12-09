# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for the full pi0.7 torch reference (full_variant/torch_pi07_full.py). No TT device is opened.

  pytest -s models/experimental/pi0_7/full_variant/test_torch_pi07_full.py

The vision tests use the real Gemma3 SigLIP weights. The backbone / expert tests use a tiny random model, so the
mask, RTC and CFG logic run in seconds.
"""

import glob
import math
import os
import time

import pytest
import torch

from models.experimental.pi0_7.full_variant.torch_pi07_full import (
    Pi07FullConfig,
    Pi07FullReference,
    mem_attention,
    tokenize_prompt,
)
from models.experimental.pi0_7.reference.torch_pi07 import Pi07Reference, init_pi07_heads, make_att_2d

GEMMA = os.environ.get("PI07_GEMMA3_PATH", "/home/user/hf_models/gemma-3-4b-it")


def _vision_weights():
    from safetensors import safe_open

    out = {}
    for f in sorted(glob.glob(os.path.join(GEMMA, "*.safetensors"))):
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                if k.startswith("vision_tower.vision_model."):
                    out["vision." + k[len("vision_tower.vision_model.") :]] = fh.get_tensor(k)
                elif k.startswith("multi_modal_projector."):
                    out["proj." + k[len("multi_modal_projector.") :]] = fh.get_tensor(k)
    return out


@pytest.fixture(scope="module")
def vision_w():
    return _vision_weights()


def _frames(M, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(M, K, 3, 448, 448, generator=g) * 2 - 1


# ---------------------------------------------------------------- MEM video encoder


def test_mem_k1_equals_siglip(vision_w):
    """K = 1: the MEM encoder is bit-exact with the stock single-image SigLIP tower (MEM App. C guarantee)."""
    ref = Pi07FullReference(Pi07FullConfig(), vision_w)
    x = _frames(2, 1)
    ours = ref.encode_frames(x)
    with torch.no_grad():
        hf = ref.siglip()(pixel_values=x[:, 0], interpolate_pos_encoding=True).last_hidden_state
    assert torch.equal(ours, hf)


def test_mem_attention_reduces_to_vit_attention(vision_w):
    """The space-time attention kernel itself, with one frame, matches HF's SiglipAttention."""
    ref = Pi07FullReference(Pi07FullConfig(vision_layers=4), vision_w)
    layer = ref.siglip().encoder.layers[3]
    h = torch.randn(2, 1, 1024, 1152)
    with torch.no_grad():
        ours = mem_attention(layer.self_attn, h, torch.ones(2, 1, dtype=torch.bool))
        hf, _ = layer.self_attn(h[:, 0], None)
    torch.testing.assert_close(ours[:, 0], hf, atol=2e-5, rtol=1e-4)


def test_mem_time_causal_and_history_used(vision_w):
    """8-layer tower: temporal layers 4 and 8 (1-based); past frames dropped after layer 8."""
    cfg = Pi07FullConfig(vision_layers=8)
    assert cfg.temporal_layers == (3, 7) and cfg.drop_layer == 7
    ref = Pi07FullReference(cfg, vision_w)
    x = _frames(1, 3)
    h = ref.encode_frames(x, return_layer=7)
    x2 = x.clone()
    x2[:, 2] = _frames(1, 1, seed=1)[:, 0]  # change the newest frame
    h2 = ref.encode_frames(x2, return_layer=7)
    assert torch.equal(h[:, :2], h2[:, :2]), "a later frame leaked into earlier frames"
    x3 = x.clone()
    x3[:, 0] = _frames(1, 1, seed=2)[:, 0]  # change the oldest frame
    out, out3 = ref.encode_frames(x), ref.encode_frames(x3)
    assert (out - out3).abs().max() > 1e-3, "history does not reach the current frame"


def test_mem_dropped_frame_equals_shorter_history(vision_w):
    """An invalid (dropped) oldest frame gives the same output as a history one frame shorter (the remaining frames
    keep the same times)."""
    ref = Pi07FullReference(Pi07FullConfig(vision_layers=8), vision_w)
    x = _frames(1, 3)
    fv = torch.tensor([[False, True, True]])
    torch.testing.assert_close(ref.encode_frames(x, fv), ref.encode_frames(x[:, 1:]), atol=1e-4, rtol=1e-4)


def test_mem_full_size_timing(vision_w):
    """One full-size forward: 1 camera x 6 frames through all 27 layers (CPU timing for the plan)."""
    ref = Pi07FullReference(Pi07FullConfig(), vision_w)
    ref.encode_frames(_frames(1, 1))  # warm
    t0 = time.perf_counter()
    ref.encode_frames(_frames(1, 1))
    t1 = time.perf_counter()
    out = ref.encode_frames(_frames(1, 6))
    t2 = time.perf_counter()
    assert out.shape == (1, 1024, 1152) and torch.isfinite(out).all()
    print(f"\nCPU SigLIP 27 layers: K=1 {t1 - t0:.2f} s, MEM K=6 {t2 - t1:.2f} s ({(t2 - t1) / (t1 - t0):.2f}x)")


# ---------------------------------------------------------------- tiny backbone / expert


def _tiny_cfg(**kw):
    return Pi07FullConfig(
        width=64,
        depth=2,
        mlp_dim=128,
        num_heads=2,
        num_kv_heads=1,
        head_dim=32,
        vocab_size=262208,
        query_pre_attn_scalar=32.0,
        sliding_window_pattern=2,
        expert_width=48,
        expert_mlp_dim=96,
        **kw,
    )


def _tiny_model(cfg, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) / math.sqrt(s[-1])
    W, D = cfg.width, cfg.head_dim
    w = {"lm.embed_tokens.weight": torch.randn(cfg.vocab_size, W, generator=g) * 0.02}
    for i in range(cfg.depth):
        p = f"lm.layers.{i}."
        w[p + "self_attn.q_proj.weight"] = r(cfg.num_heads * D, W)
        w[p + "self_attn.k_proj.weight"] = r(cfg.num_kv_heads * D, W)
        w[p + "self_attn.v_proj.weight"] = r(cfg.num_kv_heads * D, W)
        w[p + "self_attn.o_proj.weight"] = r(W, cfg.num_heads * D)
        for n in ("self_attn.q_norm", "self_attn.k_norm"):
            w[p + n + ".weight"] = torch.zeros(D)
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            w[p + n + ".weight"] = torch.zeros(W)
        w[p + "mlp.gate_proj.weight"] = r(cfg.mlp_dim, W)
        w[p + "mlp.up_proj.weight"] = r(cfg.mlp_dim, W)
        w[p + "mlp.down_proj.weight"] = r(W, cfg.mlp_dim)
    w.update(init_pi07_heads(cfg, seed))
    return Pi07FullReference(cfg, w)


def _tiny_prefix(ref, tokens, n_cams=2, n_sub=2, sub_valid=None, n_state=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = ref.cfg.tokens_per_image
    img = torch.randn(1, n_cams * T, ref.cfg.width, generator=g)
    sub = torch.randn(1, n_sub * T, ref.cfg.width, generator=g) if n_sub else None
    tok = torch.tensor([tokens])
    st = torch.randn(1, n_state, ref.cfg.state_dim, generator=g)
    return ref.embed_prefix_full(
        None, tok, torch.ones_like(tok, dtype=torch.bool), st, image_emb=img, subgoal_emb=sub, subgoal_valid=sub_valid
    )


def test_prefix_mask_blocks():
    ref = _tiny_model(_tiny_cfg())
    emb, pad, ar, seg = _tiny_prefix(ref, list(range(2, 12)), sub_valid=torch.tensor([[True, False]]))
    att = make_att_2d(pad, ar)[0]
    o, s, t, q = (slice(*seg[k]) for k in ("obs", "subgoal", "text", "state"))
    g0 = slice(seg["subgoal"][0], seg["subgoal"][0] + 256)  # the valid subgoal
    g1 = slice(seg["subgoal"][0] + 256, seg["subgoal"][1])  # the dropped one
    assert att[o, o].all() and not att[o, s].any() and not att[o, t].any() and not att[o, q].any()
    assert att[g0, o].all() and att[g0, g0].all() and not att[g0, t].any() and not att[g0, q].any()
    assert not att[t, g1].any() and not att[q, g1].any() and not att[g0, g1].any(), "dropped subgoal is visible"
    tt = att[t, t]
    assert torch.equal(tt, torch.ones_like(tt).tril()), "text is not causal"
    assert att[t, o].all() and att[t, g0].all()
    assert att[q, t].all() and torch.equal(att[q, q], torch.ones_like(att[q, q]).tril())


def test_rtc_delay0_matches_minimal_velocity_and_prefix_fixed():
    cfg = _tiny_cfg()
    ref = _tiny_model(cfg)
    emb, pad, ar, _ = _tiny_prefix(ref, list(range(2, 12)))
    kvs, masks, ropes = ref.prefix_kv(emb, pad, ar)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, cfg.action_horizon, cfg.action_dim, generator=g)
    t = torch.full((1,), 0.6)
    torch.testing.assert_close(
        ref.velocity_tok(x, t[:, None].expand(1, cfg.action_horizon), kvs, masks, ropes),
        Pi07Reference.velocity(ref, x, t, kvs, masks, ropes),
        atol=1e-5,
        rtol=1e-5,
    )
    prev = torch.randn(1, cfg.action_horizon, cfg.action_dim, generator=g)
    a = ref.sample_actions_full((emb, pad, ar), x, prev, delay=7)
    assert torch.equal(a[:, :7], prev[:, :7])
    b = ref.sample_actions_full((emb, pad, ar), x, prev * 0.5, delay=7)
    assert (a[:, 7:] - b[:, 7:]).abs().max() > 1e-4, "postfix ignores the committed prefix"


def test_cfg_neutral_weights():
    cfg = _tiny_cfg()
    ref = _tiny_model(cfg)
    cond = _tiny_prefix(ref, list(range(2, 16)))[:3]
    unc = _tiny_prefix(ref, list(range(2, 10)))[:3]
    x = torch.randn(1, cfg.action_horizon, cfg.action_dim, generator=torch.Generator().manual_seed(4))
    base = ref.sample_actions_full(cond, x)
    assert torch.equal(ref.sample_actions_full(cond, x, uncond_prefix=unc, beta=0.0), base)
    ref.cfg.cfg_form = "standard"
    torch.testing.assert_close(
        ref.sample_actions_full(cond, x, uncond_prefix=unc, beta=1.0), base, atol=1e-5, rtol=1e-5
    )
    ref.cfg.cfg_form = "paper"
    assert (ref.sample_actions_full(cond, x, uncond_prefix=unc, beta=1.7) - base).abs().max() > 1e-4


def test_cond_uncond_share_image_and_head_rows():
    """Obs / subgoal rows never see text, and the text before the metadata is identical. So their K/V match between
    the cond and the uncond (metadata dropped) prefix in every layer; only the metadata, control mode and state rows
    differ."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GEMMA)
    c, u, nh = tokenize_prompt(
        tok, "peel vegetables", subtask="pick up the peeler", speed=8000, quality=5, mistake=False, control_mode="joint"
    )
    ref = _tiny_model(_tiny_cfg())
    ec, pc, ac, seg = _tiny_prefix(ref, c)
    eu, pu, au, _ = _tiny_prefix(ref, u)
    kc, _ = ref.prefix_forward(ec, pc, ac)
    ku, _ = ref.prefix_forward(eu, pu, au)
    shared = seg["text"][0] + nh
    for (k1, v1), (k2, v2) in zip(kc, ku):
        torch.testing.assert_close(k1[:, :, :shared], k2[:, :, :shared], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v1[:, :, :shared], v2[:, :, :shared], atol=1e-5, rtol=1e-5)
    assert (kc[-1][1][:, :, shared] - ku[-1][1][:, :, shared]).abs().max() > 1e-4
    print(f"\nshared rows {shared} of cond {ec.shape[1]} / uncond {eu.shape[1]}")


def test_prompt_token_counts():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GEMMA)
    cases = {
        "paper example": dict(
            task="peel vegetables",
            subtask="pick up the peeler",
            speed=8000,
            quality=5,
            mistake=False,
            control_mode="joint",
        ),
        "long task": dict(
            task="clean up the kitchen counter and put the dishes in the sink",
            subtask="pick up the blue bowl next to the cutting board",
            speed=2000,
            quality=5,
            mistake=False,
            control_mode="ee",
        ),
        "task only": dict(task="fold the shirt", control_mode="joint"),
    }
    for name, kw in cases.items():
        c, u, nh = tokenize_prompt(tok, kw.pop("task"), **kw)
        print(f"\n{name}: cond {len(c)} tokens, uncond {len(u)}, shared head {nh}")
        assert len(c) < 64


def test_cfg_one_pass_equals_two_prefixes():
    """CFG with one prefix pass (uncond tail rows appended to the cond sequence) == two separate prefixes."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GEMMA)
    c, u, nh = tokenize_prompt(
        tok, "peel vegetables", subtask="pick up the peeler", speed=8000, quality=5, mistake=False, control_mode="joint"
    )
    n_meta = len(c) - len(u)
    cfg = _tiny_cfg()
    ref = _tiny_model(cfg)
    ec, pc, ac, seg = _tiny_prefix(ref, c)
    eu, pu, au, _ = _tiny_prefix(ref, u)
    shared = seg["text"][0] + nh
    kvs, (mc, rc), (mu, ru) = ref.cfg_one_pass(ec, pc, ac, eu[:, shared:], shared, n_meta)
    kc, mc2, rc2 = ref.prefix_kv(ec, pc, ac)
    ku, mu2, ru2 = ref.prefix_kv(eu, pu, au)
    S = ec.shape[1]
    for (k, v), (k2, v2) in zip(kvs, ku):
        torch.testing.assert_close(k[:, :, S:], k2[:, :, shared:], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v[:, :, S:], v2[:, :, shared:], atol=1e-5, rtol=1e-5)
    x = torch.randn(1, cfg.action_horizon, cfg.action_dim, generator=torch.Generator().manual_seed(5))
    t = torch.full((1, cfg.action_horizon), 0.4)
    torch.testing.assert_close(
        ref.velocity_tok(x, t, kvs, mc, rc), ref.velocity_tok(x, t, kc, mc2, rc2), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        ref.velocity_tok(x, t, kvs, mu, ru), ref.velocity_tok(x, t, ku, mu2, ru2), atol=1e-5, rtol=1e-5
    )
    print(f"\none-pass CFG: {S} cond rows + {eu.shape[1] - shared} uncond tail rows (metadata {n_meta} tokens)")
