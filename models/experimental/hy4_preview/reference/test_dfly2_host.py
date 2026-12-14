# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of reference/dfly2.py (pure torch, no device): spec hy4_specs/dfly2_device_spec.md section 5, items 1
to 3, at small random dimensions.

* Item 1: against AngelSpec's own torch classes (``angelspec/models/draft/dfly2.py`` and what it builds on), loaded
  from the clone with the same state dict: x, z, c and the drafts of a block equal to fp32 tolerance. Dense form
  only (every history key kept), the one their CPU path computes; skipped when $HY4_ANGELSPEC is unset or the clone
  cannot be imported.
* Item 2: the absorbed latent attention equals the expanded one (keys and values through kv_b_proj) on explicit key
  lists, equals dense attention under the block-causal mask when the context is below the top-k, and, with a
  top-k-limited history, equals dense attention under the mask of exactly "the source row's picks below a, then
  the own block"; the list builder (a transcription of vLLM's ``_build_dfly_reuse_indices_kernel``) against the
  set definition of spec 1.4.
* Item 3: ``spec_generate`` equals plain greedy on a small backbone whose store the drafter shares, for an oracle
  drafter, a wrong one, scripted acceptance counts, the random drafter itself (its scratch rows in the backbone's
  store are harmless), a store end that stops the drafting, and a stop token; its walk is fused/mtp/plan.py's rule.
* The row scalar in both forms (``Folded``: the row's own 1 / RMS and one constant) against the reference.
* The parameter map against shard 245's header ($HY4_DFLY_HEADER) and the count 3,291,466,561 - 6,145; with the
  shard itself ($HY4_DFLY_SHARD, not on this host) a full-size block on random latents.
"""

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from models.experimental.hy4_preview.reference import dfly2 as D
from models.experimental.hy4_preview.reference.attention import AttentionConfig, rms_norm

HIDDEN, VOCAB, MASK, TOPK = 64, 101, 100, 6
LATENT = 24 + 8  # kv_lora + rope of the small config
ANGELSPEC = os.environ.get("HY4_ANGELSPEC") or "generated/hy4_preview/dfly2_ref/AngelSpec"
HEADER = os.environ.get("HY4_DFLY_HEADER") or "generated/hy4_preview/dfly2_ref/hf_headers/shard245.header.json"
SHARD = os.environ.get("HY4_DFLY_SHARD")


def small_cfg(topk=TOPK):
    return D.Dfly2Config(
        hidden_size=HIDDEN,
        vocab_size=VOCAB,
        intermediate_size=80,
        attention=AttentionConfig(
            hidden_size=HIDDEN,
            num_heads=4,
            q_lora_rank=32,
            kv_lora_rank=24,
            qk_nope_head_dim=12,
            qk_rope_head_dim=8,
            v_head_dim=16,
            norm_eps=1e-5,
            rope_theta=1e7,
        ),
        target_index_topk=topk,
        mask_token_id=MASK,
    )


def small_model(topk=TOPK, seed=7):
    """A small random drafter whose every part matters: non-unit norms, sinks, a gate, attention that is not
    uniform, a correction that is not zero."""
    torch.manual_seed(seed)
    model = D.Hy4Dfly2(small_cfg(topk)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2:
                p.mul_(20)
            elif name.endswith("learnable_sink_param"):
                p.add_(torch.randn_like(p))
            elif name == "mtp_fusion.gate":
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.add_(0.1 * torch.randn_like(p))
    return model


def tables(seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(VOCAB, HIDDEN, generator=g), torch.randn(VOCAB, HIDDEN, generator=g)


def random_stores(layers, filled, size, seed=5):
    """Latent rows of ``filled`` positions (what the backbone wrote), NaN above (never written)."""
    g = torch.Generator().manual_seed(seed)
    stores = []
    for _ in range(layers):
        s = torch.full((size, LATENT), float("nan"))
        s[:filled] = torch.randn(filled, LATENT, generator=g)
        stores.append(s)
    return stores


# ---------------------------------------------------------------------------------------------------------------
# config and parameters
# ---------------------------------------------------------------------------------------------------------------
HY4_DFLY_FIELDS = {  # tencent/Hy4 config.json, the fields read (copied from the file)
    "hidden_size": 6144,
    "vocab_size": 120832,
    "intermediate_size": 18432,
    "num_attention_heads": 64,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_theta": 10000000},
    "dfly_enable_ihc": False,
    "dfly_mtp_fusion": "slot0",
    "dfly_target_index_topk": 2048,
    "dfly_context_local_window": None,
    "dfly_enable_hidden_correction": True,
    "dfly_num_hidden_layers": 5,
    "dfly_mlp_type": "dense",
    "dfly_mask_token_id": 120009,
    "dfly_target_index_layer": [61, 65, 69, 73, 77],
    "dfly_target_kv_layers": [61, 65, 69, 73, 77],
    "dfly_attn_causal": True,
    "dfly_block_size": 7,
}


def test_config_from_hf():
    cfg = D.Dfly2Config.from_hf(HY4_DFLY_FIELDS)
    assert cfg == D.Dfly2Config()
    assert cfg.attention.norm_eps == 1e-5 and cfg.attention.scaling == 256**-0.5
    assert cfg.num_speculative_tokens == 6 and D.reuse_width(cfg.target_index_topk, 0, 6) == 2176
    path = os.environ.get("HY4_CONFIG_JSON")  # the checkpoint's own config.json, when given
    if path:
        assert D.Dfly2Config.from_hf(json.loads(Path(path).read_text())) == cfg


def test_parameter_map_and_count():
    """80 tensors loaded + the confidence head's 2 ignored = the 82 of shard 245; 3,291,466,561 - 6,145 values."""
    assert len(D.DFLY2_PARAMETERS) == 80
    small = small_model()
    for path in D.DFLY2_PARAMETERS.values():
        small.get_parameter(path)  # raises if the path is wrong
    assert sorted(p for p in D.DFLY2_PARAMETERS.values()) == sorted(n for n, _ in small.named_parameters())
    with torch.device("meta"):
        full = D.Hy4Dfly2()
    count = sum(p.numel() for p in full.parameters())
    assert count == 3_291_466_561 - 6_145, count
    per_layer = sum(p.numel() for p in full.layers[0].parameters())
    assert per_layer == 605_436_480 and sum(p.numel() for p in full.layers[0].mlp.parameters()) == 339_738_624
    if not Path(HEADER).is_file():
        pytest.skip(f"no shard 245 header at {HEADER} (set HY4_DFLY_HEADER): the names and shapes are not compared")
    header = {k: v for k, v in json.loads(Path(HEADER).read_text()).items() if k != "__metadata__"}
    local = {k[len(D.CHECKPOINT_PREFIX) :]: v for k, v in header.items()}
    assert set(local) == set(D.DFLY2_PARAMETERS) | set(D.IGNORED)
    for name, path in D.DFLY2_PARAMETERS.items():
        assert tuple(local[name]["shape"]) == tuple(full.get_parameter(path).shape), name
        assert local[name]["dtype"] == "BF16"
    assert sum(math.prod(v["shape"]) for v in local.values()) == 3_291_466_561


# ---------------------------------------------------------------------------------------------------------------
# the list builder (spec 1.4)
# ---------------------------------------------------------------------------------------------------------------
def expected_list(snapshot_row, anchor, window, topk, q, width):
    """Spec 1.4 written as sets, column by column: the history in the snapshot's order, the window, the block."""
    out = []
    for c in range(topk):
        p = int(snapshot_row[c])
        out.append(p if 0 <= p < anchor - window else -1)
    out += [max(anchor - window + c, -1) for c in range(window)]
    out += [anchor + c for c in range(q + 1)]
    return out + [-1] * (width - len(out))


@pytest.mark.parametrize("window", (0, 3))
def test_reuse_indices_transcription(window):
    g = torch.Generator().manual_seed(1)
    topk, W, slots, rows, requests = 20, 7, 4, 9, 3
    snapshots = torch.randint(-1, 60, (slots, rows, topk + 5), generator=g)  # picks above the anchor too
    layer_slots = [2, 0, 3]
    active = [True, False, True]
    source_rows = [4, 1, 8]
    anchors = [40, 10, 2]  # the last: a window that starts below position 0
    out = D.reuse_indices(snapshots, layer_slots, active, source_rows, anchors, topk, window, W)
    width = D.reuse_width(topk, window, W)
    assert out.shape == (3, requests * W, width) and width == 128 and out.dtype == torch.int32
    for layer, slot in enumerate(layer_slots):
        for req in range(requests):
            for q in range(W):
                got = out[layer, req * W + q].tolist()
                if not active[req]:
                    assert got == [-1] * width
                    continue
                row = snapshots[slot, source_rows[req]]
                assert got == expected_list(row, anchors[req], window, topk, q, width), (layer, req, q)
            # the history part is the same list for every row of a block
            hist = out[layer, req * W : (req + 1) * W, :topk]
            assert (hist == hist[0]).all()


def test_block_indices_hy4_shape():
    cfg = D.Dfly2Config()
    picks = [torch.randperm(5000)[:2048] for _ in range(5)]
    idx = D.block_indices(cfg, picks, anchor=3000, width=7)
    assert idx.shape == (5, 7, 2176)
    for i in range(5):
        hist = set(picks[i].tolist())
        for j in range(7):
            row = idx[i, j]
            assert set(row[:2048][row[:2048] >= 0].tolist()) == {p for p in hist if p < 3000}
            assert row[2048 : 2048 + j + 1].tolist() == list(range(3000, 3001 + j))
            assert (row[2049 + j :] == -1).all()


# ---------------------------------------------------------------------------------------------------------------
# item 2: absorbed == expanded; the explicit list == dense attention under the list's mask
# ---------------------------------------------------------------------------------------------------------------
def dense_attention(model, i, a, q_resid, cos, sin, store, allowed):
    """Attention over EVERY row of the store [P, latent] through kv_b_proj, the keys a row may not read removed by
    an additive mask (allowed: bool [W, P]); the arithmetic of HF's eager attention and AngelSpec's _attend_torch."""
    attn, c = model.layers[i].self_attn, model.cfg.attention
    keys, values = attn.keys_values(*store.float().split([c.kv_lora_rank, c.qk_rope_head_dim], dim=-1))
    q = model.queries(i, q_resid, cos, sin)
    mask = torch.zeros(allowed.shape).masked_fill(~allowed, torch.finfo(torch.float32).min)
    out = attn.core(q, keys, values, mask).transpose(0, 1).reshape(a.shape[0], -1)
    return F.linear(out * torch.sigmoid(F.linear(a, attn.linear_gate)), attn.o_proj)


def layer_inputs(model, i, anchor, W, seed=9):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(W, HIDDEN, generator=g)
    a = rms_norm(x, model.layers[i].input_layernorm, model.cfg.norm_eps)
    positions = torch.arange(anchor, anchor + W)
    cos, sin = model.rope(positions)
    q_resid, latent = model.latent(i, a, cos, sin)
    return a, q_resid, latent, cos, sin, positions


@pytest.mark.parametrize("limited", (False, True))
def test_absorbed_equals_expanded_and_dense(limited):
    """limited False: the context (11) is below the top-k (16): the list is every position below a and dense causal
    attention over the block is what the layer computes. True: the history is a subset (the source row's picks,
    with entries at and above a that the builder must drop and -1 holes)."""
    topk, anchor, W = 16, 11, 7
    model = small_model(topk)
    g = torch.Generator().manual_seed(2)
    for i in range(model.cfg.num_layers):
        store = random_stores(1, anchor, anchor + W, seed=10 + i)[0]
        a, q_resid, latent, cos, sin, positions = layer_inputs(model, i, anchor, W, seed=20 + i)
        store[positions] = latent  # the draft's scratch rows, written before any row reads
        if limited:
            picks = torch.randperm(anchor, generator=g)[:5].tolist() + [anchor + 2, -1, anchor + 9]
        else:
            picks = torch.randperm(anchor, generator=g).tolist()
        idx = D.block_indices(model.cfg, [picks], anchor, W)[0]
        absorbed = model.attend(i, a, q_resid, cos, sin, store, idx, "absorbed")
        expanded = model.attend(i, a, q_resid, cos, sin, store, idx, "expanded")
        assert torch.allclose(absorbed, expanded, rtol=1e-4, atol=1e-4), (absorbed - expanded).abs().max()
        allowed = torch.zeros(W, anchor + W, dtype=torch.bool)
        history = {p for p in picks if 0 <= p < anchor}
        for j in range(W):
            allowed[j, sorted(history)] = True
            allowed[j, anchor : anchor + j + 1] = True
        if not limited:
            assert (allowed == (torch.arange(anchor + W)[None] <= positions[:, None])).all()  # block-causal
        dense = dense_attention(model, i, a, q_resid, cos, sin, store, allowed)
        assert torch.allclose(absorbed, dense, rtol=1e-4, atol=1e-4), (absorbed - dense).abs().max()


def test_explicit_lists_with_holes():
    """A list is read as the set of its positions: permuting its entries and adding -1 slots change nothing."""
    model, anchor, W = small_model(32), 20, 4
    store = random_stores(1, anchor, anchor + W)[0]
    a, q_resid, latent, cos, sin, positions = layer_inputs(model, 0, anchor, W)
    store[positions] = latent
    g = torch.Generator().manual_seed(4)
    base = torch.full((W, 40), -1)
    for j in range(W):
        keys = torch.cat([torch.randperm(anchor, generator=g)[:9], positions[: j + 1]])
        base[j, : keys.numel()] = keys
    shuffled = torch.full((W, 64), -1)
    for j in range(W):
        cols = torch.randperm(64, generator=g)[: base.shape[1]]
        shuffled[j, cols] = base[j]
    for form in ("absorbed", "expanded"):
        one = model.attend(0, a, q_resid, cos, sin, store, base, form)
        two = model.attend(0, a, q_resid, cos, sin, store, shuffled, form)
        assert torch.allclose(one, two, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------
# item 1: AngelSpec's classes
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def angelspec():
    if not Path(ANGELSPEC).is_dir():
        pytest.skip(f"no AngelSpec clone at {ANGELSPEC} (set HY4_ANGELSPEC)")
    sys.path.insert(0, ANGELSPEC)
    try:
        from angelspec.models.draft.dfly2 import DFly2Config, DFly2DraftModel
        from angelspec.models.draft.mtp import _interleaved_to_split_rope
    except Exception as e:  # noqa: BLE001 - any import failure means the clone cannot be used here
        pytest.skip(f"AngelSpec cannot be imported: {e!r}")
    finally:
        sys.path.remove(ANGELSPEC)
    return SimpleNamespace(Config=DFly2Config, Model=DFly2DraftModel, to_split=_interleaved_to_split_rope)


def angelspec_twin(ns, model):
    """AngelSpec's DFly2 drafter at the small config, holding ``model``'s weights (and the backbone's embedding)."""
    c = model.cfg
    a = c.attention
    cfg = ns.Config(
        hidden_size=c.hidden_size,
        intermediate_size=c.intermediate_size,
        num_hidden_layers=c.num_layers,
        num_attention_heads=a.num_heads,
        num_key_value_heads=a.num_heads,
        vocab_size=c.vocab_size,
        rms_norm_eps=c.norm_eps,
        rope_theta=a.rope_theta,
        num_target_layers=1,
        target_hidden_size=c.hidden_size,
        mask_token_id=c.mask_token_id,
        attention_type="mla",
        q_lora_rank=a.q_lora_rank,
        kv_lora_rank=a.kv_lora_rank,
        qk_nope_head_dim=a.qk_nope_head_dim,
        qk_rope_head_dim=a.qk_rope_head_dim,
        v_head_dim=a.v_head_dim,
        gated_mla=True,
        learnable_sink=True,
        enable_hidden_correction=True,
        mtp_fusion="slot0",
        dsa_backend="torch",
    )
    twin = ns.Model(cfg).eval()
    return twin


def test_against_angelspec(angelspec):
    """One block of 7 rows over a context of 11 (below the top-k: the dense form), every module of the drafter."""
    model = small_model(topk=16)
    embedding, lm_head = tables()
    twin = angelspec_twin(angelspec, model)
    ours = {k: v for k, v in model.state_dict().items()}
    state = {}
    for name, path in D.DFLY2_PARAMETERS.items():
        state[f"layers.{name}" if name[0].isdigit() else name] = ours[path]
    state["embed_tokens.weight"] = embedding
    missing, unexpected = twin.load_state_dict(state, strict=False)
    assert not unexpected and sorted(missing) == sorted(
        ["context_proj.weight", "context_norm.weight", "confidence_head.proj.weight", "confidence_head.proj.bias"]
    ), missing

    anchor, W, bonus = 11, 7, 42
    g = torch.Generator().manual_seed(8)
    hidden = torch.randn(HIDDEN, generator=g)
    stores = random_stores(5, anchor, anchor + W, seed=12)
    picks = [torch.randperm(anchor, generator=g) for _ in range(5)]  # every position below a, in some order
    rec = {}
    drafts = model.draft_block(
        embedding, lm_head, bonus, hidden, anchor, [s.clone() for s in stores], picks, 6, record=rec
    )

    kv = model.cfg.attention.kv_lora_rank
    with torch.no_grad(), torch._dynamo.config.patch(disable=True):
        block = embedding[[bonus] + [MASK] * (W - 1)]
        x = block + twin.mtp_fusion(block[:1], hidden[None], W)[0]
        latents = [torch.cat([s[:anchor, :kv], angelspec.to_split(s[:anchor, kv:])], dim=-1)[None] for s in stores]
        keep = SimpleNamespace(mask_mod=lambda b, h, q, k: (k < anchor) | (k - anchor <= q))
        z = twin(
            draft_input_ids=None,
            context_feature=None,
            draft_position_ids=torch.arange(anchor, anchor + W)[None],
            context_position_ids=torch.arange(anchor)[None],
            block_mask=keep,
            noise_embedding=x[None],
            context_latents=latents,
        )[0]
        prev = [bonus] + drafts[:-1]  # the twin's correction is teacher-forced with our drafts
        c = torch.cat([twin.hidden_correction(z[s + 1 : s + 2], embedding[[prev[s]]]) for s in range(W - 1)])
    assert torch.allclose(rec["x"], x, rtol=1e-5, atol=1e-5), (rec["x"] - x).abs().max()
    assert torch.allclose(rec["z"], z, rtol=1e-4, atol=1e-4), (rec["z"] - z).abs().max()
    assert torch.allclose(rec["c"], c, rtol=1e-4, atol=1e-4), (rec["c"] - c).abs().max()
    assert F.linear(c, lm_head).argmax(-1).tolist() == drafts
    print(f"AngelSpec twin: max |dz| {(rec['z'] - z).abs().max():.2e}, max |dc| {(rec['c'] - c).abs().max():.2e}")


# ---------------------------------------------------------------------------------------------------------------
# the row scalar in both forms (spec 3.4)
# ---------------------------------------------------------------------------------------------------------------
def test_folded_forms():
    model = small_model()
    embedding, lm_head = tables()
    g = torch.Generator().manual_seed(6)
    h = 3.0 * torch.randn(HIDDEN, generator=g)
    r = float(D.row_scale(h[None])[0])
    assert torch.allclose(rms_norm(h[None], torch.ones(HIDDEN), 1e-5), h[None] * r)
    W, bonus = 7, 17
    ref = model.block_input(embedding, bonus, h, W)
    own = D.Folded(model, embedding)
    assert torch.allclose(own.block_input(bonus, h, W), ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(D.Folded(model, embedding, fusion_scalar=r).block_input(bonus, h, W), ref, atol=1e-5)
    off = D.Folded(model, embedding, fusion_scalar=1.3 * r).block_input(bonus, h, W)
    assert not torch.allclose(off[0], ref[0], atol=1e-3) and torch.equal(off[1:], ref[1:])
    # the one deviation: a bonus equal to the mask id gets the unfused table row
    dev = own.block_input(MASK, h, W)
    assert torch.allclose(dev[0], embedding[MASK] + r * own.fusion_hidden(h[None])[0], atol=1e-5)
    assert not torch.allclose(dev[0], model.block_input(embedding, MASK, h, W)[0], atol=1e-3)
    # the correction: halves once, then a step a token
    z = torch.randn(W, HIDDEN, generator=g)
    prev = torch.randint(0, VOCAB, (W,), generator=g)
    A, B = own.halves(z)
    assert torch.allclose(own.step(z, A, B, prev), model.correct(z, embedding[prev]), rtol=1e-5, atol=1e-5)
    rz = D.row_scale(z)
    for s in range(W):  # one constant equal to a row's own scalar gives that row exactly
        A1, B1 = D.Folded(model, embedding, correction_scalar=float(rz[s])).halves(z[s : s + 1])
        assert torch.allclose(A1[0], A[s], atol=1e-6) and torch.allclose(B1[0], B[s], atol=1e-6)
    # a whole block in the folded form: the same drafts
    anchor = 9
    stores = random_stores(5, anchor, anchor + W)
    picks = [torch.randperm(anchor) for _ in range(5)]
    plain_rec, folded_rec = {}, {}
    plain = model.draft_block(
        embedding, lm_head, bonus, h, anchor, [s.clone() for s in stores], picks, record=plain_rec
    )
    folded = model.draft_block(
        embedding, lm_head, bonus, h, anchor, [s.clone() for s in stores], picks, folded=own, record=folded_rec
    )
    assert folded == plain and torch.allclose(folded_rec["c"], plain_rec["c"], rtol=1e-4, atol=1e-4)
    # the constant form runs (its cost is priced on real rows, WP2 / U15)
    const = D.Folded(model, embedding, fusion_scalar=r, correction_scalar=float(rz.mean()))
    assert (
        len(model.draft_block(embedding, lm_head, bonus, h, anchor, [s.clone() for s in stores], picks, folded=const))
        == 6
    )


def test_device_formats_switch():
    """The host control's switch: matrices rounded (here to BFP8 values), tables to BF16; the drafter still runs and
    stays close to fp32 on a random block."""
    from models.experimental.hy4_preview.reference.lm_head import bfp8_values

    model = small_model()
    embedding, lm_head = tables()
    # BFP8 runs of 16 along the input dim; the small kv_b_proj (24 wide) as BF16
    rounded = model.rounded(lambda w: bfp8_values(w) if w.shape[-1] % 16 == 0 else w.to(torch.bfloat16).float())
    assert not torch.equal(rounded.layers[0].mlp.gate_proj, model.layers[0].mlp.gate_proj)
    assert torch.equal(rounded.layers[0].input_layernorm, model.layers[0].input_layernorm)
    bf16 = lambda t: t.to(torch.bfloat16).float()
    folded = D.Folded(rounded, embedding, tables=bf16)
    anchor, W = 9, 7
    stores = random_stores(5, anchor, anchor + W)
    picks = [torch.randperm(anchor) for _ in range(5)]
    a, b = {}, {}
    model.draft_block(embedding, lm_head, 5, torch.randn(HIDDEN), anchor, [s.clone() for s in stores], picks, record=a)
    rounded.draft_block(
        embedding, lm_head, 5, torch.randn(HIDDEN), anchor, [s.clone() for s in stores], picks, folded=folded, record=b
    )
    assert torch.isfinite(b["z"]).all() and torch.isfinite(b["c"]).all()


# ---------------------------------------------------------------------------------------------------------------
# item 3: speculative greedy == plain greedy
# ---------------------------------------------------------------------------------------------------------------
MAX_POSITIONS = 96


class ToyBackbone:
    """A small causal backbone with five layers, each a "paired" layer: its rows go into a latent store the drafter
    shares (D.Backbone). A layer appends every row of the pass first, then each row picks the top-TOPK of the
    positions up to its own by an index score and attends those. Float64 and one row at a time, so a row's result
    is a function of its token, its position and the store rows it reads, to the last bit. A position nobody wrote
    holds NaN, and reading one fails."""

    def __init__(self, layers=5, seed=11):
        g = torch.Generator().manual_seed(seed)
        rnd = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
        self.layers = layers
        self.emb, self.head = rnd(VOCAB, HIDDEN), rnd(VOCAB, HIDDEN)
        s = 1.0 / math.sqrt(HIDDEN)
        self.wk = [rnd(LATENT, HIDDEN) * s for _ in range(layers)]
        self.wi = [rnd(LATENT, HIDDEN) * s for _ in range(layers)]
        self.wq = [rnd(LATENT, HIDDEN) * s for _ in range(layers)]
        self.wv = [rnd(HIDDEN, LATENT) / math.sqrt(LATENT) for _ in range(layers)]
        self.wm = [rnd(HIDDEN, HIDDEN) * s for _ in range(layers)]
        self.pos = rnd(MAX_POSITIONS, LATENT) * 0.5
        self.reset()

    def reset(self):
        self.stores = [
            torch.full((MAX_POSITIONS, LATENT), float("nan"), dtype=torch.float64) for _ in range(self.layers)
        ]
        self.passes = 0

    def store(self, i):
        return self.stores[i]

    def run(self, tokens, start):
        W = len(tokens)
        h = [self.emb[t].clone() for t in tokens]
        picks = [torch.full((W, TOPK), -1, dtype=torch.long) for _ in range(self.layers)]
        for l in range(self.layers):
            for r in range(W):  # the appends of the whole pass
                self.stores[l][start + r] = torch.tanh(self.wk[l] @ h[r]) + self.pos[start + r]
            for r in range(W):  # then the reads
                entries = self.stores[l][: start + r + 1]
                assert torch.isfinite(entries).all(), f"row {r} at {start + r} read a position nobody wrote"
                top = (entries @ (self.wi[l] @ h[r])).topk(min(TOPK, entries.shape[0])).indices
                picks[l][r, : top.numel()] = top
                p = torch.softmax(entries[top] @ (self.wq[l] @ h[r]) / math.sqrt(LATENT), dim=0)
                h[r] = h[r] + torch.tanh(self.wv[l] @ (p @ entries[top]))
                h[r] = h[r] + 0.5 * torch.tanh(self.wm[l] @ h[r])
        hidden = torch.stack([v * torch.rsqrt(v.square().mean()) for v in h])
        self.passes += 1
        return D.BackboneRows((hidden @ self.head.t()).argmax(-1), hidden, picks)


class Scripted:
    """Drafts from the known continuation: right on the first ``right(anchor)`` drafts, then wrong; with ``right``
    None on the first 0, 1, .., n drafts of successive blocks, cycling."""

    def __init__(self, truth, right=None):
        self.truth, self.right, self.blocks = truth, right, []

    def __call__(self, state, n):
        want = self.truth[state.anchor + 1 : state.anchor + 1 + n]
        assert len(want) == n, "the continuation is too short for this block"
        m = len(self.blocks) % (n + 1) if self.right is None else self.right(state.anchor)
        self.blocks.append(m)
        return [t if j < m else (t + 1 + j) % VOCAB for j, t in enumerate(want)]


PROMPTS = ([3, 14, 15, 92, 65, 35, 89, 79, 32, 38], [2, 71, 82], [50])


@pytest.fixture(scope="module")
def toy():
    return ToyBackbone()


@pytest.fixture(scope="module")
def plain(toy):
    out = {}
    for k, prompt in enumerate(PROMPTS):
        toy.reset()
        out[k] = D.greedy_generate(toy, prompt, 48)
        assert len(out[k]) == 48
    return out


@pytest.mark.parametrize("n", (1, 3, 6))
def test_spec_generate_equals_plain(toy, plain, n):
    limit = 40
    for k, prompt in enumerate(PROMPTS):
        want = plain[k][:limit]
        truth = list(prompt) + plain[k]  # by position
        drafters = {
            "oracle": Scripted(truth, lambda p: n),
            "wrong": Scripted(truth, lambda p: 0),
            "mixed": Scripted(truth, lambda p: ((p + 3 * k) * 2654435761 >> 9) % (n + 1)),
        }
        drafters.update({f"right{m}": Scripted(truth, lambda p, m=m: m) for m in range(1, n)})
        drafters["cycle"] = Scripted(truth)
        for name, drafter in drafters.items():
            toy.reset()
            got = D.spec_generate(toy, drafter, prompt, limit, n)
            assert got.tokens == want, (name, k)
            assert got.accepted == drafter.blocks[: len(got.accepted)], name  # the scripted counts, exactly
            if name == "oracle":
                assert all(a == n for a in got.accepted) and got.passes < limit
            if name == "wrong":
                assert all(a == 0 for a in got.accepted) and got.passes == limit
        assert set(drafters["cycle"].blocks) == set(range(n + 1)), drafters["cycle"].blocks


@pytest.mark.parametrize("n", (2, 6))
def test_dfly2_drafter_equals_plain(toy, plain, n):
    """The random drafter on the backbone's own stores: it writes its scratch rows a .. a + n into the five stores
    before the verify of the same positions; the tokens are still plain greedy's (nothing reads a scratch row)."""
    model = small_model(TOPK)
    for k, prompt in enumerate(PROMPTS):
        toy.reset()
        drafter = D.Dfly2Drafter(model, toy, toy.emb, toy.head)
        got = D.spec_generate(toy, drafter, prompt, 40, n)
        assert got.tokens == plain[k][:40] and drafter.blocks == len(got.accepted) > 0
        print(f"prompt {k}, n {n}: {drafter.blocks} blocks, accepted by depth {got.by_depth(n)}, tau {got.tau:.2f}")


def test_draft_writes_scratch_rows(toy):
    """KV Share: after a draft the stores hold the drafter's latents at a .. a + n, exactly what its layers wrote."""
    model = small_model(TOPK)
    toy.reset()
    rows = toy.run(PROMPTS[0], 0)
    a = len(PROMPTS[0])
    before = [s.clone() for s in toy.stores]
    rec = {}
    state = D.DraftState(int(rows.ids[-1]), a, rows.hidden[-1], [p[-1] for p in rows.picks])
    model.draft_block(toy.emb, toy.head, state.bonus, state.hidden, a, toy.stores, state.picks, 6, record=rec)
    for i, layer in enumerate(rec["layers"]):
        assert torch.equal(toy.stores[i][:a], before[i][:a])  # the history is read, never written
        assert torch.equal(toy.stores[i][a : a + 7], layer.latent.double())
        assert torch.isnan(toy.stores[i][a + 7 :]).all()
    # the source row's picks are all below a: the builder's < a filter drops nothing here
    assert all(int(p.max()) < a for p in state.picks)


def test_rope_delta_reaches_the_angles(toy, monkeypatch):
    """A non-zero rope_delta (spec 2.3; WP0's open item F0.3): the draft layers' RoPE angles are those of position +
    delta, the store addresses stay the token positions. The block with delta 3 equals, bit for bit, the block with
    delta 0 whose rope() is shifted by 3 by hand, and differs from the block with delta 0; the scratch rows land at
    a .. a + n in both."""
    model = small_model(TOPK)
    toy.reset()
    rows = toy.run(PROMPTS[0], 0)
    a = len(PROMPTS[0])
    state = D.DraftState(int(rows.ids[-1]), a, rows.hidden[-1], [p[-1] for p in rows.picks])

    def block(delta):
        stores, rec = [s.clone() for s in toy.stores], {}
        model.draft_block(
            toy.emb, toy.head, state.bonus, state.hidden, a, stores, state.picks, 6, rope_delta=delta, record=rec
        )
        return rec["z"], stores

    z0, _ = block(0)
    z3, s3 = block(3)
    rope = model.rope
    monkeypatch.setattr(model, "rope", lambda positions, rope_delta=0: rope(positions + 3, rope_delta))
    zs, ss = block(0)
    assert torch.equal(z3, zs) and not torch.allclose(z0, z3)
    for i in range(len(s3)):
        assert torch.equal(s3[i][a : a + 7], ss[i][a : a + 7]) and torch.isnan(s3[i][a + 7 :]).all()


def test_walk_is_plans_rule(toy, plain):
    """spec_generate's accepted count of every block is fused/mtp/plan.py's accepted_count of the same rows."""
    from models.experimental.hy4_preview.fused.mtp import plan as P

    class Recording:
        def __init__(self, inner):
            self.inner, self.log = inner, []

        def store(self, i):
            return self.inner.store(i)

        def run(self, tokens, start):
            rows = self.inner.run(tokens, start)
            self.log.append((list(tokens), rows.ids.tolist()))
            return rows

    n, prompt = 4, PROMPTS[0]
    truth = list(prompt) + plain[0]
    toy.reset()
    rec = Recording(toy)
    got = D.spec_generate(rec, Scripted(truth, lambda p: (p * 3) % (n + 1)), prompt, 40, n)
    blocks = [(t, ids) for t, ids in rec.log[1:] if len(t) > 1]
    assert [P.accepted_count(t[1:], ids) for t, ids in blocks] == got.accepted


def test_store_end_and_stop(toy, plain):
    """No draft where the block would pass the store's end (vLLM's anchor + W <= max_model_len): those passes run
    one row and the tokens stay plain greedy's; a stop token ends generation where plain greedy's would."""
    n, prompt, limit = 6, PROMPTS[0], 40
    truth = list(prompt) + plain[0]
    max_len = len(prompt) + 30
    toy.reset()
    got = D.spec_generate(toy, Scripted(truth, lambda p: p % 3), prompt, limit, n, max_len=max_len)
    assert got.tokens == plain[0][:limit]
    assert 1 in got.widths and all(w in (1, n + 1) for w in got.widths)
    toy.reset()
    stop = (plain[0][12],)
    first = plain[0].index(stop[0])
    got = D.spec_generate(toy, Scripted(truth, lambda p: n), prompt, limit, n, stop=stop)
    assert got.tokens == plain[0][: first + 1]
    toy.reset()
    assert D.greedy_generate(toy, prompt, limit, stop=stop) == plain[0][: first + 1]


# ---------------------------------------------------------------------------------------------------------------
# shard 245 (not on this host: skipped)
# ---------------------------------------------------------------------------------------------------------------
def test_shard_block_end_to_end():
    if not SHARD or not Path(SHARD).is_file():
        pytest.skip("HY4_DFLY_SHARD does not name shard 245 (model-00245-of-00245.safetensors)")
    available_gb = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    if available_gb < 40:
        pytest.skip(f"only {available_gb:.0f} GB of host memory available (the drafter is 13 GB in fp32)")
    model = D.Hy4Dfly2.from_shard(SHARD)
    assert sum(p.numel() for p in model.parameters()) == 3_291_466_561 - 6_145
    cfg = model.cfg
    g = torch.Generator().manual_seed(0)
    embedding = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.02
    lm_head = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * 0.02
    anchor, W = 3000, cfg.block_size
    stores = []
    for _ in range(cfg.num_layers):
        s = torch.full((anchor + W, cfg.attention.latent_dim), float("nan"))
        s[:anchor] = torch.randn(anchor, cfg.attention.latent_dim, generator=g)
        stores.append(s)
    picks = [torch.randperm(anchor, generator=g)[: cfg.target_index_topk] for _ in range(cfg.num_layers)]
    rec = {}
    drafts = model.draft_block(
        embedding, lm_head, 1000, torch.randn(cfg.hidden_size, generator=g), anchor, stores, picks, record=rec
    )
    assert (
        len(drafts) == cfg.num_speculative_tokens and torch.isfinite(rec["z"]).all() and torch.isfinite(rec["c"]).all()
    )
    assert rec["indices"].shape == (5, W, 2176)
