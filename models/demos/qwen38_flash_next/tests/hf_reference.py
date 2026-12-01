# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Official HF qwen4_exp sub-layers (transformers main) as references for the device tests.

Modules are built from the real Qwen/Qwen3.8-Flash-Next text config with seeded random weights, rounded
to bf16 so the reference and the device use identical weights. Decode references are the causal outputs
at the new positions of one full-sequence pass (equal to incremental decode for causal layers).
"""

import copy
import functools
import math
import os
from unittest import mock

import torch
from transformers import AutoConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from models.demos.qwen38_flash_next.tt.rope import hf_rope_config, rope_parameters_without_vllm
from models.demos.qwen38_flash_next.tt.weight_mapping import Qwen4ExpCheckpoint, hub_snapshot, load_qwen4_exp_state_dict

# The served YaRN RoPE (vLLM --hf-overrides text_config.rope_parameters of the customer spec): context 262,144 -> 1M.
YARN_ROPE_PARAMETERS = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "rope_type": "yarn",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "factor": 4.0,
    "original_max_position_embeddings": 262144,
}


def text_config(**overrides):
    """Flash-Next text config (config files only, no weights), eager attention, optional field overrides. The RoPE
    is the one Qwen38FlashNextModelArgs runs without vLLM (rope.rope_parameters_without_vllm: QWEN38_HF_OVERRIDES, else
    the model card's YaRN; 'none': config.json's); a rope_parameters override wins."""
    path = os.environ.get("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    if not os.path.isfile(os.path.join(path, "config.json")):
        path = hub_snapshot(path, ["*.json"])
    cfg = copy.deepcopy(AutoConfig.from_pretrained(path).get_text_config())
    cfg._attn_implementation = "eager"
    served, _ = rope_parameters_without_vllm(cfg.rope_parameters)
    if served is not None:
        cfg.rope_parameters = served
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def text_position_ids(B, T, start=0):
    """Text M-RoPE position ids [3, B, T]: start .. start + T - 1 on all three streams."""
    return (start + torch.arange(T))[None, None].expand(3, B, T)


def rotary_embedding(cfg):
    """HF rotary embedding of cfg with the served YaRN correction range. HF computes the range from the override's
    original_max_position_embeddings, the server of the GPU references from a multiple of it (tt/rope.py
    hf_rope_config), so every reference builds its rotary embedding here, and a full HF model gets this one in place of
    the one it builds from cfg."""
    return hf.Qwen4ExpTextRotaryEmbedding(hf_rope_config(cfg))


def _bf16_weights(module):
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    return module.eval()


def state_dict(module):
    """bf16 HF-named weights for the TT loaders."""
    return {k: v.to(torch.bfloat16) for k, v in module.state_dict().items()}


# ---------------------------------------------------------------------------------------------- GDN
def gdn(cfg, seed=0, layer_idx=0):
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextGatedDeltaNet(cfg, layer_idx=layer_idx)
    with torch.no_grad():  # defaults are ones / constant: perturb so a wrong per-head layout cannot hide
        m.dt_bias.uniform_(-1, 1)
        m.norm.weight.normal_(1.0, 0.1)
    return _bf16_weights(m)


@torch.no_grad()
def run_gdn(m, x):
    """x [B, T, H] -> [B, T, H] (fp32)."""
    return m(x.float())


# ---------------------------------------------------------------------------------------- attention
def attention(cfg, seed=0, layer_idx=3):
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextAttention(cfg, layer_idx=layer_idx)
    with torch.no_grad():  # zero-centred (1 + w) norms start at 0: perturb them
        m.q_norm.weight.normal_(0, 0.1)
        m.k_norm.weight.normal_(0, 0.1)
    return _bf16_weights(m)


@torch.no_grad()
def run_attention(m, cfg, x, start=0):
    """Causal gated attention over x [B, T, H] at positions start..start+T-1 (text-only M-RoPE; no earlier tokens)
    -> [B, T, H]."""
    B, T, _ = x.shape
    x = x.float()
    cos, sin = rotary_embedding(cfg)(x, text_position_ids(B, T, start))
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None].expand(B, 1, T, T)
    out, _ = m(x, (cos, sin), mask)
    return out


@torch.no_grad()
def run_attention_with_selection(m, cfg, x, selection, start=0):
    """run_attention with the given token selection (bool [T, T], True = visible) in place of the layer's own
    QSA indexer, e.g. to run the HF attention with the device indexer's selection."""
    T = x.shape[1]
    # This is the reference the device attention is judged against: reject a malformed selection up front.
    assert selection.dtype == torch.bool, f"selection must be a bool mask, got {selection.dtype}"
    assert selection.shape == (T, T), f"selection must be [T, T] = [{T}, {T}], got {list(selection.shape)}"
    assert not selection.triu(1).any(), "selection exposes future tokens"
    selected = torch.zeros(T, T).masked_fill(~selection, float("-inf"))[None, None]
    with mock.patch.object(m.indexer, "forward", lambda *args, **kwargs: selected):
        return run_attention(m, cfg, x, start)


# -------------------------------------------------------------------------------------- QSA indexer
def qsa_indexer(cfg, seed=0, layer_idx=3):
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextQSAIndexer(cfg, layer_idx=layer_idx)
    with torch.no_grad():  # zero-centred (1 + w) norms start at 0: perturb them
        m.q_layernorm.weight.normal_(0, 0.1)
        m.k_layernorm.weight.normal_(0, 0.1)
    return _bf16_weights(m)


@torch.no_grad()
def run_qsa_indexer(m, cfg, x, start=0):
    """QSA selection over x [B, T, H] at positions start..start+T-1 -> bool mask [B, 1, T, T] (True = visible).
    Equals the causal mask while every query sees at most indexer_budget // indexer_compress_ratio blocks."""
    B, T, _ = x.shape
    x = x.float()
    cos, sin = rotary_embedding(cfg)(x, text_position_ids(B, T, start))
    causal = torch.ones(T, T, dtype=torch.bool).tril()[None, None].expand(B, 1, T, T)
    return m(x, (cos, sin), causal, None)


def _qsa_queries_and_block_keys(m, cfg, x, start=0):
    """HF indexer math of a causal prefill over x [B, T, H] at positions start..start+T-1: queries [B, T, n_heads, d]
    (normed, RoPE) and the pooled block keys [B, T / ratio, d] (mean of each complete block's keys, k_layernorm, RoPE
    at its first token)."""
    B, T, _ = x.shape
    x = x.float()
    r, d = m.compress_ratio, m.index_head_dim
    cos, sin = rotary_embedding(cfg)(x, text_position_ids(B, T, start))
    q, k = torch.split(m.index_qk_proj(x), [m.index_n_heads * d, d], dim=-1)
    q = hf.apply_rotary_pos_emb(m.q_layernorm(q.reshape(B, T, -1, d)), cos=cos, sin=sin, unsqueeze_dim=2)
    n = T // r * r  # tokens in complete blocks; a partial last block is never pooled
    blocks = m.k_layernorm(k[:, :n].reshape(B, T // r, r, d).mean(dim=2))  # [B, T / r, d]
    cos, sin = cos[:, :n:r], sin[:, :n:r]  # each block's first position
    blocks = hf.apply_rotary_pos_emb(blocks[:, :, None], cos=cos, sin=sin, unsqueeze_dim=2)[:, :, 0]
    return q, blocks


@torch.no_grad()
def qsa_block_keys(m, cfg, x, start=0):
    """Pooled block keys [B, T / ratio, d] of the complete blocks of x [B, T, H]: what the device indexer caches."""
    return _qsa_queries_and_block_keys(m, cfg, x, start)[1]


@torch.no_grad()
def qsa_block_scores(m, cfg, x, start=0):
    """fp32 block scores [B, T, T / ratio] of a causal prefill, vectorised from the HF indexer's per-query loop
    (blocks are the same for every query: tokens ratio*b .. ratio*b + ratio-1). Entries of blocks a query
    does not see complete are -inf, so top-k over a row is the HF block selection."""
    T = x.shape[1]
    r, d = m.compress_ratio, m.index_head_dim
    q, blocks = _qsa_queries_and_block_keys(m, cfg, x, start)
    scores = torch.relu(torch.einsum("bthd,bnd->btnh", q, blocks)).sum(-1) / math.sqrt(d)
    complete = r * torch.arange(T // r)[None] + (r - 1) <= torch.arange(T)[:, None]
    return scores.masked_fill(~complete, float("-inf"))


# ---------------------------------------------------------------------------------------------- MoE
def moe(cfg, seed=0):
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextSparseMoeBlock(cfg)
    h, i = cfg.hidden_size, cfg.moe_intermediate_size
    with torch.no_grad():  # router starts at zeros and experts uninitialised (torch.empty)
        # Router logits spread over a few units, so the top-k choice is not decided by rounding noise.
        m.gate.weight.normal_(0, 4 * h**-0.5)
        m.experts.gate_up_proj.normal_(0, h**-0.5)
        m.experts.down_proj.normal_(0, i**-0.5)
    return _bf16_weights(m)


@torch.no_grad()
def router(m, x):
    """x [N, H] -> (logits [N, E], weights [N, k], indices [N, k]) from the HF router."""
    logits, weights, indices = m.gate(x.float())
    return logits, weights, indices


@torch.no_grad()
def run_moe(m, x, indices=None):
    """x [N, H] -> [N, H]. indices [N, k]: route to these experts (weights still from the HF router
    logits) instead of the router's own choice -- for checking the rest of the block when bf16 rounding
    legitimately swaps near-tied experts."""
    x = x.float()
    if indices is None:
        return m(x[None])[0]
    logits, _, _ = router(m, x)
    idx = indices.long()
    w = logits.softmax(-1).gather(-1, idx)
    if m.gate.norm_topk_prob:
        w = w / w.sum(-1, keepdim=True)
    routed = m.experts(x, idx, w)
    shared = torch.sigmoid(m.shared_expert_gate(x)) * m.shared_expert(x)
    return routed + shared


# ---------------------------------------------------------------------------------- hyper-connections
def hyper_connection(cfg, seed=0, combine=True):
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextGatedResidual(cfg, use_combine=combine)
    with torch.no_grad():  # zero-centred (1 + w) norm starts at 0: perturb it, per stream
        m.hc_norm.weight.normal_(0, 0.1)
    return _bf16_weights(m)


@torch.no_grad()
def run_hyper_connection(m, h, y=None):
    """h [B, T, 4H], block output y [B, T, H] -> (block input [B, T, H], stream gains [B, T, 4], new residual
    [B, T, 4H]); the final mixer (no injection) returns (block input, None, None)."""
    if m.block_inject_weight is None:
        return m(h.float()), None, None
    x, hyper_input, inj = m(h.float())
    post = hyper_input + (y.float().unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    return x, inj, post


# ---------------------------------------------------------------------------------------------- PLE
class _PrecomputedPLEEmbedding(torch.nn.Module):
    """Lightweight replacement for the large HF N-gram embedding table."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.embeddings = None

    def forward(self, input_ids, past_key_values=None):
        if self.embeddings is None:
            raise RuntimeError("Set precomputed PLE embeddings before forward")
        return self.embeddings


def ple(cfg, seed=0, layer_idx=None, ple_layer_index=0, lightweight=False):
    """Build HF PLE, optionally without allocating the N-gram table."""
    if layer_idx is None:
        layer_idx = cfg.ple_layer_ids[ple_layer_index] - 1

    torch.manual_seed(seed)

    if lightweight:
        from unittest.mock import patch

        # Replace only the embedding constructor while building the layer.
        with patch.object(
            hf,
            "Qwen4ExpTextNGramEmbedding",
            _PrecomputedPLEEmbedding,
        ):
            m = hf.Qwen4ExpTextPLELayer(
                cfg,
                layer_idx=layer_idx,
                ple_layer_index=ple_layer_index,
            )
    else:
        m = hf.Qwen4ExpTextPLELayer(
            cfg,
            layer_idx=layer_idx,
            ple_layer_index=ple_layer_index,
        )

    return _bf16_weights(m)


@torch.no_grad()
def run_ple_with_embeddings(m, hidden_states, embeddings, past_key_values=None, conv_mask=None):
    """Run the original HF PLE forward with precomputed N-gram embeddings."""
    if not isinstance(m.ple_embedding, _PrecomputedPLEEmbedding):
        raise TypeError("PLE reference must be initialized with lightweight=True")

    m.ple_embedding.embeddings = embeddings

    try:
        batch, seq_len = embeddings.shape[:2]
        dummy_ids = torch.zeros(
            (batch, seq_len),
            dtype=torch.long,
            device=embeddings.device,
        )
        return m(
            hidden_states,
            dummy_ids,
            past_key_values,
            conv_mask=conv_mask,
        )
    finally:
        m.ple_embedding.embeddings = None


# -------------------------------------------------------------------------------------------- n-gram
def ngram(cfg, seed=0, layer_idx=0):
    """Build the official HF Qwen3.8 Flash-Next n-gram embedding reference."""
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextNGramEmbedding(
        cfg,
        embedding_dim=cfg.ple_embed_dim,
        layer_idx=layer_idx,
    )
    return _bf16_weights(m)


# -------------------------------------------------------------------------------------- decoder layer
# The PLE n-gram table has ~16 x 20M rows at the real ngram_vocab_size_base (~200 GB in fp32): tests shrink it.
TEST_NGRAM_VOCAB_BASE = 1000


def decoder_layer(cfg, layer_idx, seed=0):
    """Qwen4ExpTextDecoderLayer layer_idx (GDN or gated attention by layer_types, PLE when in ple_layer_ids),
    with the same perturbations as the per-block references above."""
    torch.manual_seed(seed)
    m = hf.Qwen4ExpTextDecoderLayer(cfg, layer_idx)
    h, i = cfg.hidden_size, cfg.moe_intermediate_size
    with torch.no_grad():
        if m.layer_type == "linear_attention":
            m.linear_attn.dt_bias.uniform_(-1, 1)
            m.linear_attn.norm.weight.normal_(1.0, 0.1)
        else:
            m.self_attn.q_norm.weight.normal_(0, 0.1)
            m.self_attn.k_norm.weight.normal_(0, 0.1)
        m.mlp.gate.weight.normal_(0, 4 * h**-0.5)
        m.mlp.experts.gate_up_proj.normal_(0, h**-0.5)
        m.mlp.experts.down_proj.normal_(0, i**-0.5)
        # Zero-centred (1 + w) norms start at 0: perturb them.
        norms = [m.attn_hyper_connection.hc_norm, m.mlp_hyper_connection.hc_norm]
        if m.ple is not None:
            norms += [m.ple.norm_key, m.ple.norm_query, m.ple.norm_conv]
        for norm in norms:
            norm.weight.normal_(0, 0.1)
    return _bf16_weights(m)


@torch.no_grad()
def run_decoder_layer(m, cfg, h, ple_input_ids=None):
    """Causal pass of the layer over the residual h [B, T, 4H] at positions 0..T-1 (text-only M-RoPE), no cache;
    ple_input_ids [B, T] for the PLE layer -> new residual [B, T, 4H] (fp32)."""
    width = cfg.hc_count * cfg.hidden_size
    assert h.dim() == 3 and h.shape[-1] == width, f"residual {tuple(h.shape)}, expected [B, T, {width}]"
    B, T, _ = h.shape
    h = h.float()
    pos = torch.arange(T)[None, None].expand(3, B, T)
    cos, sin = rotary_embedding(cfg)(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None].expand(B, 1, T, T)
    out = m(h, (cos, sin), attention_mask=mask, ple_input_ids=ple_input_ids)
    assert tuple(out.shape) == (B, T, width), f"new residual {tuple(out.shape)}, expected {(B, T, width)}"
    return out


# ------------------------------------------------------------------------------------------- full model
def causal_lm(cfg, n_layers, seed=0):
    """Qwen4ExpForCausalLM cut to its first n_layers. Every decoder layer is built as decoder_layer() builds it
    (post_init would zero the PLE conv), the final mixer norm is perturbed like the layer norms."""
    cfg = copy.deepcopy(cfg)
    cfg.num_hidden_layers = n_layers
    cfg.layer_types = cfg.layer_types[:n_layers]
    torch.manual_seed(seed)
    m = hf.Qwen4ExpForCausalLM(cfg)
    m.model.rotary_emb = rotary_embedding(cfg)
    m.model.layers = torch.nn.ModuleList(decoder_layer(cfg, i, seed=seed + 1 + i) for i in range(n_layers))
    with torch.no_grad():
        m.model.hyper_connection_mixer.hc_norm.weight.normal_(0, 0.1)
    return _bf16_weights(m)


class _LazyNgramEmbedding(torch.nn.Module):
    """Stands in for the n-gram nn.Embedding (~100 GB bf16): rows read on demand from the memory-mapped checkpoint."""

    def __init__(self, table, dtype=torch.float32):
        super().__init__()
        self.table = table
        self.dtype = dtype
        self.weight = torch.empty(0, device="meta")  # the HF forward reads only weight.device

    def forward(self, ids):
        return self.table[ids].to(self.dtype)


def real_causal_lm(model_path, n_layers, repo_id=None):
    """Qwen4ExpForCausalLM cut to its first n_layers with the checkpoint's weights (fp32 holding bf16 values). The
    n-gram table is not allocated: its nn.Embedding is created on the meta device and replaced by a reader of the
    memory-mapped shards, so the model needs host memory only for the layer and global weights."""
    cfg = copy.deepcopy(text_config())
    cfg.num_hidden_layers = n_layers
    cfg.layer_types = cfg.layer_types[:n_layers]
    init = hf.Qwen4ExpTextNGramEmbedding.__init__

    def init_meta_table(self, *args, **kwargs):
        with mock.patch.object(torch.nn, "Embedding", functools.partial(torch.nn.Embedding, device="meta")):
            init(self, *args, **kwargs)

    with mock.patch.object(hf.Qwen4ExpTextNGramEmbedding, "__init__", init_meta_table):
        m = hf.Qwen4ExpForCausalLM(cfg)
    m.model.rotary_emb = rotary_embedding(cfg)
    names = {"tok_embeddings.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight"}
    sd = {names.get(k, f"model.{k}"): v for k, v in load_qwen4_exp_state_dict(model_path, n_layers, repo_id).items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    buffers = {name for name, _ in m.named_buffers()}
    missing = [k for k in missing if k not in buffers and not k.endswith("ngram_embedding.weight")]
    assert not missing and not unexpected, f"missing {missing}, unexpected {unexpected}"
    table = Qwen4ExpCheckpoint(model_path, repo_id=repo_id).ngram_table()
    for layer in m.model.layers:
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.ngram_embedding = _LazyNgramEmbedding(table)
    return m.eval()


def _hf_name(key):
    """Original checkpoint key -> Qwen4ExpForCausalLM parameter name (the text model sits under model.language_model
    in the checkpoint, under model here)."""
    prefix = "model.language_model."
    return "model." + key[len(prefix) :] if key.startswith(prefix) else key


def mapped_causal_lm(model_path, n_layers=None, repo_id=None):
    """Qwen4ExpForCausalLM (first n_layers, all when None) in bf16 whose weights are the checkpoint's tensors
    memory-mapped, not copied (Qwen4ExpCheckpoint.mapped): the whole 48-layer model (~335 GiB) runs on the CPU with
    the weights in the shared page cache, read as the tokens touch them (a decode step reads ~10 of 512 experts per
    layer). Built on the meta device, then every parameter is the mapped tensor itself (load_state_dict assign); the
    buffers stay as HF builds them; the n-gram table is read row-wise (as real_causal_lm). Same graph as
    real_causal_lm, but bf16 weights and activations, as HF runs the checkpoint with dtype=bfloat16."""
    from accelerate import init_empty_weights

    cfg = copy.deepcopy(text_config())
    if n_layers is not None:
        cfg.num_hidden_layers = n_layers
        cfg.layer_types = cfg.layer_types[:n_layers]
    with init_empty_weights(include_buffers=False):
        m = hf.Qwen4ExpForCausalLM(cfg)
    m.model.rotary_emb = rotary_embedding(cfg)
    ckpt = Qwen4ExpCheckpoint(model_path, repo_id=repo_id)
    sd = {_hf_name(k): ckpt.mapped(k) for k in ckpt.model_keys(cfg.num_hidden_layers)}
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    buffers = {name for name, _ in m.named_buffers()}
    missing = [k for k in missing if k not in buffers and not k.endswith("ngram_embedding.weight")]
    assert not missing and not unexpected, f"missing {missing}, unexpected {unexpected}"
    table = ckpt.ngram_table()
    for layer in m.model.layers:
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.ngram_embedding = _LazyNgramEmbedding(table, dtype=torch.bfloat16)
    on_meta = [n for n, t in [*m.named_parameters(), *m.named_buffers()] if t.is_meta and "ngram_embedding" not in n]
    assert not on_meta, f"left on the meta device: {on_meta}"
    return m.eval()


@torch.no_grad()
def run_causal_lm(m, input_ids):
    """Causal pass over input_ids [B, T] at positions 0..T-1, no cache -> logits [B, T, vocab] (fp32)."""
    return m(input_ids=input_ids, use_cache=False).logits.float()


# -------------------------------------------------------------------------------------------- lm_head
def lm_head(cfg, seed=0):
    """Build a deterministic, BF16-rounded LM-head reference."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        module = torch.nn.Linear(
            cfg.hidden_size,
            cfg.vocab_size,
            bias=False,
        )
        return _bf16_weights(module)


@torch.no_grad()
def run_lm_head(module, hidden_states):
    """Project [B, T, H] hidden states to [B, T, vocab_size] logits."""
    if hidden_states.ndim != 3:
        raise ValueError(f"Expected [B, T, H], got {tuple(hidden_states.shape)}")
    return module(hidden_states.float())


REFERENCE_RUNGS = (
    "gdn",
    "attention",
    "moe",
    "hyper_mix",
    "hyper_inject",
    "final_mixer",
    "lm_head",
    "ple_residual",
    "sparse_ngram_ple",
)


def reference_rungs():
    """Return the supported CPU reference stages."""
    return REFERENCE_RUNGS


def build_reference_rung(name, cfg, seed=0, layer_idx=None, **kwargs):
    """Construct one seeded, BF16-rounded reference module."""
    if name not in REFERENCE_RUNGS:
        raise ValueError(f"Unknown reference rung {name!r}; " f"expected one of {REFERENCE_RUNGS}")

    if name == "sparse_ngram_ple":
        token_ids = kwargs.get("token_ids")
        ngram_indices = kwargs.get("ngram_indices")

        if token_ids is None or ngram_indices is None:
            raise ValueError("sparse_ngram_ple requires token_ids and ngram_indices")

        return build_sparse_ngram_ple(
            cfg,
            token_ids,
            ngram_indices,
            seed=seed,
            layer_idx=layer_idx,
            row_ids=kwargs.get("row_ids"),
            row_values=kwargs.get("row_values"),
        )

    if name == "ple_residual":
        return ple_residual(cfg, seed=seed, layer_idx=layer_idx)

    if name == "gdn":
        return gdn(cfg, seed=seed, layer_idx=0 if layer_idx is None else layer_idx)

    if name == "attention":
        return attention(cfg, seed=seed, layer_idx=3 if layer_idx is None else layer_idx)

    if name == "moe":
        return moe(cfg, seed=seed)

    if name == "hyper_mix":
        return hyper_connection(cfg, seed=seed, combine=False)

    if name == "final_mixer":
        # Separate synthetic weights for the final mixing position.
        return hyper_connection(cfg, seed=seed + 10_000, combine=False)

    if name == "hyper_inject":
        return hyper_connection(cfg, seed=seed, combine=True)

    if name == "lm_head":
        return lm_head(cfg, seed=seed)

    raise AssertionError("Unreachable reference rung")


@torch.no_grad()
def run_reference_rung(name, module, cfg, hidden_states, **kwargs):
    """Execute a reference stage and return its output."""
    if name == "sparse_ngram_ple":
        indices = kwargs.get("ngram_indices")
        if indices is None:
            raise ValueError("sparse_ngram_ple requires ngram_indices")
        return run_sparse_ngram_ple(module, cfg, hidden_states, indices)

    if name == "ple_residual":
        if "ngram_embeddings" not in kwargs:
            raise ValueError("ple_residual requires ngram_embeddings")
        return run_ple_residual(module, cfg, hidden_states, kwargs["ngram_embeddings"])

    if name == "gdn":
        return run_gdn(module, hidden_states)

    if name == "attention":
        return run_attention(module, cfg, hidden_states)

    if name == "moe":
        return run_moe(module, hidden_states, indices=kwargs.get("indices"))

    if name in ("hyper_mix", "final_mixer"):
        return run_hyper_connection(module, hidden_states)[0]

    if name == "hyper_inject":
        if "layer_output" not in kwargs:
            raise ValueError("hyper_inject requires layer_output")
        return run_hyper_connection(module, hidden_states, kwargs["layer_output"])

    if name == "lm_head":
        return run_lm_head(module, hidden_states)

    raise ValueError(f"Unknown reference rung: {name}")


class SparseTokenEmbedding(torch.nn.Module):
    """Deterministic token embeddings for only the IDs used by a test.

    This is a lightweight synthetic reference, not a replacement for the
    pretrained model's embedding weights.
    """

    def __init__(self, token_ids, hidden_size, seed=0):
        super().__init__()

        unique_ids = torch.unique(token_ids.detach().cpu().long(), sorted=True)
        if unique_ids.numel() == 0:
            raise ValueError("token_ids must not be empty")

        generator = torch.Generator(device="cpu").manual_seed(seed)
        weights = torch.randn(
            unique_ids.numel(),
            hidden_size,
            generator=generator,
            dtype=torch.float32,
        ).to(torch.bfloat16)

        self.register_buffer("token_ids", unique_ids)
        self.register_buffer("weight", weights)

    def forward(self, input_ids):
        ids = input_ids.long()
        flat = ids.reshape(-1).cpu()

        positions = torch.searchsorted(self.token_ids, flat)
        valid = positions < self.token_ids.numel()

        safe_positions = positions.clamp(max=self.token_ids.numel() - 1)
        valid &= self.token_ids[safe_positions] == flat

        if not bool(valid.all()):
            raise ValueError("Input contains token IDs absent from sparse table")

        output = self.weight[safe_positions].reshape(*ids.shape, self.weight.shape[-1])
        return output.to(device=ids.device)


def ple_residual(cfg, seed=0, layer_idx=None):
    """Build the official HF PLE for an independently supplied decoder residual."""
    return ple(cfg, seed=seed, layer_idx=layer_idx, lightweight=True)


@torch.no_grad()
def run_ple_residual(module, cfg, residual, ngram_embeddings):
    """Run HF PLE on a decoder residual, not on token embeddings."""
    expected_width = cfg.hc_count * cfg.hidden_size
    if residual.ndim != 3 or residual.shape[-1] != expected_width:
        raise ValueError("Expected decoder residual [B, T, hc_count * hidden_size]")
    if ngram_embeddings.shape != (*residual.shape[:2], cfg.ple_embed_dim):
        raise ValueError("Incorrect N-gram embedding dimensions")
    return run_ple_with_embeddings(module, residual, ngram_embeddings.float())


@torch.no_grad()
def reference_decode_last(full_sequence_runner, *args, **kwargs):
    """Return the last-token output of a full causal reference pass.

    This is a decode-position reference, not an incremental-cache test.
    """
    output = full_sequence_runner(*args, **kwargs)

    if not isinstance(output, torch.Tensor):
        raise TypeError("Expected a tensor output from full_sequence_runner")

    if output.ndim != 3 or output.shape[1] < 1:
        raise ValueError("Expected nonempty [B, T, H] output")

    return output[:, -1:, :]


class SparseNGramEmbedding(torch.nn.Module):
    """Sparse lookup using explicit N-gram row IDs.

    indices: [B, T, K] global row IDs
    row_ids: [R] sorted or unsorted unique global row IDs
    row_values: [R, D] BF16-rounded embedding vectors

    Output: [B, T, K * D]

    Hash generation is deliberately external to this reference.
    """

    def __init__(self, row_ids, row_values):
        super().__init__()

        if row_ids.ndim != 1:
            raise ValueError("row_ids must have shape [R]")

        if row_values.ndim != 2:
            raise ValueError("row_values must have shape [R, D]")

        if row_ids.numel() != row_values.shape[0]:
            raise ValueError("row_ids and row_values size mismatch")

        if row_ids.numel() == 0:
            raise ValueError("Sparse N-gram table must not be empty")

        row_ids = row_ids.long()
        already_sorted = bool(torch.all(row_ids[1:] >= row_ids[:-1]))

        order = None if already_sorted else torch.argsort(row_ids)
        sorted_ids = row_ids if already_sorted else row_ids[order]

        if torch.unique(sorted_ids).numel() != sorted_ids.numel():
            raise ValueError("Duplicate N-gram row IDs")

        self.register_buffer("row_ids", sorted_ids)
        self.register_buffer(
            "row_values",
            (row_values if order is None else row_values[order]).to(torch.bfloat16),
        )

    def forward(self, indices):
        if indices.ndim != 3:
            raise ValueError("indices must have shape [B, T, K]")

        batch, seq_len, heads = indices.shape

        flat = indices.long().reshape(-1).to(self.row_ids.device)
        positions = torch.searchsorted(self.row_ids, flat)

        safe_positions = positions.clamp(max=self.row_ids.numel() - 1)

        valid = positions < self.row_ids.numel()
        valid &= self.row_ids[safe_positions] == flat

        if not bool(valid.all()):
            raise ValueError("N-gram index missing from sparse table")

        values = self.row_values[safe_positions]

        return values.reshape(
            batch,
            seq_len,
            heads * self.row_values.shape[-1],
        ).to(indices.device)


def seeded_sparse_ngram_rows(indices, row_width, seed=0):
    """Create deterministic BF16 rows only for touched N-gram IDs.

    These are synthetic reference weights, not pretrained weights.
    """
    if indices.ndim != 3:
        raise ValueError("indices must have shape [B, T, K]")

    if row_width <= 0:
        raise ValueError("row_width must be positive")

    row_ids = torch.unique(
        indices.detach().cpu().long(),
        sorted=True,
    )

    generator = torch.Generator(device="cpu").manual_seed(seed)

    row_values = torch.randn(
        row_ids.numel(),
        row_width,
        generator=generator,
        dtype=torch.float32,
    ).to(torch.bfloat16)

    return row_ids, row_values


def build_sparse_ngram_ple(
    cfg,
    token_ids,
    ngram_indices,
    seed=0,
    layer_idx=None,
    row_ids=None,
    row_values=None,
):
    """Build sparse N-gram lookup and official HF PLE."""
    if token_ids.ndim != 2 or ngram_indices.ndim != 3:
        raise ValueError("Incorrect token/N-gram dimensions")
    if tuple(token_ids.shape) != tuple(ngram_indices.shape[:2]):
        raise ValueError("Token and N-gram sequence shapes differ")

    heads = ngram_indices.shape[-1]
    if heads < 1 or cfg.ple_embed_dim % heads:
        raise ValueError("Invalid N-gram head count")
    row_width = cfg.ple_embed_dim // heads

    if (row_ids is None) != (row_values is None):
        raise ValueError("row_ids and row_values must be provided together")
    if row_ids is None:
        row_ids, row_values = seeded_sparse_ngram_rows(ngram_indices, row_width, seed=seed)
    if row_values.shape[-1] != row_width:
        raise ValueError("Incorrect N-gram row width")

    return torch.nn.ModuleDict(
        {
            "ple": ple_residual(cfg, seed=seed, layer_idx=layer_idx),
            "ngram_lookup": SparseNGramEmbedding(row_ids, row_values),
        }
    ).eval()


@torch.no_grad()
def run_sparse_ngram_ple(module, cfg, residual, ngram_indices):
    """Run sparse N-gram lookup and HF PLE on a decoder residual."""
    if tuple(residual.shape[:2]) != tuple(ngram_indices.shape[:2]):
        raise ValueError("Residual and N-gram sequence shapes differ")
    embeddings = module["ngram_lookup"](ngram_indices)
    ple_output = run_ple_residual(module["ple"], cfg, residual, embeddings)
    return embeddings, residual, ple_output


def causal_decode_slice(full_output, prefix_length=128):
    """Extract the next-token reference from a full causal pass.

    This does not execute or verify a stateful incremental cache.
    """
    if not isinstance(full_output, torch.Tensor):
        raise TypeError("Expected tensor output")

    if full_output.ndim != 3:
        raise ValueError("Expected [B, T, H] output")

    if full_output.shape[1] != prefix_length + 1:
        raise ValueError("Expected full prefill-plus-decode sequence")

    return full_output[:, prefix_length : prefix_length + 1, :]
