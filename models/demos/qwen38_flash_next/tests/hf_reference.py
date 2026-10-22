# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Official HF qwen4_exp sub-layers (transformers main) as references for the device tests.

Modules are built from the real Qwen/Qwen3.8-Flash-Next text config with seeded random weights, rounded
to bf16 so the reference and the device use identical weights. Decode references are the causal outputs
at the new positions of one full-sequence pass (equal to incremental decode for causal layers).
"""

import copy
import functools
import os
from unittest import mock

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from models.demos.qwen38_flash_next.tt.weight_mapping import Qwen4ExpCheckpoint, load_qwen4_exp_state_dict


def text_config(**overrides):
    """Flash-Next text config (config files only, no weights), eager attention, optional field overrides."""
    path = os.environ.get("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    if not os.path.isfile(os.path.join(path, "config.json")):
        offline = os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("CI") == "true"
        path = snapshot_download(path, allow_patterns=["*.json"], local_files_only=offline)
    cfg = copy.deepcopy(AutoConfig.from_pretrained(path).get_text_config())
    cfg._attn_implementation = "eager"
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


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
def run_attention(m, cfg, x):
    """Causal gated attention over x [B, T, H] at positions 0..T-1 (text-only M-RoPE) -> [B, T, H]."""
    B, T, _ = x.shape
    x = x.float()
    pos = torch.arange(T)[None, None].expand(3, B, T)
    cos, sin = hf.Qwen4ExpTextRotaryEmbedding(cfg)(x, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None].expand(B, 1, T, T)
    out, _ = m(x, (cos, sin), mask)
    return out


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
    cos, sin = hf.Qwen4ExpTextRotaryEmbedding(cfg)(h, pos)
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
    m.model.layers = torch.nn.ModuleList(decoder_layer(cfg, i, seed=seed + 1 + i) for i in range(n_layers))
    with torch.no_grad():
        m.model.hyper_connection_mixer.hc_norm.weight.normal_(0, 0.1)
    return _bf16_weights(m)


class _LazyNgramEmbedding(torch.nn.Module):
    """Stands in for the n-gram nn.Embedding (~100 GB bf16): rows read on demand from the memory-mapped checkpoint."""

    def __init__(self, table):
        super().__init__()
        self.table = table
        self.weight = torch.empty(0, device="meta")  # the HF forward reads only weight.device

    def forward(self, ids):
        return self.table[ids].float()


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


@torch.no_grad()
def run_causal_lm(m, input_ids):
    """Causal pass over input_ids [B, T] at positions 0..T-1, no cache -> logits [B, T, vocab] (fp32)."""
    return m(input_ids=input_ids, use_cache=False).logits.float()
