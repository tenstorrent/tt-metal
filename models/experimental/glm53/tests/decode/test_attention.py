# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 MLA + DSA decode attention (``tt/decode/attention.py``) against HF ``GlmMoeDsaAttention``, real checkpoint
weights, one TP4 (1 x 4 row) or TP8 (8 x 1 column) stage.

A ``full`` layer (2) and the ``shared`` layer that reuses its selection (3). The caches hold the first T - 1 tokens
(filled on the host in the module's conventions: normalized latent + in-place RoPE, ``rope(LayerNorm(x @ wk))`` index
keys); one device step decodes token T - 1 and is compared with HF's prefill output for that token (the shared layer
gets the full layer's top-k via ``prev_topk_indices``). T = 200 attends every token; T = 2080 > index_topk = 2048
exercises the sparse selection.
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

from models.common.utility_functions import comp_pcc
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT, fill_attention_caches
from models.experimental.glm53.tt.common import TPContext, WeightLoader
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import GLM53MLADecode, DecodeStep

pytestmark = CHECKPOINT_SKIP

FULL_LAYER, SHARED_LAYER = 2, 3
MAX_SEQ = 4096


def _hf_attention(cfg_hf, layer_idx: int, src):
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaAttention

    attn = GlmMoeDsaAttention(cfg_hf, layer_idx).float().eval()
    state = {name: src[f"self_attn.{name}"].float() for name, _ in attn.named_parameters()}
    attn.load_state_dict(state)
    return attn


@pytest.mark.parametrize("seq_len", [200, 2080], ids=["dense", "sparse"])
def test_mla_decode_matches_hf(tp_stage, seq_len) -> None:
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding

    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    torch.manual_seed(0)
    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    cfg_hf = GlmMoeDsaConfig.from_pretrained(str(SNAPSHOT))
    cfg_hf._attn_implementation = "eager"
    assert cfg.indexer_types[FULL_LAYER] == "full" and cfg.indexer_source(SHARED_LAYER) == FULL_LAYER
    headers = shard_headers(SNAPSHOT)
    src = {layer: LayerSource(layer, SNAPSHOT, headers) for layer in (FULL_LAYER, SHARED_LAYER)}
    xs = {layer: torch.randn(seq_len, cfg.hidden_size).to(torch.bfloat16).float() for layer in src}

    # ---- HF: prefill of all T tokens; the reference is the last token's output ----
    rotary = GlmMoeDsaRotaryEmbedding(cfg_hf)
    pos_ids = torch.arange(seq_len)[None]
    cos, sin = rotary(xs[FULL_LAYER][None], pos_ids)
    mask = torch.full((seq_len, seq_len), torch.finfo(torch.float32).min).triu(1)[None, None]
    with torch.no_grad():
        hf_full = _hf_attention(cfg_hf, FULL_LAYER, src[FULL_LAYER])
        out_f, _, topk = hf_full(xs[FULL_LAYER][None], (cos, sin), mask, position_ids=pos_ids)
        hf_shared = _hf_attention(cfg_hf, SHARED_LAYER, src[SHARED_LAYER])
        out_s, _, _ = hf_shared(xs[SHARED_LAYER][None], (cos, sin), mask, position_ids=pos_ids, prev_topk_indices=topk)
    expected = {FULL_LAYER: out_f[0, -1], SHARED_LAYER: out_s[0, -1]}
    del hf_full, hf_shared

    # ---- device: caches for tokens 0 .. T - 2, then one decode step for token T - 1 ----
    full = GLM53MLADecode(ctx, cfg, src[FULL_LAYER], WeightLoader(ctx, PP_CACHE, f"L{FULL_LAYER}"), max_seq=MAX_SEQ)
    shared = GLM53MLADecode(
        ctx,
        cfg,
        src[SHARED_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{SHARED_LAYER}"),
        max_seq=MAX_SEQ,
        indexer_source=full,
    )
    for layer, module in ((FULL_LAYER, full), (SHARED_LAYER, shared)):
        fill_attention_caches(module, ctx, cfg, src[layer], xs[layer], seq_len - 1)
    step = DecodeStep.make(ctx, cfg, seq_len - 1)
    for layer, module in ((FULL_LAYER, full), (SHARED_LAYER, shared)):
        x = torch.zeros(1, 1, 32, cfg.hidden_size)
        x[0, 0, 0] = xs[layer][-1]
        out = module.forward(ctx.upload(x), step)
        got = ctx.download(out).float().reshape(-1)[: cfg.hidden_size]
        passing, msg = comp_pcc(expected[layer], got, pcc=0.99)
        rel = ((expected[layer] - got).norm() / expected[layer].norm()).item()
        logger.info(f"T={seq_len} layer {layer} ({cfg.indexer_types[layer]}): pcc {msg}, rel err {rel:.3e}")
        assert passing, f"layer {layer}: decode output diverges from HF: {msg}"
        assert rel < 0.1, f"layer {layer}: relative error {rel:.3e}"

        if seq_len > cfg.index_topk:
            # The selection itself: map each gathered row back to its token through the device's own cache and
            # compare with HF's top-k of the last token (the shared layer applies the full layer's selection).
            cache = ctx.download(module.kv_cache)[0, 0, :seq_len].to(torch.bfloat16)
            row_of = {bytes(r.view(torch.int16).numpy()): t for t, r in enumerate(cache)}
            sel = ctx.download(module.selected)[0, 0].to(torch.bfloat16)
            got_idx = {row_of.get(bytes(r.view(torch.int16).numpy()), -1) for r in sel}
            hf_idx = set(topk[0, -1].tolist())
            overlap = len(got_idx & hf_idx) / cfg.index_topk
            logger.info(f"T={seq_len} layer {layer}: {overlap:.2%} of the selected tokens are in HF's top-k")
            assert -1 not in got_idx, "a gathered row is not a cache row"
            assert overlap >= 0.98, f"layer {layer}: only {overlap:.2%} of the selection matches HF's"


@pytest.mark.parametrize("T", [2, 8], ids=["t2", "t8"])
@pytest.mark.parametrize("seq_len", [200, 2049, 2080], ids=["dense", "boundary", "sparse"])
def test_mla_verify_matches_hf(tp_stage, seq_len, T) -> None:
    """The speculative verify step (``forward_verify``: T tokens in one pass -- 2: the bonus token and the MTP draft;
    8: DFlash 2's bonus and 7 drafts -- [T, 32] tiles throughout, flash_mqa over T token rows) against HF's prefill
    outputs for the last T tokens. The caches hold tokens 0 .. S - T - 1; one verify step decodes the last T tokens,
    each over its own causal prefix (later rows see the earlier rows' latent rows and index keys, written by the same
    step). ``boundary`` (S = 2049): the rows cross from dense attention (<= 2048 keys) to selecting 2048 of 2049."""
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding

    import ttnn
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.decode.attention import VerifyStep, token_tile
    from models.experimental.glm53.tt.weights import LayerSource

    torch.manual_seed(0)
    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    if T * cfg.num_attention_heads // ctx.tp > 64:
        pytest.skip(f"{T} tokens x {cfg.num_attention_heads // ctx.tp} heads: the MQA query is at most two tile rows")
    cfg_hf = GlmMoeDsaConfig.from_pretrained(str(SNAPSHOT))
    cfg_hf._attn_implementation = "eager"
    headers = shard_headers(SNAPSHOT)
    src = {layer: LayerSource(layer, SNAPSHOT, headers) for layer in (FULL_LAYER, SHARED_LAYER)}
    # the same rows whatever seq_len (prefixes of one draw per layer): runs of different T share their inputs
    xs = {
        layer: torch.randn(4096, cfg.hidden_size, generator=torch.Generator().manual_seed(layer))[:seq_len]
        .to(torch.bfloat16)
        .float()
        for layer in src
    }

    rotary = GlmMoeDsaRotaryEmbedding(cfg_hf)
    pos_ids = torch.arange(seq_len)[None]
    cos, sin = rotary(xs[FULL_LAYER][None], pos_ids)
    mask = torch.full((seq_len, seq_len), torch.finfo(torch.float32).min).triu(1)[None, None]
    with torch.no_grad():
        hf_full = _hf_attention(cfg_hf, FULL_LAYER, src[FULL_LAYER])
        out_f, _, topk = hf_full(xs[FULL_LAYER][None], (cos, sin), mask, position_ids=pos_ids)
        hf_shared = _hf_attention(cfg_hf, SHARED_LAYER, src[SHARED_LAYER])
        out_s, _, _ = hf_shared(xs[SHARED_LAYER][None], (cos, sin), mask, position_ids=pos_ids, prev_topk_indices=topk)
    expected = {FULL_LAYER: out_f[0, -T:], SHARED_LAYER: out_s[0, -T:]}
    del hf_full, hf_shared

    full = GLM53MLADecode(
        ctx, cfg, src[FULL_LAYER], WeightLoader(ctx, PP_CACHE, f"L{FULL_LAYER}"), max_seq=MAX_SEQ, verify=T
    )
    shared = GLM53MLADecode(
        ctx,
        cfg,
        src[SHARED_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{SHARED_LAYER}"),
        max_seq=MAX_SEQ,
        indexer_source=full,
        verify=T,
    )
    for layer, module in ((FULL_LAYER, full), (SHARED_LAYER, shared)):
        fill_attention_caches(module, ctx, cfg, src[layer], xs[layer], seq_len - T)
    step = VerifyStep.make(ctx, cfg, seq_len - T, tokens=T)
    for layer, module in ((FULL_LAYER, full), (SHARED_LAYER, shared)):
        x = ttnn.from_torch(
            xs[layer][-T:].reshape(1, 1, T, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            tile=token_tile(T),
            device=ctx.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ctx.replicate(),
        )
        out = module.forward_verify(x, step)
        assert out.get_tile().tile_shape[0] == T
        got = ctx.download(out).float().reshape(T, -1)[:, : cfg.hidden_size]
        failures = []
        for t in range(T):
            want = expected[layer][t]
            passing, msg = comp_pcc(want, got[t], pcc=0.99)
            rel = ((want - got[t]).norm() / want.norm()).item()
            logger.info(
                f"verify S={seq_len} T={T} layer {layer} ({cfg.indexer_types[layer]}) token {seq_len - T + t}: pcc {msg}, "
                f"rel err {rel:.3e}"
            )
            # rel 0.12: the shared layer attends the device's own top-k, HF its; the ~1% of keys they differ in can
            # weigh (token 2072 of these inputs: 0.107, bit-identical at T = 2 and T = 8)
            if not passing or rel >= 0.12:
                failures.append(f"layer {layer} token {t}: pcc {msg}, relative error {rel:.3e}")
        assert not failures, "verify output diverges from HF: " + "; ".join(failures)

        if seq_len > cfg.index_topk:
            # each token's selection, mapped back through the device's cache, against HF's top-k of that token
            cache = ctx.download(module.kv_cache)[0, 0, :seq_len].to(torch.bfloat16)
            row_of = {bytes(r.view(torch.int16).numpy()): i for i, r in enumerate(cache)}
            sel = ctx.download(module.selected_v)[0, 0].to(torch.bfloat16)
            for t in range(T):
                n = min(seq_len - T + 1 + t, cfg.index_topk)  # token seq_len - T + t selects over seq_len - T + 1 + t
                rows = sel[t * cfg.index_topk : t * cfg.index_topk + n]
                got_idx = {row_of.get(bytes(r.view(torch.int16).numpy()), -1) for r in rows}
                # HF pads a row with fewer than index_topk keys with masked (later) positions: its causal keys only
                hf_idx = {i for i in topk[0, seq_len - T + t].tolist() if 0 <= i <= seq_len - T + t}
                overlap = len(got_idx & hf_idx) / len(hf_idx)
                logger.info(f"verify S={seq_len} T={T} layer {layer} token {t}: {overlap:.2%} of HF's top-k selected")
                assert -1 not in got_idx, "a gathered row is not a cache row"
                assert overlap >= 0.98, f"layer {layer} token {t}: only {overlap:.2%} of the selection matches HF's"
