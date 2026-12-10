# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full decoder-layer decode test: real GLM-5.3 layers, real checkpoint weights, a real prompt, one TP4 (1 x 4 row)
or TP8 (8 x 1 column) stage.

Nothing is scaled down. Each device layer is a :class:`~models.experimental.glm53.tt.decode.decoder_layer.GLM53DecoderLayer`
(input_layernorm -> MLA + DSA attention -> residual -> post_attention_layernorm -> MLP / MoE -> residual) built from the
checkpoint's fp8-dequantized weights: 64-head MLA (16 per chip), the indexer, the dense SwiGLU (I = 12288) or the MoE
(256 routed experts top-8 of I = 2048 as bfloat4_b through ``fused_experts``, plus the shared expert).

Inputs are the residual streams the layers see in the model: a chat prompt is embedded and run through HF layers 0 .. 3
on the host (fp32 on the checkpoint's values); layer L's device input is HF layer L - 1's output. The caches hold the
prompt's tokens up to the last DECODE_STEPS (filled on the host, as the device writes them), then the device decodes
those tokens one step at a time -- so the later steps read the cache rows and index keys the device itself wrote.

Layers: 2 (dense MLP, ``full`` indexer) and 3 (MoE, ``shared``: reuses layer 2's selection, so layer 2 runs first in
every step). The prompt is under index_topk tokens, so DSA keeps every token (the sparse selection is covered by
``test_attention.py``).

Graded on the layer's update ``out - x`` (the residual alone would dominate a PCC of ``out``), against:
* **exact** -- the HF layer;
* **implementation** (MoE layer) -- the HF layer with its routed experts rounded to their bfloat4_b values, what the
  device holds: isolates the device code from the 4-bit expert storage.
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.glm53.tests.helpers import (
    CHECKPOINT_SKIP,
    PP_CACHE,
    SNAPSHOT,
    fill_attention_caches,
    pcc,
)
from models.experimental.glm53.tt.common import TPContext, WeightLoader
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import FLASH_MQA, DecodeStep
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer

pytestmark = CHECKPOINT_SKIP

DENSE_LAYER, MOE_LAYER = 2, 3  # 2: dense MLP + its own indexer; 3: MoE + layer 2's selection
DECODE_STEPS = 4
MAX_SEQ = 2048  # >= index_topk: the selection buffer holds index_topk rows
PROMPT = (
    "You are helping a hardware team bring a large mixture-of-experts language model up on a new accelerator. "
    "Explain, step by step, how multi-head latent attention compresses the key-value cache, why a sparse indexer "
    "that keeps only the top two thousand tokens per query can preserve long-context quality, and what can go wrong "
    "numerically when the expert weights are stored with four-bit block-floating-point mantissas. Finish with three "
    "concrete tests you would write to catch a regression in the decode path."
)


def _bf4(t: torch.Tensor) -> torch.Tensor:
    """The values a bfloat4_b TILE tensor holds for ``t`` (16-wide shared exponents along the last dim)."""
    return ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()


def _hf_layer(cfg_hf, layer: int, src, round_experts: bool = False):
    """HF ``GlmMoeDsaDecoderLayer`` with the checkpoint's weights (fp32); ``round_experts``: the routed experts as the
    device stores them (bfloat4_b, rounded in the device's [E, D, 2I] / [E, I, D] layouts)."""
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaDecoderLayer

    hf = GlmMoeDsaDecoderLayer(cfg_hf, layer).float().eval()
    state = {}
    for name in hf.state_dict():
        if name.startswith("mlp.experts."):
            continue
        state[name] = src[name].float()
    if cfg_hf.mlp_layer_types[layer] == "sparse":
        ex = src.experts()  # gate_up [E, D, 2I] ([gate | up] columns), down [E, I, D]
        gate_up, down = ex["gate_up"], ex["down"]
        if round_experts:
            gate_up = torch.stack([_bf4(gate_up[e]) for e in range(gate_up.shape[0])])
            down = torch.stack([_bf4(down[e]) for e in range(down.shape[0])])
        state["mlp.experts.gate_up_proj"] = gate_up.float().transpose(1, 2)
        state["mlp.experts.down_proj"] = down.float().transpose(1, 2)
    hf.load_state_dict(state)
    return hf


@pytest.fixture(scope="module")
def host_streams():
    """The prompt's residual streams through HF layers 0 .. MOE_LAYER: {layer: its input [T, D]}, layer MOE_LAYER's
    exact and bf4-expert outputs, and the HF config."""
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding

    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.tokenizer_chat import load_tokenizer
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    cfg_hf = GlmMoeDsaConfig.from_pretrained(str(SNAPSHOT))
    cfg_hf._attn_implementation = "eager"
    ids = load_tokenizer(SNAPSHOT).encode_chat([{"role": "user", "content": PROMPT}])
    t = len(ids)
    headers = shard_headers(SNAPSHOT)
    model = ModelSource(SNAPSHOT)
    x = model.embedding()[torch.tensor(ids)].float()[None]  # [1, T, D]

    pos_ids = torch.arange(t)[None]
    pe = GlmMoeDsaRotaryEmbedding(cfg_hf)(x, pos_ids)
    mask = torch.full((t, t), torch.finfo(torch.float32).min).triu(1)[None, None]
    # As GlmMoeDsaModel does: every layer gets the previous layer's top-k (a full layer ignores it, a shared one uses it).
    inputs, topk_in, src = {}, {}, {}
    topk = None
    with torch.no_grad():
        for layer in range(MOE_LAYER + 1):
            src[layer] = LayerSource(layer, SNAPSHOT, headers)
            inputs[layer], topk_in[layer] = x[0].clone(), topk
            hf = _hf_layer(cfg_hf, layer, src[layer])
            x, topk = hf(x, mask, position_ids=pos_ids, position_embeddings=pe, prev_topk_indices=topk)
            del hf
        exact = x[0].clone()
        hf_impl = _hf_layer(cfg_hf, MOE_LAYER, src[MOE_LAYER], round_experts=True)
        impl, _ = hf_impl(
            inputs[MOE_LAYER][None],
            mask,
            position_ids=pos_ids,
            position_embeddings=pe,
            prev_topk_indices=topk_in[MOE_LAYER],
        )
        del hf_impl
    outputs = {DENSE_LAYER: inputs[MOE_LAYER], MOE_LAYER: exact}
    logger.info(f"prompt: {t} tokens; HF layers 0 .. {MOE_LAYER} done")
    return dict(cfg_hf=cfg_hf, t=t, inputs=inputs, outputs=outputs, impl=impl[0], src=src)


def _norm_rows(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def test_decoder_layers_decode_match_hf(tp_stage, host_streams) -> None:
    hs = host_streams
    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    t, inputs, outputs, src = hs["t"], hs["inputs"], hs["outputs"], hs["src"]
    first = t - DECODE_STEPS
    assert cfg.indexer_source(MOE_LAYER) == DENSE_LAYER and cfg.is_moe(MOE_LAYER) and not cfg.is_moe(DENSE_LAYER)

    dense = GLM53DecoderLayer(
        ctx, cfg, DENSE_LAYER, src[DENSE_LAYER], WeightLoader(ctx, PP_CACHE, f"L{DENSE_LAYER}"), max_seq=MAX_SEQ
    )
    moe = GLM53DecoderLayer(
        ctx,
        cfg,
        MOE_LAYER,
        src[MOE_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{MOE_LAYER}"),
        max_seq=MAX_SEQ,
        indexer_source=dense,
    )
    for layer, dev in ((DENSE_LAYER, dense), (MOE_LAYER, moe)):
        a = _norm_rows(inputs[layer], src[layer]["input_layernorm.weight"].float(), cfg.rms_norm_eps)
        fill_attention_caches(dev.attn, ctx, cfg, src[layer], a, first)

    results = {DENSE_LAYER: [], MOE_LAYER: []}
    for p in range(first, t):
        step = DecodeStep.make(ctx, cfg, p)
        for layer, dev in ((DENSE_LAYER, dense), (MOE_LAYER, moe)):
            x = torch.zeros(1, 1, 32, cfg.hidden_size)
            x[0, 0, 0] = inputs[layer][p]
            y = ctx.download(dev.forward(ctx.upload(x), step)).float()[0, 0, 0]
            x_p = inputs[layer][p]
            ref = hs["impl"][p] if layer == MOE_LAYER else outputs[layer][p]  # what the device should compute
            row = {
                "out": pcc(y, outputs[layer][p]),
                "delta": pcc(y - x_p, outputs[layer][p] - x_p),
                "delta_norm_ratio": ((y - x_p).norm() / (ref - x_p).norm()).item(),
            }
            if layer == MOE_LAYER:
                row["delta_impl"] = pcc(y - x_p, hs["impl"][p] - x_p)
            results[layer].append(row)
            logger.info(f"TP{ctx.tp} pos {p} layer {layer}: " + ", ".join(f"{k} {v:.5f}" for k, v in row.items()))

    worst = lambda layer, key: min(r[key] for r in results[layer])
    # Bounds sit just under the values a correct build measures (2026-12-01, WH, 4 steps of a 111-token prompt):
    # dense delta >= 0.9998, MoE delta >= 0.9992 (exact) / 0.9994 (bf4 experts), out >= 0.99994, |delta| ratio
    # 0.991 .. 1.003. Storage (bfloat8_b attention / MLP weights, bfloat4_b experts) is the only expected difference.
    # bfloat4_b attention weights (GLM_ATTN_WDT=bf4) take the dense delta to ~0.9988 and the MoE delta_impl to ~0.9977, hence 0.99.
    assert worst(DENSE_LAYER, "delta") > 0.99, results[DENSE_LAYER]
    assert worst(MOE_LAYER, "delta_impl") > 0.99, results[MOE_LAYER]  # the device code
    assert worst(MOE_LAYER, "delta") > 0.99, results[
        MOE_LAYER
    ]  # + the 4-bit expert storage (incl. the in-op bf4 shared expert: ~0.9945)
    for layer in results:
        assert worst(layer, "out") > 0.9995, results[layer]
        ratios = [r["delta_norm_ratio"] for r in results[layer]]
        # PCC is blind to scale (a 13% too large MLP still scored 0.995+): the update's size must match too.
        # flash_mqa_decode (GLM_FLASH_MQA, the default) runs its softmax and P.V in bf16 DEST and shrinks the attention
        # output by ~1-3% (measured 0.969 .. 0.988 on the MoE layer at TP8); the fp32-DEST attention holds 0.991 .. 1.003.
        lo = 0.95 if FLASH_MQA else 0.97
        assert all(lo < r < 1.03 for r in ratios), f"layer {layer}: |out - x| / |HF's| = {ratios}"


def test_decoder_layers_verify_match_hf(tp_stage, host_streams) -> None:
    """The MTP verify step through layers 2 (dense) and 3 (MoE): ``forward_verify`` on two token rows per step
    ([2, 32] tiles, the residual WIDTH_SHARDED in L1 throughout), DECODE_STEPS / 2 steps, against the same HF streams
    and bounds as the one-token decode test. Row 1 of each step attends over row 0's cache row and index key, written
    by the same step."""
    from models.experimental.glm53.tt.common import TL, verify_mem
    from models.experimental.glm53.tt.decode.attention import VerifyStep
    from models.experimental.glm53.tt.decode.decoder_layer import flush

    hs = host_streams
    ctx = TPContext(tp_stage)
    if ctx.tp < 8:
        # The verify o_proj's batched weight grid (n_blocks x batch) only fits the worker grid from TP8; a TP4 build
        # fails part way through and leaves the mesh unusable for the next test.
        pytest.skip("the verify step is TP8")
    cfg = Glm53Config.from_json(SNAPSHOT)
    t, inputs, outputs, src = hs["t"], hs["inputs"], hs["outputs"], hs["src"]
    first, d, n = t - DECODE_STEPS, cfg.hidden_size, 2
    dense = GLM53DecoderLayer(
        ctx,
        cfg,
        DENSE_LAYER,
        src[DENSE_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{DENSE_LAYER}"),
        max_seq=MAX_SEQ,
        verify=True,
    )
    moe = GLM53DecoderLayer(
        ctx,
        cfg,
        MOE_LAYER,
        src[MOE_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{MOE_LAYER}"),
        max_seq=MAX_SEQ,
        indexer_source=dense,
        verify=True,
    )
    for layer, dev in ((DENSE_LAYER, dense), (MOE_LAYER, moe)):
        a = _norm_rows(inputs[layer], src[layer]["input_layernorm.weight"].float(), cfg.rms_norm_eps)
        fill_attention_caches(dev.attn, ctx, cfg, src[layer], a, first)

    results = {DENSE_LAYER: [], MOE_LAYER: []}
    for p in range(first, t, n):
        step = VerifyStep.make(ctx, cfg, p)
        for layer, dev in ((DENSE_LAYER, dense), (MOE_LAYER, moe)):
            x = ttnn.from_torch(
                inputs[layer][p : p + n].reshape(1, 1, n, d),
                dtype=ttnn.bfloat16,
                layout=TL,
                tile=ttnn.Tile([n, 32]),
                device=ctx.device,
                memory_config=verify_mem(ctx, d, n),
                mesh_mapper=ctx.replicate(),
            )
            x, pending = dev.forward_verify(x, None, step)
            flush(x, pending, dev.input_norm, cfg.rms_norm_eps)
            y = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float().reshape(n, d)
            for r in range(n):
                q = p + r
                x_q = inputs[layer][q]
                ref = hs["impl"][q] if layer == MOE_LAYER else outputs[layer][q]
                row = {
                    "out": pcc(y[r], outputs[layer][q]),
                    "delta": pcc(y[r] - x_q, outputs[layer][q] - x_q),
                    "delta_norm_ratio": ((y[r] - x_q).norm() / (ref - x_q).norm()).item(),
                }
                if layer == MOE_LAYER:
                    row["delta_impl"] = pcc(y[r] - x_q, hs["impl"][q] - x_q)
                results[layer].append(row)
                logger.info(
                    f"TP{ctx.tp} verify pos {q} (row {r}) layer {layer}: "
                    + ", ".join(f"{k} {v:.5f}" for k, v in row.items())
                )

    worst = lambda layer, key: min(r[key] for r in results[layer])
    assert worst(DENSE_LAYER, "delta") > 0.99, results[DENSE_LAYER]
    assert worst(MOE_LAYER, "delta_impl") > 0.99, results[MOE_LAYER]
    assert worst(MOE_LAYER, "delta") > 0.99, results[MOE_LAYER]
    for layer in results:
        assert worst(layer, "out") > 0.9995, results[layer]
        ratios = [r["delta_norm_ratio"] for r in results[layer]]
        lo = 0.95 if FLASH_MQA else 0.97
        assert all(lo < r < 1.03 for r in ratios), f"layer {layer}: |out - x| / |HF's| = {ratios}"


PERF_POS = 4095  # sparse: the indexer scores 4096 keys, attention reads index_topk rows
PERF_MAX_SEQ = 8192


def test_decoder_layers_decode_time(tp_stage) -> None:
    """One traced decode step of the dense layer 2 and the MoE layer 3 at PERF_POS, as the stage runs them:
    ``forward_row`` on the residual row (the norms with their fused residual adds, attention, its all-reduce, the
    MLP / MoE and its all-reduce). The caches are empty: timing only."""
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
    from models.experimental.glm53.tt.common import row_mem
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    src = {layer: LayerSource(layer, SNAPSHOT, headers) for layer in (DENSE_LAYER, MOE_LAYER)}
    dense = GLM53DecoderLayer(
        ctx, cfg, DENSE_LAYER, src[DENSE_LAYER], WeightLoader(ctx, PP_CACHE, f"L{DENSE_LAYER}"), max_seq=PERF_MAX_SEQ
    )
    moe = GLM53DecoderLayer(
        ctx,
        cfg,
        MOE_LAYER,
        src[MOE_LAYER],
        WeightLoader(ctx, PP_CACHE, f"L{MOE_LAYER}"),
        max_seq=PERF_MAX_SEQ,
        indexer_source=dense,
    )
    step = DecodeStep.make(ctx, cfg, PERF_POS)
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(1, 1, 1, cfg.hidden_size) * 0.1,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=ctx.device,
        memory_config=row_mem(ctx, cfg.hidden_size),
        mesh_mapper=ctx.replicate(),
    )
    t = {
        "dense layer": traced_us(ctx.device, lambda: dense.forward_row(x, None, step)),
        "moe layer": traced_us(
            ctx.device,
            lambda: (
                dense.attn.forward(ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG), step, reduce=False),
                moe.forward_row(x, None, step),
            ),
        ),
    }
    # The MoE layer's step re-runs layer 2's attention first (its indexer feeds layer 3's selection); report it apart.
    t["layer 2 attention (indexer source)"] = traced_us(
        ctx.device, lambda: dense.attn.forward(ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG), step, reduce=False)
    )
    t["moe layer alone"] = t["moe layer"] - t["layer 2 attention (indexer source)"]
    logger.info(
        f"TP{ctx.tp} ({tuple(tp_stage.shape)}) pos {PERF_POS}: " + ", ".join(f"{k} {v:.1f} us" for k, v in t.items())
    )


def test_decoder_layers_verify_time(tp_stage) -> None:
    """The MTP verify step's per-layer cost against the one-token step: traced ``forward_verify`` (two token rows) and
    ``forward_row`` of the dense layer 2 and the MoE layer 3 at PERF_POS, as ``test_decoder_layers_decode_time``. The
    MoE's two rows route independently: random rows pick ~2x the experts of one, which the timing includes."""
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
    from models.experimental.glm53.tt.common import TL, row_mem, verify_mem
    from models.experimental.glm53.tt.decode.attention import VerifyStep
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(tp_stage)
    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    src = {layer: LayerSource(layer, SNAPSHOT, headers) for layer in (DENSE_LAYER, MOE_LAYER)}
    build = lambda layer, **kw: GLM53DecoderLayer(
        ctx, cfg, layer, src[layer], WeightLoader(ctx, PP_CACHE, f"L{layer}"), max_seq=PERF_MAX_SEQ, verify=True, **kw
    )
    dense = build(DENSE_LAYER)
    moe = build(MOE_LAYER, indexer_source=dense)
    d = cfg.hidden_size
    torch.manual_seed(0)
    row = ttnn.from_torch(
        torch.randn(1, 1, 1, d) * 0.1,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=ctx.device,
        memory_config=row_mem(ctx, d),
        mesh_mapper=ctx.replicate(),
    )
    rows = ttnn.from_torch(
        torch.randn(1, 1, 2, d) * 0.1,
        dtype=ttnn.bfloat16,
        layout=TL,
        tile=ttnn.Tile([2, 32]),
        device=ctx.device,
        memory_config=verify_mem(ctx, d, 2),
        mesh_mapper=ctx.replicate(),
    )
    step = DecodeStep.make(ctx, cfg, PERF_POS)
    vstep = VerifyStep.make(ctx, cfg, PERF_POS - 1)
    t = {
        "dense 1-token": traced_us(ctx.device, lambda: dense.forward_row(row, None, step)),
        "dense verify": traced_us(ctx.device, lambda: dense.forward_verify(rows, None, vstep)),
        "moe 1-token (+ layer 2 attn)": traced_us(
            ctx.device, lambda: (dense.forward_row(row, None, step), moe.forward_row(row, None, step))
        ),
        "moe verify (+ layer 2)": traced_us(
            ctx.device, lambda: (dense.forward_verify(rows, None, vstep), moe.forward_verify(rows, None, vstep))
        ),
    }
    t["moe 1-token alone"] = t["moe 1-token (+ layer 2 attn)"] - t["dense 1-token"]
    t["moe verify alone"] = t["moe verify (+ layer 2)"] - t["dense verify"]
    logger.info(f"TP{ctx.tp} pos {PERF_POS}: " + ", ".join(f"{k} {v:.1f} us" for k, v in t.items()))
