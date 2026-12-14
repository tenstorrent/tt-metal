# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill milestone 2: one dense (L0) and one MoE (L4) layer on an SP8xTP1 ring vs m4ref.

Goldens: reference/golden.py (reference seam). Weights: reference/weights_source.py (weights seam; synthetic seed 51,
bit-exact to decode's generator, or HF_MODEL). Gates: reference/thresholds.py. T > 2048 exercises sparse block selection (128 blocks x 16 tokens).
Checks: indexer keys, block selection (set agreement per token), latent rows, pre-FFN residual, layer output.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tt.layer import M4PrefillLayer
from models.demos.minimax_m4.tt.weights import index_perm, latent_perm


def _rows(mesh, t, sp):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh.shape, dims=(0, 1))).reshape(
        -1, t.shape[-1]
    )


def _pcc(name, ref, got, bar):
    ref, got = ref.float(), got.float()
    ok, pcc = comp_pcc(ref, got, bar)
    rel_l2 = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    logger.info(f"{name}: PCC {pcc:.6f} rel_L2 {rel_l2:.5f} (bar PCC {bar})")
    return ok, pcc


def _selection_margins(cfg, w, layer, x, look, ref, ids, total_tokens):
    """Diagnostic (logged, not gated): are selection mismatches ties at the top-k boundary?

    For each block the device ranked but the reference did not (forced blocks 0 / current excluded), the gap is the
    reference's own cutoff (its lowest ranked fp32 score for that token) minus that block's fp32 score, relative to
    |cutoff|. Gaps around bf16 resolution (~2^-8) are near-ties that a bf16 scoring path cannot order; large gaps
    would mean a scoring or masking error.
    """
    src = x if cfg.query_source(layer) == layer else look
    keys = golden.index_keys(cfg, w, layer, x.bfloat16())[0]
    sc = golden.block_scores(cfg, golden.index_queries(cfg, w, layer, src.bfloat16()), keys).float()  # [T, nb]
    gaps, n_tok = [], 0
    for p in range(total_tokens):
        cur = p // cfg.block
        ref_set = set(i for i in ref.block_ids[p].tolist() if i >= 0) - {0, cur}
        dut_set = set(i for i in ids[p].tolist() if i != 0xFFFFFFFF) - {0, cur}
        extra = dut_set - ref_set
        if not extra or not ref_set:
            continue
        n_tok += 1
        cutoff = min(sc[p, i].item() for i in ref_set)
        gaps += [(cutoff - sc[p, i].item()) / max(abs(cutoff), 1e-6) for i in extra]
    if not gaps:
        logger.info("selection margins: no ranked mismatches")
        return
    g = torch.tensor(gaps)
    logger.info(
        f"selection margins: {n_tok} tokens / {len(gaps)} swapped blocks; relative gap below the reference cutoff "
        f"median {g.median():.2e} p99 {g.quantile(0.99):.2e} max {g.max():.2e}; "
        f"> 2^-8: {(g > 2**-8).float().mean():.3f}, > 2^-6: {(g > 2**-6).float().mean():.3f}"
    )


@pytest.mark.parametrize("layer", [0, 4], ids=["dense_L0", "moe_L4"])
@pytest.mark.parametrize("total_tokens", [2048, 4096, 8192], ids=["T2048", "T4096", "T8192"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_m4_layer_vs_ref(mesh_device, device_params, layer, total_tokens, m4_cfg, m4_threshold, m4_golden):
    cfg = m4_cfg
    # Synthetic: routed experts from the node-local bank (bit-identical to SyntheticM4Weights; see expert_bank.py).
    w = load_weights(cfg, layers=[layer])
    sp = mesh_device.shape[0]
    t = total_tokens // sp
    g = torch.Generator().manual_seed(87)
    x = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16()
    look = torch.randn(total_tokens, cfg.hidden, generator=g).bfloat16() if layer >= 2 else None

    ref = golden.layer(cfg, w, layer, x, look)
    # MoE gate (t4, 2026-12-10): the layer output is gated against a reference whose routed experts carry the
    # device's weight quantization (host block-float round trip; M4 ships FP4 experts, so that is the honest target),
    # and the bf16-reference PCC / rel-L2 is always reported alongside. M4_REF_EXPERT_QUANT=bf4 (default) | bf8 |
    # none (gate against bf16). Attention outputs do not depend on the experts and use the bf16 reference.
    ref_quant = os.getenv("M4_REF_EXPERT_QUANT", "bf4") if cfg.is_moe(layer) else "none"
    ref_quant = None if ref_quant in ("", "none") else ref_quant
    gate_out = ref.out
    if ref_quant:
        wq = load_weights(cfg, layers=[layer], expert_quant=ref_quant)
        gate_out = golden.ffn(cfg, wq, layer, ref.pre_ffn)[0]
    logger.info(f"layer-output gate reference: experts {ref_quant or 'bf16 (unquantized)'}")
    logger.info(f"reference L{layer} T={total_tokens} done")

    dut = M4PrefillLayer(
        mesh_device,
        cfg,
        w,
        layer,
        seq_len_per_chip=t,
        num_links=int(os.getenv("M4_NUM_LINKS", "1")),
        cache_path=os.getenv("M4_WEIGHT_CACHE"),
    )
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    up = lambda a: ttnn.from_torch(
        a.reshape(sp, 1, t, -1),
        device=mesh_device,
        dtype=ttnn.bfloat16,  # noqa: E731
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=mapper,
    )
    tx = up(x)
    out = dut(tx, up(look) if look is not None else tx, total_tokens)
    ttnn.synchronize_device(mesh_device)

    results = {}
    # Indexer keys (gathered: every chip holds all T/4).
    keys = ttnn.to_torch(ttnn.get_device_tensors(out["keys"])[0]).reshape(-1, cfg.idx_dim)
    results["index_keys"] = _pcc(
        "index keys",
        ref.index_keys[:, index_perm(cfg.idx_dim, cfg.idx_rotary_dim)],
        keys,
        m4_threshold("layer.index_keys"),
    )
    # Latent rows: device [V|rope] -> logical [rope|V].
    lat = ttnn.to_torch(ttnn.get_device_tensors(out["latent"])[0]).reshape(-1, cfg.head_dim)
    inv = torch.argsort(latent_perm(cfg.head_dim, cfg.rotary_dim))
    results["latent"] = _pcc("latent rows", ref.kv_rows, lat[:, inv], m4_threshold("layer.latent"))
    # Block selection: per-token set agreement.
    ids = out["block_ids"]
    agree, overlap = 0, 0.0
    for p in range(total_tokens):
        a = set(i for i in ids[p].tolist() if i != 0xFFFFFFFF)
        b = set(i for i in ref.block_ids[p].tolist() if i >= 0)
        agree += a == b
        overlap += len(a & b) / max(len(b), 1)
    frac, ov = agree / total_tokens, overlap / total_tokens
    logger.info(f"block selection: exact-set tokens {frac:.4f}, mean overlap {ov:.4f}")
    _selection_margins(cfg, w, layer, x, look, ref, ids, total_tokens)
    results["selection"] = (ov > m4_threshold("layer.selection_overlap"), ov)
    results["pre_ffn"] = _pcc(
        "pre-FFN", ref.pre_ffn, _rows(mesh_device, out["pre_ffn"], sp), m4_threshold("layer.pre_ffn")
    )
    got_out = _rows(mesh_device, out["out"], sp)
    if ref_quant:
        _pcc("layer output vs bf16 ref (reported, not gated)", ref.out, got_out, 0.99)
    results["out"] = _pcc(
        f"layer output vs {ref_quant or 'bf16'} ref (gated)", gate_out, got_out, m4_threshold("layer.out")
    )
    bad = {k: v[1] for k, v in results.items() if not v[0]}
    assert not bad, f"L{layer} T={total_tokens} failed: {bad}"
