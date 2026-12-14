# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 chunked prefill, one layer: T tokens run as T/C chunks into persistent caches vs the whole-sequence m4ref.

Same checks and gates as test_m4_layer_vs_ref (PCC >= 0.99; MoE layer output gated against the bf4-quantized-expert
reference, bf16 reported), plus:
  * a second user's chunks (different data) are interleaved into the other cache slot: isolation;
  * after the last chunk, the slot's latent and pooled-key caches are read back through the prefix gather, reordered
    chip-major -> natural, and compared with the reference KV rows / index keys.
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
from models.demos.minimax_m4.tests.test_m4_layer_vs_ref import _selection_margins
from models.demos.minimax_m4.tt.chunked import M4ChunkedLayer, allocate_m4_caches
from models.demos.minimax_m4.tt.weights import index_perm, latent_perm

TOTAL, USERS = 8192, 2


def _pcc(name, ref, got, bar):
    ref, got = ref.float(), got.float()
    ok, pcc = comp_pcc(ref, got, bar)
    rel = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    logger.info(f"{name}: PCC {pcc:.6f} rel_L2 {rel:.5f} (bar PCC {bar})")
    return ok, pcc


def _natural(gathered: torch.Tensor, sp: int, cl: int) -> torch.Tensor:
    """Chip-major block-cyclic rows [sp*nslab*cl, W] -> natural order."""
    nslab = gathered.shape[0] // (sp * cl)
    return gathered.reshape(sp, nslab, cl, -1).permute(1, 0, 2, 3).reshape(sp * nslab * cl, -1)


def _host(t):
    if t.dtype == ttnn.fp8_e4m3:
        t = ttnn.typecast(t, ttnn.bfloat16)
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


@pytest.mark.parametrize("layer", [0, 4], ids=["dense_L0", "moe_L4"])
@pytest.mark.parametrize("chunk", [2048, 4096], ids=["C2048", "C4096"])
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
@pytest.mark.timeout(5400)
def test_m4_chunked_layer(mesh_device, device_params, layer, chunk, m4_cfg, m4_threshold, m4_golden):
    cfg = m4_cfg
    w = load_weights(cfg, layers=[layer])
    sp = mesh_device.shape[0]
    cl = chunk // sp
    g = torch.Generator().manual_seed(87)
    x = torch.randn(TOTAL, cfg.hidden, generator=g).bfloat16()
    look = torch.randn(TOTAL, cfg.hidden, generator=g).bfloat16() if layer >= 2 else None
    junk = torch.randn(TOTAL, cfg.hidden, generator=torch.Generator().manual_seed(3)).bfloat16()

    ref = golden.layer(cfg, w, layer, x, look)
    ref_quant = os.getenv("M4_REF_EXPERT_QUANT", "bf4") if cfg.is_moe(layer) else "none"
    ref_quant = None if ref_quant in ("", "none") else ref_quant
    gate_out = ref.out
    if ref_quant:
        gate_out = golden.ffn(cfg, load_weights(cfg, layers=[layer], expert_quant=ref_quant), layer, ref.pre_ffn)[0]
    logger.info(f"reference L{layer} T={TOTAL} done; layer-output gate reference experts: {ref_quant or 'bf16'}")

    dut = M4ChunkedLayer(
        mesh_device,
        cfg,
        w,
        layer,
        seq_len_per_chip=cl,
        num_links=int(os.getenv("M4_NUM_LINKS", "1")),
        cache_path=os.getenv("M4_WEIGHT_CACHE"),
    )
    caches = allocate_m4_caches(mesh_device, cfg, num_users=USERS, num_layers=1, max_seq_len=TOTAL)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    up = lambda a: ttnn.from_torch(
        a.reshape(sp, 1, cl, -1),
        device=mesh_device,
        dtype=ttnn.bfloat16,  # noqa: E731
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=mapper,
    )
    rows = lambda t: ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1))  # noqa: E731
    ).reshape(-1, t.shape[-1])

    pre, out, ids = [], [], []
    for k in range(TOTAL // chunk):
        s = slice(k * chunk, (k + 1) * chunk)
        for user, data in ((0, junk), (1, x)):  # interleave the junk user first: isolation
            src = look[s] if look is not None else data[s]
            if user == 0 and look is not None:
                src = junk[s]
            o = dut.forward_chunk(
                up(data[s]), up(src), caches, user=user, layer_slot=0, start=k * chunk, end=(k + 1) * chunk
            )
            if user == 1:
                pre.append(rows(o["pre_ffn"]))
                out.append(rows(o["out"]))
                ids.append(dut.attn.host_block_ids(o["block_ids"]))
        logger.info(f"chunk {k} [{k * chunk}, {(k + 1) * chunk}) done")
    ttnn.synchronize_device(mesh_device)
    pre, out, ids = torch.cat(pre), torch.cat(out), torch.cat(ids)

    results = {}
    # Caches read back through the same prefix gather the attention uses.
    lat = _natural(_host(dut.attn._slot_prefix(caches, "latent", 1, 0, TOTAL // sp)).reshape(-1, cfg.head_dim), sp, cl)
    inv = torch.argsort(latent_perm(cfg.head_dim, cfg.rotary_dim))
    results["latent"] = _pcc("latent cache (user 1)", ref.kv_rows, lat[:, inv], m4_threshold("layer.latent"))
    keys = _natural(
        _host(dut.attn._slot_prefix(caches, "keys", 1, 0, TOTAL // sp // cfg.pool_ratio)).reshape(-1, cfg.idx_dim),
        sp,
        cl // cfg.pool_ratio,
    )
    results["index_keys"] = _pcc(
        "key cache (user 1)",
        ref.index_keys[:, index_perm(cfg.idx_dim, cfg.idx_rotary_dim)],
        keys,
        m4_threshold("layer.index_keys"),
    )
    agree, overlap = 0, 0.0
    for p in range(TOTAL):
        a = set(i for i in ids[p].tolist() if i != 0xFFFFFFFF)
        b = set(i for i in ref.block_ids[p].tolist() if i >= 0)
        agree += a == b
        overlap += len(a & b) / max(len(b), 1)
    logger.info(f"block selection: exact-set tokens {agree / TOTAL:.4f}, mean overlap {overlap / TOTAL:.4f}")
    _selection_margins(cfg, w, layer, x, look, ref, ids, TOTAL)
    results["selection"] = (overlap / TOTAL > m4_threshold("layer.selection_overlap"), overlap / TOTAL)
    results["pre_ffn"] = _pcc("pre-FFN", ref.pre_ffn, pre, m4_threshold("layer.pre_ffn"))
    if ref_quant:
        _pcc("layer output vs bf16 ref (reported, not gated)", ref.out, out, 0.99)
    results["out"] = _pcc(
        f"layer output vs {ref_quant or 'bf16'} ref (gated)", gate_out, out, m4_threshold("layer.out")
    )
    bad = {k: v[1] for k, v in results.items() if not v[0]}
    assert not bad, f"chunked L{layer} C={chunk} failed: {bad}"
