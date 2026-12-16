# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""PROBE (t4-approved 2026-12-16): does the prefix bucket change the top-k block selection only through ties?

One L0 stage, C 5120, an 8-slab slot. Prefill [0, 15360) chunk-aligned, then run the same chunk [15360, 20480)
twice on identical caches: with pow2 buckets (populated 4 slabs -> bucket 4, nb 1280) and with full (bucket 8,
nb 2560). Tapped per run: the masked block scores fed to topk_large_indices and its block ids.
Reports: scores identical on the common columns (the padding is -inf); rows whose selected block SETS differ; and
for those, whether every swapped block scores exactly the row's k-th value (a tie) or not. Asserts the scores agree;
the tie verdict is the probe's output (logged as TIE_VERDICT).
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tests.m4_device_params import RING_8X1
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches

C, MAX_SEQ, LO, HI = 5120, 40960, 15360, 20480


@pytest.mark.m4_probe
@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_m4_bucket_topk_probe(mesh_device, device_params, m4_cfg, monkeypatch):
    cfg = m4_cfg
    w = load_weights(cfg, layers=[0])
    tokens = torch.randint(0, cfg.vocab, (HI,), generator=torch.Generator().manual_seed(88))  # the gate-2 prompt
    rc = M4RuntimeConfig(num_layers=1, first_layer_idx=0, is_first_rank=True, is_last_rank=True, chunk_size=C,
                         max_seq_len=MAX_SEQ, num_users=1, mesh_shape=tuple(mesh_device.shape),
                         num_links=int(os.getenv("M4_NUM_LINKS", "1")))
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    kv = allocate_runtime_caches(mesh_device, cfg, rc)
    rt.compile(kv)
    attn = rt.layers[0].attn
    comp = lambda t: ttnn.to_torch(  # noqa: E731
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1)))

    def chunk(s):
        rt.taps = None
        rt.prefill_chunk(rt.make_chunk_input(tokens[s:s + C].tolist(), s), kv, slot_id=0, actual_start=s,
                         actual_end=s + C)

    monkeypatch.setenv("M4_PREFIX_BUCKETS", "pow2")
    for s in range(0, LO, C):
        chunk(s)
    runs = {}
    for mode in ("pow2", "full"):
        monkeypatch.setenv("M4_PREFIX_BUCKETS", mode)
        attn.topk_tap = []
        chunk(LO)
        ttnn.synchronize_device(mesh_device)
        blocks, ids = attn.topk_tap[0]
        attn.topk_tap = None
        sc = comp(blocks).float().reshape(-1, blocks.shape[-1])
        bi = comp(ids).to(torch.int64).reshape(-1, ids.shape[-1]) & 0xFFFFFFFF
        runs[mode] = (sc, bi)
        logger.info(f"{mode}: scores {tuple(sc.shape)} ids {tuple(bi.shape)}")
    (s4, i4), (s8, i8) = runs["pow2"], runs["full"]
    nb4 = s4.shape[1]
    same_scores = torch.equal(s4, s8[:, :nb4])
    pad_max = s8[:, nb4:].max().item() if s8.shape[1] > nb4 else float("-inf")
    logger.info(f"scores equal on the common {nb4} columns: {same_scores}; padding max {pad_max}")
    d = (s4 - s8[:, :nb4]).abs()
    fin = torch.isfinite(s4) & torch.isfinite(s8[:, :nb4])
    inf_mismatch = (torch.isfinite(s4) != torch.isfinite(s8[:, :nb4])).sum().item()
    df = d[fin]
    rel = (df / s4[fin].abs().clamp_min(1e-6))
    logger.info(f"SCORE_DIFF finite {fin.sum().item()} differ {(df > 0).sum().item()} max|d| {df.max().item():.4g} "
                f"mean|d| {df.mean().item():.4g} max rel {rel.max().item():.4g} p99 rel {rel.quantile(0.99).item():.4g}; "
                f"finite/-inf pattern mismatches {inf_mismatch}")
    bpc = nb4 // (4 * 8)  # blocks per chip per slab at bucket 4 (natural order: slab-major, then chip, then block)
    for slab in range(4):
        cols = slice(slab * 8 * bpc, (slab + 1) * 8 * bpc)
        ds, fs = d[:, cols], fin[:, cols]
        logger.info(f"SCORE_DIFF slab {slab}: differ {(ds[fs] > 0).float().mean().item():.4f} max|d| "
                    f"{ds[fs].max().item() if fs.any() else 0:.4g}")
    out = os.getenv("M4_PROBE_DUMP")
    if out:
        torch.save({"s4": s4, "s8": s8, "i4": i4, "i8": i8}, out)
        logger.info(f"dumped to {out}")
    k = i4.shape[1]
    rows, tie_rows, nontie_rows, examples = 0, 0, 0, []
    for r in range(s4.shape[0]):
        a, b = set(i4[r].tolist()), set(i8[r].tolist())
        if a == b:
            continue
        rows += 1
        kth = s4[r].topk(k).values[-1]
        swapped = sorted((a ^ b) - {0xFFFFFFFF})
        vals = s8[r, swapped] if swapped else torch.tensor([])
        if len(vals) and bool((vals == kth).all()):
            tie_rows += 1
        else:
            nontie_rows += 1
            if len(examples) < 5:
                examples.append((r, kth.item(), list(zip(swapped[:8], vals[:8].tolist()))))
    logger.info(f"TIE_VERDICT rows {s4.shape[0]}: selection differs in {rows}; all-swaps-at-kth-tie {tie_rows}; "
                f"non-tie {nontie_rows}; examples {examples}")
    assert same_scores, "block scores differ between buckets on identical inputs: not a topk-only effect"
