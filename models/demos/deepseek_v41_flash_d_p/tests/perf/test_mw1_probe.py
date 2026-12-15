# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MW.1 probe (F340, op level, one load, the held model's plain TtIndexer: its dtypes, grid, ring and compute settings;
no layer runs; BATCH_LAYERS executed): main's indexer_score block_max_output with the batched maxima writer (MW.1:
entry-major slice slots, one write a run a slice core) vs the committed PB.FBM path, both in one process through the
call-time INDEXER_BLOCK_TOPK snapshot (fbm = block_max_compute + block_max_bf16 + the chain; chain = main's maxima +
the same chain; MW1_MODES adds two_level), at DeepSeek-V4.1's shapes (forms: ring, single 8192, 4x2k; cand / reidx =
the candidate source's and the re-index layers' epilogue calls, unchanged code, timed for reference), positions
MW1_POS (default 131072,1024000).

Per form and position, random seeded q / keys / gates in the model's formats:
1. bytes: main's maxima [Sq, kv / 32] == fbm's (block_max_bf16's [Sq, NB]) per chip, byte for byte (DS41-389 exact
   under qk_transposed); the scores with either epilogue == the plain call's; the block top-k ids (sha) of chain ==
   fbm's; the block top-k vs the plain top-k beyond ties (K-42) == 0;
2. time: MW1_N rounds, sync before and after each call, median ms a call: the score with each side's maxima
   (score_bsel), the block top-k (topk_block; fbm includes block_max_bf16), their sum (total_block).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "MW1_OUT=<json> <the walls env> \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_mw1_probe.py"
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("MW1_POS", "MW1_N", "MW1_OUT", "MW1_FORMS", "MW1_MODES")
RANGE_STRIDE = 41  # ring_indexer_score lane_ranges: words a device
TOPK = 512


def _words(R: int, n: int, segs: list, qc: int) -> list:
    """lane_ranges words (tt/packed_glued._ranges: one buffer, keys gathered): ``segs`` = [(chips, start, kv)] in
    chip order, each chip [0, R) of its segment at start + (chip - first) R."""
    out, q0 = [], 0
    for chips, start, kv in segs:
        for c in range(chips):
            flat = [1, 0, R, 0, start + c * R, kv]
            out += flat + [0] * (RANGE_STRIDE - len(flat))
        q0 += chips
    assert q0 == n, (q0, n)
    return out


@mesh_parametrize(timeout_s=3600)
def test_mw1_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtIndexer, score_config, topk_large_indices

    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    ix = next(
        (b.indexer for i in model.layers if type(getattr(b := model.blocks[i], "indexer", None)) is TtIndexer), None
    )
    assert ix is not None, "no plain indexer layer held"
    R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
    assert R * n == model.chunk, (R, n, model.chunk)
    stripe = model.chunk // ratio
    T = -(-(1044480 // ratio) // stripe) * stripe
    if T not in ix._kbuf:
        ix._kbuf[T] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, hd]), ix.k_dtype, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
    q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16
    poss = [int(x) for x in os.environ.get("MW1_POS", "131072,1024000").split(",") if x.strip()]
    nrounds = int(os.environ.get("MW1_N", "7"))
    forms = [f for f in os.environ.get("MW1_FORMS", "ring,single,4x2k,cand,reidx").split(",") if f]
    qc = 128
    cfg_g = score_config(ix.score_cfg_for(qc), gathered=True)

    def up(t, dtype, dims, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=dims),
        )

    def rep(t, dtype, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def chips(t):
        return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]

    def sha(parts):
        h = hashlib.sha256()
        for p in parts:
            h.update(p.contiguous().numpy().tobytes())
        return h.hexdigest()

    def timed(fn):
        ttnn.deallocate(fn())
        ts = []
        for _ in range(nrounds):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            out = fn()
            ttnn.synchronize_device(mesh)
            ts.append((time.perf_counter() - t0) * 1e3)
            ttnn.deallocate(out)
        return round(statistics.median(ts), 4)

    torch.manual_seed(20261215)
    k32 = torch.randn(T, hd)
    kg = rep(k32.reshape(1, 1, T, hd), ix.k_dtype)  # the gathered keys (keys_gathered forms)
    # the ring form's local shards (random: the fused all-gather lays them out in the cache's block-cyclic order)
    kl = up(torch.randn(sp, 1, T // sp, hd), ix.k_dtype, (0, None))
    res, fails = [], []
    for pos in poss:
        start = min(pos, T * ratio - model.chunk) // 32 * 32
        kv = min(T, -(-((start + model.chunk) // ratio) // 32) * 32)
        q32 = torch.randn(sp, tp * nh, R, hd)
        w16 = (torch.randn(sp, tp, R, nh) / 64).bfloat16().float()
        qd = up(q32, q_dtype, (0, 1))
        wd = up(w16, ttnn.bfloat16, (0, 1))
        vl_keys = rep(torch.tensor([kv], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        vl_blocks = rep(torch.tensor([kv // 32], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        nb8 = -(-(T // 8) // 128) * 128
        bm8 = rep(torch.zeros(1, 1, R, nb8), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        bias = rep(torch.where(torch.rand(1, 1, R, nb8) < 0.5, float("-inf"), 0.0).reshape(1, 1, R, nb8), ttnn.bfloat16)
        for form in forms:
            base = dict(
                cluster_axis=SP_AXIS,
                topology=ix.topology,
                num_links=ix.num_links,
                key_compression_ratio=ratio,
                compute_kernel_config=ix.score_ckc,
                **ix.score_qk,
                kv_len=kv,
                seq_subshard_axis=TP_AXIS if tp > 1 else None,
                block_cyclic_sp_axis=SP_AXIS,
                block_cyclic_chunk_local=ix.key_rows,
                natural_query_blocks=True,
                natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
            )
            if form == "ring":
                kbuf, kloc = ix._kbuf[T], kl
                call_kw = dict(chunk_start_idx=start, program_config=score_config(ix.score_cfg))
            else:
                segs = [(n, start, kv)] if form != "4x2k" else [(n // 4, start, kv)] * 4
                kbuf, kloc = kg, kl
                call_kw = dict(
                    chunk_start_idx=0,
                    program_config=cfg_g,
                    k_extra=[],
                    k_local_extra=[],
                    keys_gathered=True,
                    lane_ranges=_words(R, n, segs, qc),
                )
            ep_extra = {}
            if form == "cand":
                ep_extra = dict(block_keys=8, block_max_out=bm8, block_max_pin=True)
            elif form == "reidx":
                ep_extra = dict(block_keys=8, block_bias=bias)

            def score(ep):
                return ttnn.bringup.ds41.ring_indexer_score(
                    qd,
                    kbuf,
                    wd,
                    kloc,
                    ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                    **base,
                    **call_kw,
                    **ep,
                )

            row = {"form": form, "pos": pos, "kv": kv}
            logits = score(ep_extra)
            sc = [c.reshape(R, -1)[:, :kv].contiguous().view(torch.int16) for c in chips(logits)]
            parts = list(sc)
            if form == "cand":
                parts += [c.view(torch.int32) for c in chips(bm8)]
            row["sha_scores"] = sha(parts)
            plain = topk_large_indices(logits, k=TOPK, valid_length=kv)
            pids = [c.reshape(R, TOPK).long().sort(-1).values for c in chips(plain)]
            row["sha_topk_plain"] = sha(pids)
            ttnn.deallocate(plain)
            ttnn.deallocate(logits)
            row["score_ms"] = timed(lambda: score(ep_extra))
            if form in ("cand", "reidx"):
                print(f"MW1 {row}", flush=True)
                res.append(row)
                continue
            from models.demos.deepseek_v41_flash_d_p.tt.settings import settings as _st

            # INDEXER_BLOCK_TOPK (IX.4) every value in this load (a held model's snapshot, flipped here); the
            # committed code has no such setting: one pass (its PB.FBM path)
            name = "INDEXER_BLOCK_TOPK"
            # (fbm, the recorded probe's "off" side, was removed by MW.1 after it: only the modes this code has)
            modes = [m for m in os.environ.get("MW1_MODES", "fbm,chain").split(",") if m in _st.table[name].choices]
            fbm_max = None  # fbm's maxima bytes per chip [Sq, kv / 32] (block_max_bf16's output)
            blk_kw = dict(n_tensor=vl_blocks, keys_vl=vl_keys) if form != "ring" else dict(n=kv // 32, keys_vl=kv)
            vlk = dict(valid_length=kv) if form == "ring" else dict(valid_length_tensor=vl_keys)
            prev = _st.snap.get(name) if (_st.snap is not None and modes[0]) else None
            for mode in modes:
                sfx = "" if mode is None else f"_{mode}"
                if mode is not None:
                    os.environ[_st.env_name(name)] = mode
                    if _st.snap is not None:
                        _st.snap[name] = mode
                ep = ix.bsel_epilogue(T)
                logits = score(ep)
                sc2 = [c.reshape(R, -1)[:, :kv].contiguous().view(torch.int16) for c in chips(logits)]
                if sha(sc2) != row["sha_scores"]:
                    fails.append(f"{form} p{pos}{sfx}: the scores with the block epilogue differ from the plain call's")
                if "topk_plain_ms" not in row:
                    row["topk_plain_ms"] = timed(lambda: topk_large_indices(logits, k=TOPK, **vlk))
                blk = ix.block_topk(logits, T, **blk_kw)
                bids = [c.reshape(R, TOPK).long().sort(-1).values for c in chips(blk)]
                row["sha_topk_block" + sfx] = sha(bids)
                # the maxima this side made: fbm block_max_bf16's [Sq, NB]; chain / two_level main's [Sq, T / 32]
                mx_t = ix._bsel[T]["bm"] if mode == "fbm" else ix.main_maxima(T)  # (fbm: the code it probed)
                mx = [c.reshape(R, -1)[:, : kv // 32].contiguous().view(torch.int16) for c in chips(mx_t)]
                row["sha_maxima" + sfx] = sha(mx)
                if mode == "fbm":
                    fbm_max = mx
                elif fbm_max is not None:
                    bad = sum(int((a != b).sum()) for a, b in zip(fbm_max, mx))
                    row["maxima_entries_differ" + sfx] = bad
                    metrics.record(f"mw1_{form}_maxima_differ{sfx}_p{pos}", bad)
                    if bad:
                        fails.append(f"{form} p{pos}{sfx}: {bad} block maxima differ from fbm's")
                    if mode == "chain" and row["sha_topk_block" + sfx] != row["sha_topk_block_fbm"]:
                        fails.append(f"{form} p{pos}{sfx}: the chain's block top-k differs from fbm's")
                ov = [
                    len(set(a.tolist()) & set(b.tolist())) / TOPK
                    for pa, pb in zip(pids, bids)
                    for a, b in zip(pa[:: max(1, R // 16)], pb[:: max(1, R // 16)])
                ]
                row["block_vs_plain_overlap_min" + sfx] = round(min(ov), 5)
                row["block_vs_plain_overlap_mean" + sfx] = round(statistics.mean(ov), 6)
                # tie-aware exactness: every id in one set and not the other scores exactly the row's 512th value
                nontie = 0
                for ci, (pa, pb) in enumerate(zip(pids, bids)):
                    srow = sc[ci].view(torch.bfloat16).float()
                    for r in range(0, R, max(1, R // 16)):
                        kth = srow[r].topk(TOPK).values[-1]
                        diff = set(pa[r].tolist()) ^ set(pb[r].tolist())
                        nontie += sum(1 for d in diff if d >= kv or srow[r, d] != kth)
                row["block_vs_plain_nontie" + sfx] = nontie
                ttnn.deallocate(blk)
                row["score_bsel_ms" + sfx] = timed(lambda: score(ep))
                row["topk_block_ms" + sfx] = timed(lambda: ix.block_topk(logits, T, **blk_kw))
                row["total_block_ms" + sfx] = round(row["score_bsel_ms" + sfx] + row["topk_block_ms" + sfx], 4)
                for key in ("score_bsel_ms", "topk_block_ms", "total_block_ms"):
                    metrics.record(f"mw1_{form}_{key}{sfx}_p{pos}", row[key + sfx])
                ttnn.deallocate(logits)
                if nontie:
                    fails.append(
                        f"{form} p{pos}{sfx}: {nontie} block top-k ids differ from the plain top-k beyond ties"
                    )
            if modes[0] is not None:
                os.environ.pop(_st.env_name(name), None)
                if prev is not None:
                    _st.snap[name] = prev
            row["total_plain_ms"] = round(row["score_ms"] + row["topk_plain_ms"], 4)
            for key in ("score_ms", "topk_plain_ms"):
                metrics.record(f"mw1_{form}_{key}_p{pos}", row[key])
            print(f"MW1 {row}", flush=True)
            res.append(row)
        for t in (qd, wd, vl_keys, vl_blocks, bm8, bias):
            ttnn.deallocate(t)
    for t in (kg, kl):
        ttnn.deallocate(t)
    out = os.environ.get("MW1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/mw1/op_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    assert not fails, fails
