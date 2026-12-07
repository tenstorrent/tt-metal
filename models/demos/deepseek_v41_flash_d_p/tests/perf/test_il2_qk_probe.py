# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IL.2 probe (F340, op level): IL.1's transposed exact-LoFi ring score (qk_transposed + qk_lofi) on the other two
indexer kinds' calls, vs their HiFi2 path, on the held model's candidate-source indexer (layer 20, TtCandidateIndexer:
its dtypes, grid, ring, compute settings and key capacity at ratio 1; no layer runs; BATCH_LAYERS executed):

- kind ``cand``: the candidate source's call (block_keys 8, block_max_out = an fp32 [R, NB] buffer, block_max_pin);
- kind ``reidx``: a re-index layer's call (block_keys 8, block_bias = a bf16 TILE [R, NB] row of 0 over 2048 random
  blocks a row, -inf elsewhere, as TtReindexer's scatter + to_layout). The re-index layers score the candidate
  source's keys at ratio 1 with the same Sq / grid / dtypes, so its indexer object stands in for theirs (layers 24-36
  are not held under DECODER_SKIP=decode).

The dynamic glued call (tt/packed_glued._index_dynamic: lane_ranges, keys_gathered; these kinds take q chunk 32 there,
the single path 64), chip-aligned layouts ``single`` (one 8192-row segment), ``4x2k`` and ``mid`` (segments ending inside
a chip), at history IL2_POS (default 131072, 1024000). Forms IL2_FORMS (default off,on32,on64,on128): off = HiFi2 at
q chunk 32 (today's call), offQC = HiFi2 at q chunk QC, onQC = qk_transposed + qk_lofi at q chunk QC.
1. bytes, chip by chip, every real row's scores over its segment's kv_len and (cand) every real row's block maxes over
   kv_len / 8 blocks: each on form vs off (must be 0: the owner's target), the first form after off twice (determinism);
2. time: IL2_N rounds, each form once a round in a rotating order, a sync before and after each call: the call's host
   wall (device-bound at these sizes), median.
Metrics il2_*; json IL2_OUT (default /scratch/$USER/il2/op_probe.json).

    <the gate's walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_il2_qk_probe.py   (through resident submit)
"""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.perf.test_iq1_qchunk_probe import _bits, _layouts, _words

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IL2_POS", "IL2_N", "IL2_OUT", "IL2_CASES", "IL2_KINDS", "IL2_FORMS")


def _form(name: str) -> tuple[int, dict]:
    """form -> (q chunk, the score's qk options)."""
    if name.startswith("off"):
        return int(name[3:] or 32), {}
    assert name.startswith("on"), name
    return int(name[2:]), dict(qk_transposed=True, qk_lofi=True)


@mesh_parametrize(timeout_s=3600)
def test_il2_qk_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtCandidateIndexer, score_config

    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    ix = next(
        (b.indexer for i in model.layers if isinstance(getattr(b := model.blocks[i], "indexer", None), TtCandidateIndexer)),
        None,
    )
    assert ix is not None, "the candidate source's indexer is not held"
    poss = [int(x) for x in os.environ.get("IL2_POS", "131072,1024000").split(",") if x.strip()]
    nrounds = int(os.environ.get("IL2_N", "6"))
    cases = [x.strip() for x in os.environ.get("IL2_CASES", "single,4x2k,mid").split(",") if x.strip()]
    kinds = [x.strip() for x in os.environ.get("IL2_KINDS", "cand,reidx").split(",") if x.strip()]
    forms = [x.strip() for x in os.environ.get("IL2_FORMS", "off,on32,on64,on128").split(",") if x.strip()]
    assert forms[0] == "off", forms
    R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
    assert R == 256 and R * n == model.chunk and ratio == 1, (R, n, model.chunk, ratio)
    stripe = model.chunk // ratio  # (a 1M slot's key capacity in whole stripes, as tt/state's caches; IQ.1's)
    T = max(ix._kbuf) if ix._kbuf else -(-(1044480 // ratio) // stripe) * stripe
    nb = -(-(T // ix.block) // 32) * 32
    q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16
    torch.manual_seed(20261207)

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

    k_local = up(torch.randn(sp, 1, T // sp, hd), ix.k_dtype, (0, None))
    kg = rep(torch.randn(1, 1, T, hd), ix.k_dtype)
    qd = up(torch.randn(sp, tp * nh, R, hd), q_dtype, (0, 1))
    wd = up(torch.randn(sp, tp, R, nh) / 64, ttnn.bfloat16, (0, 1))
    # two block-max buffers (off's and the form's), compared chip by chip
    bms = [
        ttnn.zeros([1, 1, R, nb], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh) for _ in range(2)
    ]
    # the re-index bias: 0 over ix.ctopk random blocks a row (TtReindexer: scatter 0 into -inf, then tiled)
    brow = torch.full((R, nb), float("-inf"))
    pick = torch.rand(R, nb).argsort(dim=-1)[:, : ix.ctopk]
    brow.scatter_(1, pick, 0.0)
    bias = rep(brow.reshape(1, 1, R, nb), ttnn.bfloat16)
    del brow, pick
    res, fails = [], []
    for kind in kinds:
        for pos in poss:
            for name in cases:
                rows = _layouts(R, n)[name]
                starts = [min(pos + 4096 * j, T * ratio - model.chunk) // 32 * 32 for j in range(len(rows))]
                lens = [min(T, -(-((s + ix.chunk) // ratio) // 32) * 32) for s in starts]
                common = dict(
                    cluster_axis=SP_AXIS,
                    topology=ix.topology,
                    num_links=ix.num_links,
                    chunk_start_idx=0,
                    key_compression_ratio=ratio,
                    compute_kernel_config=ix.score_ckc,
                    kv_len=max(lens),
                    seq_subshard_axis=TP_AXIS if tp > 1 else None,
                    block_cyclic_sp_axis=SP_AXIS,
                    block_cyclic_chunk_local=ix.key_rows,
                    natural_query_blocks=True,
                    natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
                    k_extra=[],
                    k_local_extra=[],
                    keys_gathered=True,
                    block_keys=ix.block,
                )
                side, real = {}, None
                for f in forms:
                    qc, qk = _form(f)
                    words, real_f = _words(R, n, rows, starts, lens, qc)
                    real = real or real_f
                    side[f] = (words, score_config(ix.score_cfg_for(qc), gathered=True), qk)

                def call(f, slot=1):
                    words, cfg, qk = side[f]
                    ep = (
                        dict(block_max_out=bms[slot], block_max_pin=True) if kind == "cand" else dict(block_bias=bias)
                    )
                    return ttnn.bringup.ds41.ring_indexer_score(
                        qd,
                        kg,
                        wd,
                        k_local,
                        ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                        program_config=cfg,
                        lane_ranges=words,
                        **qk,
                        **common,
                        **ep,
                    )

                def chip(t, d):
                    return ttnn.to_torch(ttnn.get_device_tensors(t)[d])

                def differ(out_a, out_b, with_bm: bool) -> tuple[int, int]:
                    """real rows' scores (bf16 bits) and block maxes (fp32 bits: bms[0] vs bms[1]) that differ."""
                    ns = nm = 0
                    by_chip = {}
                    for q, j, a, b in real:
                        by_chip.setdefault(q, []).append((j, a, b))
                    for q, segs in by_chip.items():
                        xa, xb = chip(out_a, q).reshape(R, -1), chip(out_b, q).reshape(R, -1)
                        ma = mb = None
                        if with_bm:
                            ma, mb = chip(bms[0], q).reshape(R, -1), chip(bms[1], q).reshape(R, -1)
                        for j, a, b in segs:
                            kv = lens[j]
                            ns += int((_bits(xa[a:b, :kv]) != _bits(xb[a:b, :kv])).sum())
                            if with_bm:
                                nbv = kv // ix.block
                                nm += int((_bits(ma[a:b, :nbv]) != _bits(mb[a:b, :nbv])).sum())
                    return ns, nm

                cand = kind == "cand"
                ref = call("off", slot=0)
                row = {"kind": kind, "case": name, "pos": pos, "kv": max(lens)}
                bad = 0
                for f in forms[1:]:
                    out = call(f, slot=1)
                    ns, nm = differ(ref, out, cand)
                    row[f"{f}_scores_differ"], row[f"{f}_bmax_differ"] = ns, (nm if cand else None)
                    bad += ns + nm
                    if f == forms[1]:  # determinism (the first form after off): the same form again
                        again = call(f, slot=0)  # (its maxes into bms[0]: vs the first on32's in bms[1])
                        ds, dm = differ(out, again, cand)
                        row[f"{f}_determinism_differ"] = ds + dm
                        bad += ds + dm
                        ttnn.deallocate(again)
                        if cand:  # off's maxes back into bms[0] for the next forms
                            ttnn.deallocate(call("off", slot=0))
                    ttnn.deallocate(out)
                ttnn.deallocate(ref)
                row["mismatch"] = bad
                # time
                walls = {f: [] for f in forms}
                for f in forms + forms:
                    ttnn.deallocate(call(f))
                ttnn.synchronize_device(mesh)
                for r in range(nrounds):
                    order = forms[r % len(forms) :] + forms[: r % len(forms)]
                    for f in order:
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        out = call(f)
                        ttnn.synchronize_device(mesh)
                        walls[f].append((time.perf_counter() - t0) * 1e3)
                        ttnn.deallocate(out)
                for f in forms:
                    row[f"{f}_ms"] = round(statistics.median(walls[f]), 4)
                    metrics.record(f"il2_{f}_ms_{kind}_{name}_p{pos}", row[f"{f}_ms"])
                res.append(row)
                print(f"IL2 {row}", flush=True)
                if bad:
                    fails.append(f"{kind}_{name}_p{pos}")
    metrics.record("il2_mismatch", sum(r["mismatch"] for r in res))
    for t in [k_local, kg, qd, wd, bias] + bms:
        ttnn.deallocate(t)
    out = os.environ.get("IL2_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/il2/op_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    assert not fails, f"on vs off bytes differ: {fails}"
