# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IX.7 (OWNER 2026-12-16): byte identity of the ring indexer score with the blocked gate MAC against HEAD's kernel.

The model's call of ttnn.bringup.ds41.ring_indexer_score (IX.5's ``ship`` form: the dynamic glued call of a 4x2k
steady chunk, 256 query rows a chip, q chunk 128, qk_transposed + qk_lofi, keys_gathered + lane_ranges, main's block
maxima where use_block_select(packed=True) takes the block path; and ``resumed``: write_start = p + 128) on the held
model's TtIndexer, seeded random inputs, at IX7_POS (default 131072,1024000). Writes, per position and form, the
sha256 of every chip's written score bytes ([..., :kv]) and block-maxima bytes to IX7_OUT. Run once on HEAD's kernel and once on the
change, then compare the two files (``compare(a, b)``, pure Python): 0 chips may differ.

IX7_LAYERS (default: every layer of the spec, the gate's load) loads fewer layers for the HEAD run (e.g. 0,1,2: layer 2
is the first plain-indexer layer).

    <the gate's packed env> IX7_OUT=/scratch/$USER/ix7/new.json scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_ix7_score_bytes.py  (resident submit)
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest
import torch

from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.perf.test_indexer_score_probe import _words

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IX7_POS", "IX7_OUT", "IX7_LAYERS", "IX7_REPEAT")


def _sha(t) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(a: dict, b: dict) -> dict:
    """Per (position, form, output): the chips whose bytes differ between two IX7_OUT files."""
    out = {}
    for key, ra in a["rows"].items():
        rb = b["rows"].get(key)
        assert rb is not None, f"{key} missing in the second file"
        for o in ("score", "maxima"):
            ca, cb = ra.get(o) or [], rb.get(o) or []
            assert len(ca) == len(cb), (key, o)
            out[f"{key}/{o}"] = sum(int(x != y) for x, y in zip(ca, cb))
    return out


@mesh_parametrize(timeout_s=3600)
def test_ix7_score_bytes(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtIndexer, score_config, two_level_fits, use_block_select

    want = os.environ.get("IX7_LAYERS", "").strip()
    layers = [int(x) for x in want.split(",")] if want else list(S.layers())
    layers = batch.run_layers(S, layers, last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    ix = next(
        (b.indexer for i in model.layers if type(getattr(b := model.blocks[i], "indexer", None)) is TtIndexer), None
    )
    assert ix is not None, "no plain indexer layer held"
    R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
    assert R == 256 and R * n == model.chunk, (R, n, model.chunk)
    stripe = model.chunk // ratio
    T = max(ix._kbuf) if ix._kbuf else -(-(1044480 // ratio) // stripe) * stripe
    q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16
    poss = [int(x) for x in os.environ.get("IX7_POS", "131072,1024000").split(",") if x.strip()]
    repeat = int(os.environ.get("IX7_REPEAT", "1"))  # each call this many times (#1.. : determinism)
    qc = 128
    cfg_g = score_config(ix.score_cfg_for(qc), gathered=True)
    exact = dict(qk_transposed=True, qk_lofi=True)

    def up(t, dtype, dims):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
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

    torch.manual_seed(20261216)
    q = up(torch.randn(sp, tp * nh, R, hd), q_dtype, (0, 1))
    w = up((torch.randn(sp, tp, R, nh) / 64).bfloat16().float(), ttnn.bfloat16, (0, 1))
    kg = rep(torch.randn(1, 1, T, hd), ix.k_dtype)
    kl = up(torch.randn(sp, 1, T // sp, hd), ix.k_dtype, (0, None))
    fits = two_level_fits(T, ix.topk)
    common = dict(
        cluster_axis=SP_AXIS,
        topology=ix.topology,
        num_links=ix.num_links,
        key_compression_ratio=ratio,
        seq_subshard_axis=TP_AXIS if tp > 1 else None,
        block_cyclic_sp_axis=SP_AXIS,
        block_cyclic_chunk_local=ix.key_rows,
        natural_query_blocks=True,
        natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
    )

    def per_chip(t, kv=None) -> list:
        """Per chip the sha256 of the tensor, or with ``kv`` of its written key columns [..., :kv] (the score's
        columns past kv are never written: whatever the allocation held)."""
        out = []
        for d in ttnn.get_device_tensors(t):
            x = ttnn.to_torch(d)
            out.append(_sha(x if kv is None else x[..., :kv]))
        return out

    raw = dict(T=T, R=R, nh=nh, hd=hd, ratio=ratio, rows={})
    out_path = os.environ.get("IX7_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/ix7/bytes.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for pos in poss:
        base = min(pos, T * ratio - model.chunk - 128) // 32 * 32
        for form in [f + (f"#{i}" if i else "") for f in ("ship", "resumed") for i in range(repeat)]:
            start = base + 128 if form.startswith("resumed") else base
            kv = min(T, -(-((start + ix.chunk) // ratio) // 32) * 32)
            bsel = use_block_select(ix, kv, T, packed=True)
            maxima = rep(torch.zeros(1, 1, R, T // 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) if bsel and fits else None
            words = _words(R, n, [n * R], [start], [kv], qc)
            score = ttnn.bringup.ds41.ring_indexer_score(
                q,
                kg,
                w,
                kl,
                ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                compute_kernel_config=ix.score_ckc,
                chunk_start_idx=0,
                kv_len=kv,
                k_extra=[],
                k_local_extra=[],
                keys_gathered=True,
                lane_ranges=words,
                program_config=cfg_g,
                **exact,
                **common,
                **(dict(block_max_output=maxima) if maxima is not None else {}),
            )
            row = dict(kv=kv, start=start, bsel=bool(bsel), score=per_chip(score, kv))
            if maxima is not None:
                row["maxima"] = per_chip(maxima)
                ttnn.deallocate(maxima)
            ttnn.deallocate(score)
            raw["rows"][f"p{pos}/{form}"] = row
            print(f"IX7 p{pos} {form}: kv {kv} maxima {maxima is not None}", flush=True)
    for x in (q, w, kg, kl):
        ttnn.deallocate(x)
    with open(out_path, "w") as f:
        json.dump(raw, f, indent=1)
    assert raw["rows"], "no call recorded"
