# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IQ.1 probe (F340, op level): the ring indexer score's dynamic glued call (tt/packed_glued.GluedCall._index_dynamic,
the gate's packed path: lane_ranges, keys_gathered) at 256 rows a chip, INDEXER_QCHUNK256 64 (off: q chunk 32, the
ranges as before) vs 128 (on: q chunk 128, each segment's range rounded up to whole q chunks: tt/packed_glued._ranges),
on the held model's indexers (their dtypes, grids, ring and compute settings; no layer runs).

Random queries, gates and keys at the held model's key capacity. Chip-aligned layouts (PB.9G: each segment from a
chip's row 0): ``single`` (one 8192-row segment), ``4x2k`` (whole chips) and ``mid`` (segments ending inside a chip at
32 / 96 / 160 / 224 rows: the rounded ranges), each at history IQ1_POS (default 131072 and 1024000). Per case and
indexer kind (the plain indexer, with the block path's maxes where use_block_select takes it; the candidate indexer
with its block maxes):
- bytes: every real row's scores over its segment's kv_len (bf16 bits), the candidate's block maxes and the block path's
  strip rows of the real tile rows, off vs on: must be equal (iq1_mismatch); on twice: equal (determinism);
- time: IQ1_N rounds, each side once a round (order alternating), a sync before and after each call: the call's host
  wall, median (ms a call; the op is device-bound at these sizes).

    <the gate's walls env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_iq1_qchunk_probe.py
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

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IQ1_POS", "IQ1_N", "IQ1_OUT", "IQ1_CASES", "IQ1_KINDS")
RANGE_STRIDE = 41  # ring_indexer_score lane_ranges: words a device


def _layouts(R: int, n: int) -> dict:
    """name -> segment rows (chip-aligned: each starts at a chip's row 0)."""
    return {
        "single": [n * R],
        "4x2k": [n * R // 4] * 4,
        "mid": [4 * R + 32, 8 * R + 96, 5 * R + 224, 6 * R + 160],
    }


def _words(R: int, n: int, rows: list, starts: list, lens: list, qc: int) -> tuple[list, list]:
    """lane_ranges words (tt/packed_glued._ranges: one buffer, keys gathered) and per chip (j, a, b) real rows."""
    out, real = [], []
    off = 0
    chips = [[] for _ in range(n)]
    for j, k in enumerate(rows):
        assert off % R == 0, off
        for q in range(off // R, (off + k - 1) // R + 1):
            a, b = 0, min(off + k, (q + 1) * R) - q * R
            chips[q].append((j, a, b, starts[j] + q * R - off))
        off = -(-(off + k) // R) * R
    for q in range(n):
        w = []
        last = 0
        for j, a, b, p in chips[q]:
            bb = min(R, -(-b // qc) * qc)
            w.append((a, bb, 0, p, lens[j]))
            real.append((q, j, a, b))
            last = bb
        if last < R:
            w.append((last, R, 0, 0, 32))
        flat = [len(w)]
        for r in w:
            flat += [int(v) for v in r]
        out += flat + [0] * (RANGE_STRIDE - len(flat))
    return out, real


def _bits(t):
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _diag(eo, en, ea, q, j, a, b, kv, pos0, cand):
    """(diagnostic) where the block maxes differ: per tile row the first / last differing block vs the row's causal
    limit block (its last row's newest visible key / 32) and the values there."""
    print(f"IQ1 diag maxes chip {q} seg {j} rows [{a}, {b}) kv {kv} pos0 {pos0}: on!=on {not torch.equal(en, ea)}")
    if cand:
        d = (eo.view(torch.int32) != en.view(torch.int32)).nonzero()
        print(f"IQ1 diag cand diffs {d.shape[0]} first {d[:4].tolist()}")
        return
    per = eo.shape[0] // (b // 32) if b else 0
    for tr in range(b // 32):
        o = eo[tr * per : (tr + 1) * per].reshape(-1, 32)  # block-major: one block's 32 row maxes a run
        n_ = en[tr * per : (tr + 1) * per].reshape(-1, 32)
        diff = (o.view(torch.int16) != n_.view(torch.int16)).any(dim=1).nonzero().flatten()
        if diff.numel():
            lim = (pos0 + tr * 32 + 31) // 2 // 32
            blk = int(diff[0])
            print(
                f"IQ1 diag tile row {tr}: {diff.numel()} blocks differ, [{int(diff[0])}, {int(diff[-1])}], causal limit "
                f"block {lim}; off {o[blk, :4].float().tolist()} on {n_[blk, :4].float().tolist()}"
            )


@mesh_parametrize(timeout_s=3600)
def test_iq1_qchunk_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import (
        TtCandidateIndexer,
        TtIndexer,
        TtReindexer,
        score_config,
        use_block_select,
    )

    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    picks = {}
    for i in model.layers:
        ix = getattr(model.blocks[i], "indexer", None)
        if ix is None or isinstance(ix, TtReindexer):
            continue
        picks.setdefault(type(ix), ix)
    assert TtIndexer in picks or TtCandidateIndexer in picks, "no indexer layer held"
    poss = [int(x) for x in os.environ.get("IQ1_POS", "131072,1024000").split(",") if x.strip()]
    nrounds = int(os.environ.get("IQ1_N", "6"))
    want = [x.strip() for x in os.environ.get("IQ1_CASES", "single,4x2k,mid").split(",") if x.strip()]
    torch.manual_seed(11)
    res, fails = [], []
    kinds = [x.strip() for x in os.environ.get("IQ1_KINDS", "").split(",") if x.strip()]
    for kind, ix in picks.items():
        if kinds and kind.__name__ not in kinds:
            continue
        R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
        assert R == 256 and R * n == model.chunk, (R, n, model.chunk)
        stripe = model.chunk // ratio  # (a 1M slot's key capacity in whole stripes, as tt/state's caches)
        T = max(ix._kbuf) if ix._kbuf else -(-(1044480 // ratio) // stripe) * stripe
        cand = kind is TtCandidateIndexer
        q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16

        def up(t, dtype, dims):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=dims),
            )

        k_local = up(torch.randn(sp, 1, T // sp, hd), ix.k_dtype, (0, None))
        kg = ttnn.from_torch(
            torch.randn(1, 1, T, hd),
            dtype=ix.k_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        qd = up(torch.randn(sp, tp * nh, R, hd), q_dtype, (0, 1))
        wd = up(torch.randn(sp, tp, R, nh) / 64, ttnn.bfloat16, (0, 1))
        bm = None
        if cand:
            nb = -(-(T // ix.block) // 32) * 32
            bm = ttnn.zeros([1, 1, R, nb], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        for pos in poss:
            for name in want:
                rows = _layouts(R, n)[name]
                starts = [min(pos + 4096 * j, T * ratio - model.chunk) // 32 * 32 for j in range(len(rows))]
                lens = [min(T, -(-((s + ix.chunk) // ratio) // 32) * 32) for s in starts]
                bsel = (not cand) and use_block_select(ix, max(lens), T, packed=True)
                ep = {}
                if cand:
                    ep = dict(block_keys=ix.block, block_max_out=bm, block_max_pin=True)
                elif bsel:
                    ep = ix.bsel_epilogue(T)
                side = {}
                for label, qc in (("off", 32), ("on", 128)):
                    words, real = _words(R, n, rows, starts, lens, qc)
                    side[label] = (words, score_config(ix.score_cfg_for(qc), gathered=True))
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
                    **ep,
                )

                def call(label):
                    words, cfg = side[label]
                    return ttnn.bringup.ds41.ring_indexer_score(
                        qd,
                        kg,
                        wd,
                        k_local,
                        ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                        program_config=cfg,
                        lane_ranges=words,
                        **common,
                    )

                def grab(label):
                    out = call(label)
                    lo = [ttnn.to_torch(t).reshape(R, -1) for t in ttnn.get_device_tensors(out)]
                    ttnn.deallocate(out)
                    em = ep.get("block_max_out")
                    eo = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(em)] if em is not None else None
                    return lo, eo

                got = {lab: grab(lab) for lab in ("off", "on")}
                again = grab("on")
                bad = 0
                diag_done = False

                def sum_off(j):
                    return sum(-(-k // R) * R for k in rows[:j])

                for q, j, a, b in real:
                    kv = lens[j]
                    x = got["off"][0][q][a:b, :kv].contiguous().view(torch.int16)
                    y = got["on"][0][q][a:b, :kv].contiguous().view(torch.int16)
                    z = again[0][q][a:b, :kv].contiguous().view(torch.int16)
                    if not torch.equal(x, y) or not torch.equal(y, z):
                        print(
                            f"IQ1 diag logits chip {q} seg {j}: off!=on {not torch.equal(x, y)} on!=on {not torch.equal(y, z)}"
                        )
                    bad += int(not torch.equal(x, y)) + int(not torch.equal(y, z))
                    if got["off"][1] is not None:
                        eo, en, ea = got["off"][1][q], got["on"][1][q], again[1][q]
                        if cand:
                            nbv = kv // ix.block
                            eo, en, ea = (e.reshape(R, -1)[a:b, :nbv] for e in (eo, en, ea))
                        else:  # strip-major [Sq / 32 x NB / 8, 256]: the real tile rows' strips first
                            per = eo.numel() // 256 // (R // 32)
                            eo, en, ea = (e.reshape(-1, 256)[: (b // 32) * per] for e in (eo, en, ea))
                        # (bytes: an unwritten page is uninitialized and may hold NaN patterns, which torch.equal
                        # never calls equal)
                        eo, en, ea = (_bits(e) for e in (eo, en, ea))
                        bad += int(not torch.equal(eo, en)) + int(not torch.equal(en, ea))
                        if not torch.equal(eo, en) and not diag_done:
                            diag_done = True
                            _diag(eo, en, ea, q, j, a, b, kv, starts[j] + q * R - sum_off(j), cand)
                del got, again
                walls = {"off": [], "on": []}
                for lab in ("off", "on", "off", "on"):  # warm both programs
                    ttnn.deallocate(call(lab))
                ttnn.synchronize_device(mesh)
                for r in range(nrounds):
                    for lab in ("off", "on") if r % 2 == 0 else ("on", "off"):
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        out = call(lab)
                        ttnn.synchronize_device(mesh)
                        walls[lab].append((time.perf_counter() - t0) * 1e3)
                        ttnn.deallocate(out)
                row = {
                    "kind": kind.__name__,
                    "case": name,
                    "pos": pos,
                    "bsel": bool(bsel),
                    "off_ms": round(statistics.median(walls["off"]), 4),
                    "on_ms": round(statistics.median(walls["on"]), 4),
                    "mismatch": bad,
                }
                res.append(row)
                print(f"IQ1 {row}", flush=True)
                tag = f"{kind.__name__}_{name}_p{pos}"
                metrics.record(f"iq1_off_ms_{tag}", row["off_ms"])
                metrics.record(f"iq1_on_ms_{tag}", row["on_ms"])
                if bad:
                    fails.append(tag)
        for t in (k_local, kg, qd, wd) + ((bm,) if bm is not None else ()):
            ttnn.deallocate(t)
    metrics.record("iq1_mismatch", sum(r["mismatch"] for r in res))
    out = os.environ.get("IQ1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/iq1/op_probe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    assert not fails, f"off vs on bytes differ: {fails}"
